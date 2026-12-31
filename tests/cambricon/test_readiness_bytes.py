"""Two-card regression. 'prepare' creates the repository. 'verify' targets an isolated
server started with fail_queue_sync.cc preloaded and the same shared fault marker.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import struct
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
import tritonclient.grpc as grpc
import tritonclient.http as http
from tritonclient.utils import InferenceServerException


def prepare(repo):
    for name, op, dtype, card in (
        ("probe0", "Sigmoid", T.FLOAT, 0),
        ("probe1", "Sigmoid", T.FLOAT, 1),
        ("strings", "Identity", T.STRING, 1),
    ):
        batch = dtype == T.STRING
        shape = ["batch", "n"] if batch else [1]
        typ = "TYPE_STRING" if batch else "TYPE_FP32"
        dims = "[-1]" if batch else "[1]"
        inputs = [h.make_tensor_value_info("x", dtype, shape)]
        outputs = [h.make_tensor_value_info("y", dtype, shape)]
        graph = h.make_graph([h.make_node(op, ["x"], ["y"])], name, inputs, outputs)
        model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 13)])
        root = repo / name
        (root / "1").mkdir(parents=True, exist_ok=True)
        onnx.save(model, root / "1/model.onnx")
        config = f'''backend: "cambricon_onnx"
max_batch_size: {8 if batch else 0}
instance_group [{{kind: KIND_MLU count: 1 mlus:[{card}]}}]
input [{{name:"x" data_type:{typ} dims:{dims}}}]
output [{{name:"y" data_type:{typ} dims:{dims}}}]
'''
        if batch:
            config += ('parameters {key:"fallback" value:{string_value:"allow"}}\n'
                       'dynamic_batching {preferred_batch_size:[4] max_queue_delay_microseconds:100000}\n')
        (root / "config.pbtxt").write_text(config)


def verify(url, grpc_url, marker):
    def query(path, data=None, headers=None):
        request = Request(f"http://{url}/v2/{path}", data=data, headers=headers or {})
        try:
            with urlopen(request, timeout=15) as response:
                return response.status, response.read()
        except HTTPError as e:
            return e.code, e.read()

    def tensor(module, client, name, values, datatype):
        item = module.InferInput("x", values.shape, datatype)
        item.set_data_from_numpy(values)
        return client.infer(name, [item]).as_numpy("y")

    def health(gc):
        paths = ("health/live", "health/ready", "models/probe0/ready", "models/probe1/ready")
        http_state = [query(p)[0] == 200 for p in paths]
        grpc_state = [gc.is_server_live(), gc.is_server_ready(),
                      gc.is_model_ready("probe0"), gc.is_model_ready("probe1")]
        assert http_state == grpc_state, (http_state, grpc_state)
        return http_state

    with ExitStack() as clients:
        hc = clients.enter_context(http.InferenceServerClient(url))
        gc = clients.enter_context(grpc.InferenceServerClient(grpc_url))
        for model in ("probe0", "probe1", "strings"):
            hc.load_model(model)
        assert health(gc) == [True] * 4
        x = np.zeros(1, dtype=np.float32)
        marker.touch(exist_ok=False)
        try:
            # Readiness must detect the fault even before inference observes it.
            assert health(gc) == [True, False, False, True]
            try:
                tensor(http, hc, "probe0", x, "FP32")
            except InferenceServerException as exc:
                assert "cnrtQueueSync" in str(exc), exc
            else:
                raise AssertionError("injected MLU 0 inference succeeded")
            np.testing.assert_allclose(tensor(http, hc, "probe1", x, "FP32"), [0.5])
            assert health(gc) == [True, False, False, True]
        finally:
            marker.unlink()
        assert health(gc) == [True] * 4
        np.testing.assert_allclose(tensor(grpc, gc, "probe0", x, "FP32"), [0.5])
        def poll_or_infer(model, poll):
            for _ in range(40):
                if poll:
                    assert gc.is_model_ready(model)
                else:
                    np.testing.assert_allclose(tensor(grpc, gc, model, x, "FP32"), [0.5])

        with ThreadPoolExecutor(6) as pool:
            tasks = [pool.submit(poll_or_infer, name, poll)
                     for name in ("probe0", "probe1") for poll in (False, True, True)]
            for task in tasks:
                task.result()
        print("MLU 0 fault, MLU 1 isolation, HTTP/gRPC readiness and recovery passed")

        text = ["", "\0lead", "abc\0xyz", "尾\0", "\0\0"]
        payload = {"inputs": [{"name": "x", "shape": [1, len(text)],
                               "datatype": "BYTES", "data": text}]}
        status, body = query("models/strings/infer", json.dumps(payload).encode(),
                             {"Content-Type": "application/json"})
        assert status == 200 and json.loads(body)["outputs"][0]["data"] == text, body
        binary = np.array([[s.encode() for s in text] + [b"\xff\0\x80\0"]], dtype=object)
        for module, client in ((http, hc), (grpc, gc)):
            for arr in (binary, np.array([[b"", b""]], dtype=object), np.empty((1, 0), dtype=object)):
                np.testing.assert_array_equal(tensor(module, client, "strings", arr, "BYTES"), arr)

        # Exercise the byte-length validation as well as the successful copy.
        header = json.dumps({"inputs": [{"name": "x", "shape": [1, 1],
                            "datatype": "BYTES", "parameters": {"binary_data_size": 5}}]}).encode()
        status, body = query("models/strings/infer", header + struct.pack("<I", 3) + b"x",
                             {"Content-Type": "application/octet-stream",
                              "Inference-Header-Content-Length": str(len(header))})
        assert status >= 400, (status, body)
        assert health(gc) == [True] * 4

        def executions():
            return int(hc.get_inference_statistics("strings")["model_stats"][0]["execution_count"])

        barrier = threading.Barrier(4)
        def send(i):
            row = np.array([[bytes([i, 0, 255]), b"x\0", b""]], dtype=object)
            barrier.wait(timeout=10)
            np.testing.assert_array_equal(tensor(grpc, gc, "strings", row, "BYTES"), row)

        before = executions()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(send, range(4)))
        assert executions() - before == 1, "four requests did not coalesce"
        print("JSON, HTTP binary, gRPC, invalid length and batch-4 BYTES round-trips passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    cmd.add_parser("prepare").add_argument("repo", type=Path)
    run = cmd.add_parser("verify")
    run.add_argument("marker", type=Path)
    run.add_argument("--http", default="localhost:8000")
    run.add_argument("--grpc", default="localhost:8001")
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.repo)
    else:
        verify(args.http, args.grpc, args.marker)
