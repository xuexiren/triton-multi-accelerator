"""Generate small ONNX model repositories or verify their responses on a running Triton server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


def create_models(repository):
    import onnx
    from onnx import TensorProto as T, helper as h

    def save(name, dims, inputs, outputs, nodes, extra="", output_dims=None):
        root = repository / name
        (root / "1").mkdir(parents=True, exist_ok=True)
        model_inputs = [h.make_tensor_value_info(k, t, dims) for k, t in inputs]
        model_outputs = [h.make_tensor_value_info(k, t, dims if output_dims is None else output_dims)
                         for k, t in outputs]
        graph = h.make_graph(nodes, name, model_inputs, model_outputs)
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
        onnx.checker.check_model(model)
        onnx.save(model, str(root / "1" / "model.onnx"))
        (root / "config.pbtxt").write_text(
            'backend: "ascend_onnx"\ninstance_group [{kind: KIND_NPU npus:[0]}]\n'
            'parameters {key:"disable_cpu_ep_fallback" value:{string_value:"0"}}\n'
            'parameters {key:"enable_cann_graph" value:{string_value:"0"}}\n' + extra
        )

    save("io_types", ["n"], [("x", T.FLOAT), ("offset", T.INT64)],
         [("sum", T.FLOAT), ("integer", T.INT64), ("positive", T.BOOL)],
         [h.make_node("Cast", ["offset"], ["f"], to=T.FLOAT), h.make_node("Add", ["x", "f"], ["sum"]),
          h.make_node("Cast", ["sum"], ["integer"], to=T.INT64), h.make_node("Greater", ["sum", "x"], ["positive"])])
    save("io_batch", ["batch", 2], [("x", T.FLOAT), ("y", T.FLOAT)], [("sum", T.FLOAT), ("delta", T.FLOAT)],
         [h.make_node("Add", ["x", "y"], ["sum"]), h.make_node("Sub", ["x", "y"], ["delta"])],
         "max_batch_size: 8\ndynamic_batching {preferred_batch_size:[4] max_queue_delay_microseconds:250000}\n")
    save("io_nonzero", [4], [("values", T.FLOAT)], [("indices", T.INT64)],
         [h.make_node("NonZero", ["values"], ["indices"])], output_dims=[1, "matches"])
    save("io_strings", ["n"], [("x", T.STRING)], [("echo", T.STRING)], [h.make_node("Identity", ["x"], ["echo"])])


def run_tests(url):
    def infer(model, values, outputs):
        content = json.dumps({"inputs": [
            {"name": k, "shape": list(v.shape), "datatype": t, "data": v.flatten().tolist()} for k,t,v in values
        ], "outputs": [{"name": n} for n in outputs]}).encode()
        req = Request(url + "/v2/models/" + model + "/infer", content, {"Content-Type": "application/json"})
        with urlopen(req, timeout=180) as reply:
            tensors = json.load(reply)["outputs"]
        assert {t["name"] for t in tensors} == set(outputs)
        return {t["name"]: (t["datatype"], np.asarray(t["data"]).reshape(t["shape"])) for t in tensors}

    for length in (3, 7):
        x = np.arange(length, dtype=np.float32)
        y = np.arange(-2, length - 2, dtype=np.int64)
        outputs = infer("io_types", [("offset", "INT64", y), ("x", "FP32", x)], ["positive", "integer", "sum"])
        for name, dtype, expected in [("positive", "BOOL", y > 0), ("integer", "INT64", (x+y).astype(int)),
                                      ("sum", "FP32", x+y)]:
            actual_type, actual = outputs[name]
            assert actual_type == dtype
            np.testing.assert_array_equal(actual, expected)

    for row in ([0, 3, 0, 0], [4, 0, -2, 9], [0, 0, 0, 0]):
        x = np.array(row, dtype=np.float32)
        result = infer("io_nonzero", [("values", "FP32", x)], ["indices"])
        np.testing.assert_array_equal(result["indices"][1], np.array(np.nonzero(x)))

    # Include an empty and an embedded-NUL string; BYTES is a length-prefixed wire format.
    strings = np.array(["", "abc\0xyz", "昇腾"])
    result = infer("io_strings", [("x", "BYTES", strings)], ["echo"])
    assert result["echo"][0] == "BYTES"
    np.testing.assert_array_equal(result["echo"][1], strings)

    def stats():
        with urlopen(url + "/v2/models/io_batch/stats", timeout=10) as reply:
            return json.load(reply)["model_stats"][0]

    def send(i):
        x = np.arange(4, dtype=np.float32).reshape(2, 2) + i*8
        y = np.full_like(x, 2)
        output = ("sum", "delta")[i % 2]
        result = infer("io_batch", [("x", "FP32", x), ("y", "FP32", y)], [output])
        np.testing.assert_array_equal(result[output][1], x+y if output == "sum" else x-y)

    before = stats()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(send, range(4)))
    after = stats()
    assert after["inference_count"] - before["inference_count"] == 8
    executions = after["execution_count"] - before["execution_count"]
    assert 1 <= executions < 4, "Scheduler did not coalesce requests; run against an idle instance"
    print("Passed mixed types, dynamic shapes, string I/O and requested-output selection.")
    print("Processed 8 samples from 4 requests in", executions, "ORT runs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--create", type=Path, metavar="MODEL_REPOSITORY")
    modes.add_argument("--url", metavar="TRITON_HTTP_URL")
    args = parser.parse_args()
    if args.create:
        create_models(args.create)
    else:
        run_tests(args.url.rstrip("/"))
