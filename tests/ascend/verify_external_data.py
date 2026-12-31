"""Create external-weight models and check them on an explicit-control Ascend Triton server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


MODELS = {"external_weights_a": 3, "external_weights_b": 9, "external_weights_inline": 5}
MISSING = "external_weights_missing"


def create(repository):
    import numpy as np
    import onnx
    from onnx import TensorProto, external_data_helper, helper, numpy_helper

    for name, bias in {**MODELS, MISSING: 7}.items():
        version = repository / name / "1"
        assets = version / "weights"
        assets.mkdir(parents=True, exist_ok=True)
        tensors = []
        for key, value in (("bias", bias), ("scale", 2)):
            tensor = numpy_helper.from_array(np.full(8, value, dtype=np.float32), key)
            if name != "external_weights_inline":
                location = "weights/" + key + ".data"
                if name != MISSING or key != "bias":
                    (version / location).write_bytes(bytes(64) + tensor.raw_data)
                external_data_helper.set_external_data(tensor, location, offset=64, length=len(tensor.raw_data))
                tensor.ClearField("raw_data")
            tensors.append(tensor)
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
        nodes = [helper.make_node("Add", ["x", "bias"], ["added"]),
                 helper.make_node("Mul", ["added", "scale"], ["y"])]
        # A and B have byte-identical ONNX graphs and different sidecar contents.
        model = helper.make_model(helper.make_graph(nodes, "external_data", [x], [y], tensors),
                                  opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        (version / "model.onnx").write_bytes(model.SerializeToString())
        (version.parent / "config.pbtxt").write_text(
            'backend: "ascend_onnx"\nmax_batch_size: 0\ninstance_group [{kind: KIND_NPU npus:[0]}]\n'
            'input [{name:"x" data_type:TYPE_FP32 dims:[1,8]}]\n'
            'output [{name:"y" data_type:TYPE_FP32 dims:[1,8]}]\n'
            'parameters {key:"disable_cpu_ep_fallback" value:{string_value:"1"}}\n'
        )


def verify(url):
    def post(path, body=None):
        data = b"" if body is None else json.dumps(body).encode()
        req = Request(url + "/v2/" + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=180) as reply:
            return reply.read()

    def control(name, action):
        post("repository/models/" + name + "/" + action)

    def infer(name):
        values = list(range(8))
        body = {"inputs": [{"name": "x", "shape": [1, 8], "datatype": "FP32", "data": values}]}
        output = json.loads(post("models/" + name + "/infer", body))["outputs"][0]
        expected = [2 * (v + MODELS[name]) for v in values]
        assert output["data"] == expected, (name, output, expected)

    with ThreadPoolExecutor(3) as pool:
        try:
            list(pool.map(lambda name: control(name, "load"), MODELS))
            list(pool.map(infer, MODELS))
            control("external_weights_a", "unload")
            control("external_weights_a", "load")
            list(pool.map(infer, MODELS))
            try:
                control(MISSING, "load")
            except HTTPError as exc:
                detail = exc.read().decode()
                assert "bias.data" in detail, detail
            else:
                raise AssertionError("Loaded a model with a missing external weight")
            print("Passed same-name external files, nested paths, offsets, concurrent inference, "
                  "reload, inline weights and missing-file diagnostics.")
        finally:
            for name in MODELS:
                control(name, "unload")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    mode = options.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create", type=Path, metavar="MODEL_REPOSITORY")
    mode.add_argument("--url", metavar="TRITON_HTTP_URL")
    args = options.parse_args()
    if args.create:
        create(args.create)
    else:
        verify(args.url.rstrip("/"))
