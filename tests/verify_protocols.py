"""Wrap a generated batch fixture in an ensemble and check HTTP, gRPC and streaming."""
import argparse
from pathlib import Path
from queue import Queue

import numpy as np


# Each fixture accepts x, y and returns sum as one of its outputs.
FIXTURES = {"ascend": ("io_batch", [2]), "denglin": ("implicit", [3, 4, 4])}


def create(repo, model, dims):
    if not (repo / model / "config.pbtxt").is_file():
        raise ValueError(f"Generate the {model} fixture first")
    root = repo / f"{model}_ensemble"
    (root / "1").mkdir(parents=True, exist_ok=True)
    (root / "config.pbtxt").write_text(f'''
platform: "ensemble"
max_batch_size: 4
input [
  {{name:"x" data_type:TYPE_FP32 dims:{dims}}},
  {{name:"y" data_type:TYPE_FP32 dims:{dims}}}
]
output [{{name:"total" data_type:TYPE_FP32 dims:{dims}}}]
ensemble_scheduling {{
  step [{{
    model_name:"{model}" model_version:-1
    input_map {{key:"x" value:"x"}}
    input_map {{key:"y" value:"y"}}
    output_map {{key:"sum" value:"total"}}
  }}]
}}
''')


def verify(args, model, dims):
    import tritonclient.grpc as grpc
    import tritonclient.http as http

    name = f"{model}_ensemble"
    x = np.arange(2 * np.prod(dims), dtype=np.float32).reshape(2, *dims)
    y = 3 - 2 * x

    def inputs(api):
        tensors = []
        for key, value in (("x", x), ("y", y)):
            tensor = api.InferInput(key, value.shape, "FP32")
            tensor.set_data_from_numpy(value)
            tensors.append(tensor)
        return tensors

    with http.InferenceServerClient(args.http) as hc, grpc.InferenceServerClient(args.grpc) as gc:
        # Negative fixtures can leave unrelated models unavailable. Check this ensemble below.
        assert hc.is_server_live() and gc.is_server_live(client_timeout=10)
        assert hc.get_server_metadata()["version"] == gc.get_server_metadata().version
        gc.load_model(name)
        try:
            assert hc.is_model_ready(name) and gc.is_model_ready(name)
            result = hc.infer(name, inputs(http))
            np.testing.assert_array_equal(result.as_numpy("total"), x + y)
            result = gc.infer(name, inputs(grpc), client_timeout=30)
            np.testing.assert_array_equal(result.as_numpy("total"), x + y)
            replies = Queue()
            gc.start_stream(callback=lambda result, error: replies.put((result, error)), stream_timeout=30)
            try:
                gc.async_stream_infer(name, inputs(grpc))
                result, error = replies.get(timeout=35)
                if error is not None:
                    raise error
                np.testing.assert_array_equal(result.as_numpy("total"), x + y)
            finally:
                gc.stop_stream()
        finally:
            gc.unload_model(name)
    print(name, "HTTP, gRPC and streaming OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=FIXTURES)
    parser.add_argument("--create", type=Path, help="add the ensemble to this test repository")
    parser.add_argument("--http", default="127.0.0.1:8000")
    parser.add_argument("--grpc", default="127.0.0.1:8001")
    args = parser.parse_args()
    if args.create:
        create(args.create, *FIXTURES[args.backend])
    else:
        verify(args, *FIXTURES[args.backend])
