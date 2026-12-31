"""Verify a serving sigmoid model through both V2 protocols."""
import argparse

import numpy as np
import tritonclient.grpc as grpc
import tritonclient.http as http

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--http", default="localhost:8000")
parser.add_argument("--grpc", default="localhost:8001")
args = parser.parse_args()

x = np.linspace(-2, 2, 20, dtype=np.float32).reshape(2, 10)
expected = 1 / (1 + np.exp(-x))
for protocol, address in ((http, args.http), (grpc, args.grpc)):
    with protocol.InferenceServerClient(address) as client:
        assert client.is_model_ready("sigmoid")
        tensor = protocol.InferInput("x", x.shape, "FP32")
        tensor.set_data_from_numpy(x)
        result = client.infer("sigmoid", [tensor]).as_numpy("y0")
        np.testing.assert_allclose(result, expected, atol=2e-7, rtol=0)
        print(f"{address} sigmoid batch 2 OK, max_abs={np.max(np.abs(result-expected))}")
