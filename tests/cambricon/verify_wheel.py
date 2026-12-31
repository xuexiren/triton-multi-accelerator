"""Check the installed wheel with the repository's Sigmoid model."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import onnxruntime_ep_cambricon as mlu


def verify(device_id):
    root = Path(__file__).resolve().parents[2]
    model = root / "examples/sigmoid/model_repository/sigmoid/1/model.onnx"
    x = np.linspace(-2, 2, 10, dtype=np.float32).reshape(1, 10)
    for invalid in ({"device_id": -1}, {"fallback": "invalid"}):
        try:
            mlu.session_options(**invalid)
        except ValueError:
            continue
        raise AssertionError(f"invalid session options accepted: {invalid}")

    for source in (model, model.read_bytes()):
        session = mlu.InferenceSession(source, device_id=device_id)
        assert isinstance(session, ort.InferenceSession)
        owners = [
            group.ep_name
            for group in session.get_provider_graph_assignment_info()
            for node in group.get_nodes()
            if node.name == "Sigmoid_0"
        ]
        assert owners == ["CambriconExecutionProvider"], owners
        y = session.run(["y0"], {"x": x})[0]
        np.testing.assert_allclose(y, 1 / (1 + np.exp(-x)), rtol=1e-5)
    options = mlu.session_options(device_id=device_id, fallback="allow")
    assert options.get_session_config_entry("session.disable_cpu_ep_fallback") == "0"
    print(f"MLU {device_id}: path and bytes sessions passed, Sigmoid assigned to {owners[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    verify(parser.parse_args().device)
