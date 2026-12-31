"""Check a selected YOLO11m model with a photo and a black image."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from infer import detections, infer, prepare

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:18182")
parser.add_argument("--model", choices=["yolo11m_ascend", "yolo11m_denglin"], required=True)
args = parser.parse_args()
expected_version = (Path(__file__).resolve().parents[2] / "src/server/TRITON_VERSION").read_text().strip()
with urlopen(args.url + "/v2") as response:
    version = json.load(response)["version"]
assert version == expected_version, (version, expected_version)
print("Triton", version)
models = {"yolo11m_ascend": ("ascend_onnx", "KIND_NPU"),
          "yolo11m_denglin": ("dlnne_onnx", "KIND_DENGLIN")}
model = args.model
backend, kind = models[model]
with urlopen(args.url + "/v2/models/" + model + "/config") as response:
    config = json.load(response)
assert config["backend"] == backend and config["instance_group"][0]["kind"] == kind, config
print(model, config["instance_group"])
with Image.open(Path(__file__).parent / "samples/grace_hopper.jpg") as photo:
    for label, image in [("photo", photo), ("black", Image.new("RGB", (640, 640)))]:
        data, transform = prepare(image)
        out = infer(args.url, data, model)
        boxes = detections(out, transform, image.size, 0.25, 0.45)
        assert np.isfinite(out).all(), model
        assert (boxes and boxes[0]["label"] == "person") if label == "photo" else not boxes, (model, boxes)
        print(json.dumps({"model": model, "input": label, "detections": boxes}))
