"""Send one image to the yolo11m Triton model and print detections as JSON."""
import argparse
import json
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

# Class order from the ONNX model's names metadata.
LABELS = (
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|"
    "fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|"
    "elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|"
    "skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|"
    "surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|"
    "apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|"
    "potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|"
    "cell phone|microwave|oven|toaster|sink|refrigerator|book|clock|vase|"
    "scissors|teddy bear|hair drier|toothbrush"
).split("|")


def prepare(image):
    width, height = image.size
    scale = 640.0 / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (640 - w) // 2, (640 - h) // 2
    padded = Image.new("RGB", (640, 640), (114, 114, 114))
    padded.paste(image.convert("RGB").resize((w, h), Image.BILINEAR), (left, top))
    tensor = np.asarray(padded, dtype="<f4").transpose(2, 0, 1)[None] / 255.0
    return tensor, (left, top, w / width, h / height)


def infer(url, tensor, model):
    data = tensor.astype("<f4", copy=False).tobytes(order="C")
    header = json.dumps({
        "inputs": [{"name": "images", "shape": list(tensor.shape), "datatype": "FP32",
                    "parameters": {"binary_data_size": len(data)}}],
        "outputs": [{"name": "output0", "parameters": {"binary_data": True}}],
    }).encode("utf-8")
    request = Request(url.rstrip("/") + "/v2/models/{}/versions/1/infer".format(model),
                      data=header + data, headers={
                          "Content-Type": "application/octet-stream",
                          "Inference-Header-Content-Length": str(len(header)),
                      })
    try:
        with urlopen(request, timeout=240) as reply:
            size = int(reply.headers["Inference-Header-Content-Length"])
            meta = json.loads(reply.read(size).decode("utf-8"))["outputs"][0]
            if (meta["name"], meta["datatype"], meta["shape"]) != ("output0", "FP32", [1, 84, 8400]):
                raise ValueError("Unexpected output: {}".format(meta))
            return np.frombuffer(reply.read(), dtype="<f4").reshape(84, 8400)
    except HTTPError as error:
        raise SystemExit("Triton HTTP {}: {}".format(error.code, error.read().decode()))


def detections(output, transform, size, threshold, iou_threshold):
    scores = output[4:].max(axis=0)
    candidates = np.flatnonzero(scores >= threshold)
    classes = output[4:].argmax(axis=0)
    cx, cy, w, h = output[:4]
    boxes = np.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), axis=1)
    areas = np.maximum(w, 0) * np.maximum(h, 0)
    order = candidates[np.argsort(-scores[candidates], kind="mergesort")]
    left, top, sx, sy = transform
    width, height = size
    result = []
    while order.size:
        i, rest = order[0], order[1:]
        xyxy = (boxes[i] - [left, top, left, top]) / [sx, sy, sx, sy]
        xyxy = np.clip(xyxy, 0, [width, height, width, height])
        result.append({"class_id": int(classes[i]), "label": LABELS[classes[i]],
                       "score": round(float(scores[i]), 5), "xyxy": xyxy.round(1).tolist()})
        overlap = np.maximum(0, np.minimum(boxes[i, 2:], boxes[rest, 2:]) -
                             np.maximum(boxes[i, :2], boxes[rest, :2]))
        intersection = overlap.prod(axis=1)
        iou = intersection / np.maximum(areas[i] + areas[rest] - intersection, 1e-9)
        order = rest[(classes[rest] != classes[i]) | (iou <= iou_threshold)]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Image path, or - to read from standard input")
    parser.add_argument("--url", default="http://127.0.0.1:18182")
    parser.add_argument("--model", choices=["yolo11m_ascend", "yolo11m_denglin"], required=True)
    args = parser.parse_args()
    with Image.open(sys.stdin.buffer if args.image == "-" else args.image) as image:
        tensor, transform = prepare(image)
        result = detections(infer(args.url, tensor, args.model), transform, image.size, 0.25, 0.45)
    print(json.dumps(result, ensure_ascii=False, indent=2))
