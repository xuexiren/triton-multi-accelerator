"""Run local OCR and RF-DETR exports through strict KIND_MLU models over HTTP and gRPC."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import onnxruntime as ort

from test_ocr_rfdetr import ATOL, RTOL, BASIC, sample
from test_triton import grpc, http, infer, port


def tensor_config(kind, value):
    dims = ",".join(str(n if isinstance(n, int) else -1) for n in value.shape)
    return f'{kind} [{{name:"{value.name}" data_type:TYPE_FP32 dims:[{dims}]}}]\n'


def prepare(repo, fixtures, device):
    data = {}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = BASIC
    for model in ("v5-det", "v5-rec", "v6-det", "v6-rec", "rfdetr"):
        path = (fixtures / "export" / (model + ".onnx")).resolve()
        cpu = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        name = model.replace("-", "_")
        version = repo / name / "1"
        version.mkdir(parents=True)
        (version / "model.onnx").symlink_to(path)
        config = (
            f'name:"{name}"\nbackend:"cambricon_onnx"\nmax_batch_size:0\n'
            f"instance_group [{{kind:KIND_MLU count:1 mlus:[{device}]}}]\n"
            'parameters {key:"fallback" value:{string_value:"strict"}}\n'
        )
        (version.parent / "config.pbtxt").write_text(
            config
            + "".join(tensor_config("input", v) for v in cpu.get_inputs())
            + "".join(tensor_config("output", v) for v in cpu.get_outputs())
        )
        inputs = {cpu.get_inputs()[0].name: sample(fixtures, model)}
        expected = dict(zip([v.name for v in cpu.get_outputs()], cpu.run(None, inputs)))
        data[name] = (inputs, expected)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", type=Path, default=Path(".deps/models/ocr-rfdetr"))
    p.add_argument("--device", type=int, default=0)
    p.add_argument(
        "--output", type=Path, default=Path("artifacts/ocr-rfdetr-triton.json")
    )
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    hp, gp = port(), port()
    while gp == hp:
        gp = port()
    records = {}
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        data = prepare(repo, args.fixtures, args.device)
        argv = [
            str(Path(os.environ["TRITON_INSTALL_PREFIX"]) / "bin/tritonserver"),
            f"--model-repository={repo}",
            "--backend-directory=" + os.environ["TRITON_INSTALL_PREFIX"] + "/backends",
            "--model-control-mode=explicit",
            "--http-address=127.0.0.1",
            "--grpc-address=127.0.0.1",
            f"--http-port={hp}",
            f"--grpc-port={gp}",
        ]
        with args.output.with_suffix(".server.log").open("w") as log:
            server = subprocess.Popen(
                argv,
                env={**os.environ, "MODEL_REPOSITORY": str(repo)},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                with (
                    http.InferenceServerClient(f"127.0.0.1:{hp}") as hc,
                    grpc.InferenceServerClient(f"127.0.0.1:{gp}") as gc,
                ):
                    for _ in range(120):
                        if server.poll() is not None:
                            raise RuntimeError(
                                f"Triton exited with status {server.returncode}"
                            )
                        try:
                            if hc.is_server_ready():
                                break
                        except OSError:
                            pass
                        time.sleep(0.25)
                    else:
                        raise RuntimeError("Triton readiness timed out")
                    for name, (inputs, expected) in data.items():
                        hc.load_model(name)
                        row = {}
                        for protocol, module, client in (
                            ("http", http, hc),
                            ("grpc", grpc, gc),
                        ):
                            out = infer(module, client, name, inputs)
                            row[protocol] = {}
                            for key, ref in expected.items():
                                y = out.as_numpy(key)
                                assert y.shape == ref.shape and y.dtype == ref.dtype
                                np.testing.assert_allclose(y, ref, rtol=RTOL, atol=ATOL)
                                row[protocol][key] = float(np.abs(y - ref).max())
                        hc.unload_model(name)
                        records[name] = row
                        print(name, row, flush=True)
            finally:
                server.terminate()
                try:
                    server.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
