"""Exercise a private localhost Triton process, using temporary models and the installed backend."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time

import numpy as np
import onnx
from onnx import TensorProto, helper as h, numpy_helper
import onnxruntime as ort
import tritonclient.grpc as grpc
import tritonclient.http as http
from tritonclient.utils import InferenceServerException, shared_memory as shm

ROOT = Path(__file__).resolve().parents[2]
from benchmark import used_bytes
from test_yolo import letterbox

DEPS = Path(os.environ.get("CAMBRICON_DEPS", ROOT / ".deps"))
ART = Path(os.environ.get("TEST_RESULTS_DIR", ROOT / "artifacts"))
MODELS = ROOT / "examples/sigmoid/model_repository"


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def fixture(repo, name, config, model=None):
    version = repo / name / "1"
    version.mkdir(parents=True)
    (version.parent / "config.pbtxt").write_text(config)
    if model is not None:
        shutil.copyfile(model, version / "model.onnx")
    return version


def prepare(repo):
    shutil.copytree(MODELS / "sigmoid", repo / "sigmoid")
    for name, filename in (("yolo", "yolov8n"), ("yolo11", "yolo11n"), ("yolo26", "yolo26n")):
        config = (Path(__file__).parent / "models" / name / "config.pbtxt").read_text()
        fixture(repo, name, config, DEPS / "models" / (filename + ".onnx"))
    # The public example uses a single device. This suite exercises two.
    config_path = repo / "sigmoid/config.pbtxt"
    config = config_path.read_text().replace("mlus: [0]", "mlus: [0, 1]")
    config_path.write_text(config)
    if os.getenv("TRITON_TEST_RATE_LIMIT") == "1":
        limited = config.replace(
            "mlus: [0, 1]",
            'mlus: [0, 1] rate_limiter {resources [{name:"encoder" count:1}]}',
        )
        limited += 'model_warmup [{name:"zeros" batch_size:2 inputs [{key:"x" value:{data_type:TYPE_FP32 dims:[10] zero_data:true}}]}]\n'
        config_path.write_text(limited)
    sigmoid = repo / "sigmoid/1/model.onnx"
    for name, group in {
        "defaultdevices": "kind: KIND_MLU",
        "one": "kind: KIND_MLU count: 1 mlus: [1]",
        "two": "kind: KIND_MLU count: 2 mlus: [0]",
        "baddevice": "kind: KIND_MLU mlus: [999]",
        "duplicated": "kind: KIND_MLU mlus: [1,1]",
        "mixnpu": "kind: KIND_MLU npus: [0]",
        "mixgpu": "kind: KIND_MLU gpus: [0]",
        "mixcpu": "kind: KIND_CPU mlus: [0]",
        "zerocount": "kind: KIND_MLU count: 0",
        "negcount": "kind: KIND_MLU count: -1",
        "negdevice": "kind: KIND_MLU mlus: [-1]",
    }.items():
        fixture(
            repo,
            name,
            config.replace('name: "sigmoid"', f'name: "{name}"').replace(
                "kind: KIND_MLU count: 2 mlus: [0, 1]", group
            ),
            sigmoid,
        )
    fixture(
        repo, "no_mlu_group",
        'backend: "cambricon_onnx"\nmax_batch_size: 8\n',
        sigmoid,
    )
    # The official CPU BLS example hardcodes these two child names. Both children
    # load the same standard FP32 ONNX graph on different MLU ordinals.
    for ordinal, name in enumerate(("addsub_python", "addsub_onnx")):
        dims = [16]
        inputs = [
            h.make_tensor_value_info(f"INPUT{i}", TensorProto.FLOAT, dims)
            for i in range(2)
        ]
        outputs = [
            h.make_tensor_value_info(f"OUTPUT{i}", TensorProto.FLOAT, dims)
            for i in range(2)
        ]
        graph = h.make_graph(
            [
                h.make_node("Mul", ["INPUT0", "ones"], ["x"]),
                h.make_node("Add", ["x", "INPUT1"], ["OUTPUT0"]),
                h.make_node("Sub", ["x", "INPUT1"], ["OUTPUT1"]),
            ],
            name,
            inputs,
            outputs,
            [numpy_helper.from_array(np.ones(16, np.float32), "ones")],
        )
        model = h.make_model(
            graph, ir_version=10, opset_imports=[h.make_opsetid("", 17)]
        )
        version = fixture(
            repo,
            name,
            f'name: "{name}"\nbackend: "cambricon_onnx"\nmax_batch_size: 0\n'
            f"instance_group [{{kind: KIND_MLU mlus: [{ordinal}]}}]\n"
            + "".join(
                f'input [{{name:"INPUT{i}" data_type:TYPE_FP32 dims:[16]}}]\n'
                f'output [{{name:"OUTPUT{i}" data_type:TYPE_FP32 dims:[16]}}]\n'
                for i in range(2)
            ),
        )
        onnx.save_model(
            model,
            str(version / "model.onnx"),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="weights.data",
            size_threshold=0,
        )
    bls = (
        DEPS
        / "upstream/backend/examples/model_repos/bls_models/bls_fp32/config.pbtxt"
    )
    fixture(repo, "bls_fp32", bls.read_text())
    fixture(
        repo,
        "pipeline",
        """name: "pipeline"
platform: "ensemble"
max_batch_size: 8
input [{name:"x" data_type:TYPE_FP32 dims:[10]}]
output [{name:"z" data_type:TYPE_FP32 dims:[10]}]
ensemble_scheduling { step [
{model_name:"sigmoid" model_version:-1 input_map:{key:"x" value:"x"} output_map:{key:"y0" value:"middle"}},
{model_name:"sigmoid" model_version:-1 input_map:{key:"x" value:"middle"} output_map:{key:"y0" value:"z"}}
] }
""",
    )


def infer(module, client, name, values, version=""):
    data = []
    for key, a in values.items():
        item = module.InferInput(key, a.shape, "FP32")
        item.set_data_from_numpy(a)
        data.append(item)
    return client.infer(name, data, model_version=version)


def test(repo, http_url, grpc_url):
    report = {}
    with (
        http.InferenceServerClient(http_url) as hc,
        grpc.InferenceServerClient(grpc_url) as gc,
    ):
        for _ in range(180):
            try:
                if hc.is_server_ready():
                    break
            except (OSError, InferenceServerException):
                pass
            time.sleep(0.5)
        assert hc.is_server_ready() and gc.is_server_ready()
        hc.load_model("sigmoid")
        group = hc.get_model_config("sigmoid")["instance_group"][0]
        proto = gc.get_model_config("sigmoid").config.instance_group[0]
        assert (
            group["kind"] == "KIND_MLU"
            and group["mlus"] == [0, 1]
            and group["count"] == 2
        )
        assert (
            proto.Kind.Name(proto.kind) == "KIND_MLU"
            and list(proto.mlus) == [0, 1]
            and proto.count == 2
        )
        x = np.linspace(-2, 2, 10, dtype=np.float32)[None, :]
        expected = 1 / (1 + np.exp(-x))
        for module, client in ((http, hc), (grpc, gc)):
            np.testing.assert_allclose(
                infer(module, client, "sigmoid", {"x": x}).as_numpy("y0"),
                expected,
                atol=2e-7,
            )

        def call(_):
            np.testing.assert_allclose(
                infer(grpc, gc, "sigmoid", {"x": x}).as_numpy("y0"), expected, atol=2e-7
            )

        with ThreadPoolExecutor(max_workers=32) as pool:
            list(pool.map(call, range(128)))
        stats = hc.get_inference_statistics("sigmoid")["model_stats"][0]
        batches = {
            int(b["batch_size"]): int(b["compute_infer"]["count"])
            for b in stats["batch_stats"]
        }
        assert any(k > 1 and v > 0 for k, v in batches.items()), batches
        report["sigmoid_concurrent_batch_executions"] = batches
        key = "mlu_test_" + str(os.getpid())
        with ExitStack() as stack:
            handle = shm.create_shared_memory_region(key, "/" + key, 2 * x.nbytes)
            stack.callback(shm.destroy_shared_memory_region, handle)
            hc.register_system_shared_memory(key, "/" + key, 2 * x.nbytes)
            stack.callback(hc.unregister_system_shared_memory, key)
            shm.set_shared_memory_region(handle, [x])
            item = http.InferInput("x", x.shape, "FP32")
            item.set_shared_memory(key, x.nbytes)
            output = http.InferRequestedOutput("y0")
            output.set_shared_memory(key, x.nbytes, offset=x.nbytes)
            hc.infer("sigmoid", [item], outputs=[output])
            np.testing.assert_allclose(
                shm.get_contents_as_numpy(handle, np.float32, x.shape, offset=x.nbytes),
                expected,
                atol=2e-7,
            )
        for name in ("defaultdevices", "one", "two"):
            hc.load_model(name)
            call_result = infer(grpc, gc, name, {"x": x})
            np.testing.assert_allclose(call_result.as_numpy("y0"), expected, atol=2e-7)
            hc.unload_model(name)
        for name in (
            "baddevice",
            "negdevice",
            "duplicated",
            "mixgpu",
            "mixnpu",
            "no_mlu_group",
            "mixcpu",
            "negcount",
            "zerocount",
        ):
            try:
                hc.load_model(name)
            except InferenceServerException as e:
                report[name] = str(e)
            else:
                raise AssertionError(f"{name} loaded unexpectedly")
        hc.load_model("pipeline")
        np.testing.assert_allclose(
            infer(http, hc, "pipeline", {"x": x}).as_numpy("z"),
            1 / (1 + np.exp(-expected)),
            atol=2e-7,
        )
        hc.unload_model("pipeline")
        for name in ("addsub_python", "addsub_onnx", "bls_fp32"):
            hc.load_model(name)
        a, b = np.arange(16, dtype=np.float32), np.linspace(-1, 3, 16, dtype=np.float32)
        result = infer(grpc, gc, "bls_fp32", {"INPUT0": a, "INPUT1": b})
        np.testing.assert_allclose(result.as_numpy("OUTPUT0"), a + b)
        np.testing.assert_allclose(result.as_numpy("OUTPUT1"), a - b)
        for name in ("bls_fp32", "addsub_onnx", "addsub_python"):
            hc.unload_model(name)
        shutil.copytree(repo / "sigmoid/1", repo / "sigmoid/2")
        unloaded_memory = []
        for _ in range(3):
            hc.unload_model("sigmoid")
            unloaded_memory.append([used_bytes(i) for i in (0, 1)])
            hc.load_model("sigmoid")
            assert hc.is_model_ready("sigmoid", "2") and not hc.is_model_ready(
                "sigmoid", "1"
            )
            np.testing.assert_allclose(
                infer(http, hc, "sigmoid", {"x": x}, "2").as_numpy("y0"),
                expected,
                atol=2e-7,
            )
        report["board_used_bytes_after_sigmoid_unload"] = unloaded_memory
        assert any(
            i["name"] == "sigmoid" and i.get("version") == "2"
            for i in hc.get_model_repository_index()
        )
        image = letterbox(DEPS / "models/bus.jpg")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        for name in ("yolo", "yolo11", "yolo26"):
            hc.load_model(name)
            cpu = ort.InferenceSession(
                str(repo / name / "1/model.onnx"),
                opts,
                providers=["CPUExecutionProvider"],
            )
            batch_errors = {}
            batches = (1, 3, 8, 2) if name == "yolo26" else (1,)
            for batch in batches:
                sample = np.repeat(image, batch, axis=0)
                feeds = {cpu.get_inputs()[0].name: sample}
                reference = dict(
                    zip((x.name for x in cpu.get_outputs()), cpu.run(None, feeds))
                )
                errors = {}
                for module, client in ((http, hc), (grpc, gc)):
                    result = infer(module, client, name, feeds)
                    for key, wanted in reference.items():
                        y = result.as_numpy(key)
                        np.testing.assert_allclose(y, wanted, rtol=2e-4, atol=2e-3)
                        errors[key] = max(
                            errors.get(key, 0.0), float(np.max(np.abs(y - wanted)))
                        )
                batch_errors[batch] = errors
            report[name + "_max_abs"] = {
                key: max(row[key] for row in batch_errors.values()) for key in errors
            }
            if name == "yolo26":
                report["yolo26_batch_max_abs"] = batch_errors
            seconds = int(os.getenv("TRITON_SOAK_SECONDS", "0"))
            if name == "yolo" and seconds > 0:
                # Each worker owns its gRPC call state and validates every returned output.
                stop_at = time.monotonic() + seconds

                def repeat(_):
                    count = 0
                    while time.monotonic() < stop_at:
                        y = infer(grpc, gc, name, feeds).as_numpy("output0")
                        np.testing.assert_allclose(
                            y, reference["output0"], rtol=2e-4, atol=2e-3
                        )
                        count += 1
                    return count

                with ThreadPoolExecutor(max_workers=4) as pool:
                    report["soak"] = {
                        "seconds": seconds,
                        "workers": 4,
                        "requests_checked": sum(pool.map(repeat, range(4))),
                    }
            hc.unload_model(name)
    return report


def main():
    ART.mkdir(exist_ok=True)
    limited = os.getenv("TRITON_TEST_RATE_LIMIT") == "1"
    stem = "triton-rate-limited" if limited else "triton-integration"
    http_port, grpc_port = port(), port()
    while http_port == grpc_port:
        grpc_port = port()
    with (
        tempfile.TemporaryDirectory() as repo,
        (ART / (stem + ".log")).open("w") as log,
    ):
        repo = Path(repo)
        prepare(repo)
        p = subprocess.Popen(
            [
                str(Path(os.environ["TRITON_INSTALL_PREFIX"]) / "bin/tritonserver"),
                f"--model-repository={repo}",
                "--backend-directory=" + os.environ["TRITON_INSTALL_PREFIX"] + "/backends",
                "--model-control-mode=explicit",
                "--rate-limit=" + ("execution_count" if limited else "off"),
                "--allow-client-shm=true",
                "--http-address=127.0.0.1",
                "--grpc-address=127.0.0.1",
                f"--http-port={http_port}",
                f"--grpc-port={grpc_port}",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "MODEL_REPOSITORY": str(repo)},
        )
        try:
            result = test(repo, f"127.0.0.1:{http_port}", f"127.0.0.1:{grpc_port}")
        finally:
            p.terminate()
            try:
                p.wait(45)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    result["rate_limiter_and_warmup_enabled"] = limited
    events = (ART / (stem + ".log")).read_text()
    for model, ordinals in {
        "yolo": [0, 0, 1, 1],
        "yolo26": [0, 0, 1, 1],
        "defaultdevices": [0, 1],
        "one": [1],
        "two": [0, 0],
    }.items():
        devices = re.findall(
            r"ModelInstanceInitialize: " + model + r"_\S+ \(MLU device (\d+)\)", events
        )
        assert sorted(map(int, devices)) == ordinals, (model, devices)
        result[model + "_instance_ordinals"] = ordinals
    (ART / (stem + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
