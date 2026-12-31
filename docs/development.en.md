# Development and regression testing

[简体中文](development.md) | **English**

## Code entry points

1. The [top-level CMake file](../CMakeLists.txt) builds the shared Core and the HTTP and gRPC endpoints. Core and the server link to the same `libtriton-model-proto.so` to avoid registering descriptors twice. Only Ascend enables `TRITON_EMBED_PYTHON`. Its [compatibility entry point](../compat/server_main.cc) initializes CPython and threading on the main thread before calling the renamed upstream entry point `TritonServerMain`. This lets CANN worker threads import compiler modules.
2. [main.cc](../src/server/src/main.cc) parses server arguments, initializes Core, and starts the protocol endpoints. [backend_manager.cc](../src/core/src/backend_manager.cc) resolves exported plugin symbols dynamically. Check it before removing any `TRITONBACKEND_*` function that appears to have no static callers.
3. The [model configuration protocol](../src/common/protobuf/model_config.proto) and [C API](../src/core/include/triton/core/tritonserver.h) define instance kinds. Backends report devices through `TRITONBACKEND_GetBackendAttribute`. [Configuration processing](../src/core/src/model_config_utils.cc) validates device IDs, [instance management](../src/core/src/backend_model.cc) creates instances, and the [rate limiter](../src/core/src/rate_limiter.cc) manages scheduling resources.
4. Plugins bind a logical device in `TRITONBACKEND_ModelInstanceInitialize` and execute requests in `TRITONBACKEND_ModelInstanceExecute`. When adding a device, review protocol field numbers, instance kind strings, device lists, scheduling resources, model configurations, and build and deployment scripts together. Preserve existing enum values and field numbers.

| Plugin | Implementation |
|---|---|
| [ascend_onnx](../backends/ascend_onnx) | `ascend_onnx.cc` creates ORT sessions and handles inputs and outputs. `external_data.cc` parses external weights using the [ONNX protocol](../third_party/onnx/ascend_model.proto) and rewrites paths in the graph used by the CANN session. Defaults are `enable_cann_graph=1`, `disable_cpu_ep_fallback=1`, `dump_om_model=0`, and `intra_op_thread_count=1`. Set each value using `string_value` in `parameters`. |
| [dlnne_onnx](../backends/dlnne_onnx) | `backend.cc` launches `compile-model.sh`. With batching enabled, `batch_profile.py` inspects the leading dimension before `compile-dlnne` runs. Fixed shapes and implicit batching produce a serialized engine. For explicit batching, `batch_worker.cc` runs inference in an SDK subprocess using device IPC or shared host buffers. |
| [cambricon_onnx](../backends/cambricon_onnx/src) | `onnxruntime_loader.cc` registers `libonnxruntime_ep_cambricon.so` from the plugin directory and discovers MLUs. `onnxruntime.cc` handles models, requests, and readiness probes. The default is `fallback=strict`. |

## Test setup

Run the test scripts directly from the repository root. Use a dedicated, idle test server because some scripts load, reload, or unload models and check error responses. Avoid `python -O` because it disables assertions. First run `tests/smoke_core.py` as described in [Building from source](build.en.md) to check the HTTP API and gRPC listener.

Use a separate Python 3.11 environment for the client to keep the vendor SDK's Python environment intact. For small-model HTTP tests, NumPy and onnx are sufficient. YOLO image tests also need Pillow. The following commands install one set of client dependency versions.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==2.4.6 onnx==1.23.2 Pillow==13.0.0
```

## ARM64 regression tests with small models

### Create an isolated test repository

Set `TARGET` to generate models only for the selected accelerator. The tests use logical device 0. The repository includes deliberately invalid models, so **do not load all models at startup**.

```bash
export TARGET=denglin  # For Ascend, set TARGET=ascend
mkdir -p build
export MODEL_REPOSITORY=$(mktemp -d "$PWD/build/regression.XXXXXXXX")
case "$TARGET" in
  ascend)
    python3 tests/ascend/verify_io.py --create "$MODEL_REPOSITORY"
    python3 tests/ascend/verify_external_data.py --create "$MODEL_REPOSITORY"
    ;;
  denglin)
    python3 tests/denglin/verify_batch.py --create "$MODEL_REPOSITORY"
    ;;
esac
python3 tests/verify_protocols.py "$TARGET" --create "$MODEL_REPOSITORY"
```

### Start the test server

For a [vendor-specific container](containers.en.md), use the model repository you just created. Choose a unique container name and unused ports. Continue testing in the same terminal.

```bash
export CONTAINER_NAME="triton-$TARGET-regression"
export HTTP_PORT=18182 GRPC_PORT=18183
./packaging/start.sh "$TARGET" --model-control-mode=explicit --allow-client-shm=true
url="http://127.0.0.1:$HTTP_PORT"
```

For a native deployment, set the SDK and shared library paths as described in [Serving models](serve.en.md), then start the server below. In a second terminal, activate the test environment, set the same `TARGET`, and run `HTTP_PORT=8000 GRPC_PORT=8001 url=http://127.0.0.1:8000`.

```bash
"$TRITON_INSTALL_PREFIX/bin/tritonserver" \
  --backend-directory="$TRITON_INSTALL_PREFIX/backends" --model-repository="$MODEL_REPOSITORY" \
  --model-control-mode=explicit --allow-client-shm=true \
  --http-address=127.0.0.1 --http-port=8000 --grpc-address=127.0.0.1 --grpc-port=8001
```

### Run the tests for your accelerator

Wait until `curl -fsS "$url/v2/health/ready"` succeeds, then run the tests for the selected device.

**Ascend.** The I/O tests enable CPU fallback and disable CANN graph mode. They cover mixed data types, dynamic shapes, strings, requested outputs, and batching. The external weights test disables CPU fallback and handles model loading and unloading itself.

```bash
for model in io_batch io_nonzero io_strings io_types; do
  curl -fsS -X POST "$url/v2/repository/models/$model/load"
done
python3 tests/ascend/verify_io.py --url "$url"
python3 tests/ascend/verify_external_data.py --url "$url"
```

You can also send a single-sample request. Expect `[4,6]` for `sum` and `[-2,-2]` for `delta`.

```bash
curl -fsS "$url/v2/models/io_batch/infer" -H 'Content-Type: application/json' \
  -d '{"inputs":[{"name":"x","shape":[1,2],"datatype":"FP32","data":[1,2]},{"name":"y","shape":[1,2],"datatype":"FP32","data":[3,4]}]}'
```

**Denglin.** The test loads its own models and covers implicit, explicit, and fixed batch sizes, requests above the batch limit, and invalid models.

```bash
python3 tests/denglin/verify_batch.py --url "$url"
```

### HTTP, gRPC, and Ensemble

Two models are designed to fail. `external_weights_missing` lacks external weights, and `wrong` has an invalid batch dimension. After these load failures, strict readiness checks may cause `/v2/health/ready` to return 400. Check `/v2/models/<model-name>/ready` for the status of a specific model. Remove the test container when finished and keep these invalid models out of production repositories.

Run your vendor's regression tests first. The protocol test loads an ensemble over gRPC and sends the same two FP32 tensors over HTTP, unary gRPC, and streaming gRPC. It checks that the output equals the sum of the tensors, then unloads the ensemble. Expect `HTTP, gRPC and streaming OK`. For inference alone, use tritonclient directly. To read custom instance group fields, follow the client generation steps below to match the protocol definitions in this repository.

```bash
python3 -m pip install 'tritonclient[http,grpc]==2.75.0'
python3 tests/verify_protocols.py "$TARGET" --http "127.0.0.1:$HTTP_PORT" --grpc "127.0.0.1:$GRPC_PORT"
```

### System shared memory

Enable `--allow-client-shm=true` only when needed on a trusted test server. The test uses `multiprocessing.shared_memory` from Python 3.8 or later. It requires read and write access and must share the server's IPC namespace. Denglin uses a separate device IPC mechanism internally. The example runs the test inside the server container and selects models by vendor.

```bash
docker cp tests/verify_system_shm.py "$CONTAINER_NAME:/tmp/"
case "$TARGET" in
  ascend) models=(io_batch) ;;
  denglin) models=(implicit explicit) ;;
esac
for model in "${models[@]}"; do
  docker exec "$CONTAINER_NAME" python3 /tmp/verify_system_shm.py \
    --url http://127.0.0.1:8000 "$model"
done
```

For a native server, run `python3 tests/verify_system_shm.py --url "$url" io_batch` for Ascend. For Denglin, substitute `implicit` and `explicit` in separate runs. When finished, [stop and remove the test container](containers.en.md) or press Ctrl+C to stop the native server.

## Verify Cambricon on the target host

These steps require an x86_64 Neuware environment and the MLU runtime. Start Sigmoid as described in [Serving models](serve.en.md). Client tests require NumPy and tritonclient with HTTP and gRPC support. To read custom device enums and IDs, also generate the project's model configuration descriptors.

```bash
python3 -m pip install 'tritonclient[http,grpc]==2.75.0' grpcio-tools==1.81.2 protobuf==6.33.6
./scripts/build-grpc-client.sh
export PYTHONPATH="$PWD/build/client${PYTHONPATH:+:$PYTHONPATH}"
python3 examples/sigmoid/smoke.py --http 127.0.0.1:8000 --grpc 127.0.0.1:8001
```

Both endpoints should print `sigmoid batch 2 OK`. The generation script prefers `grpc_tools.protoc` from the active interpreter and falls back to the system `protoc`. Python descriptors generated by system protoc 3.12 are incompatible with newer Python Protobuf releases. Remove the generated directory from `PYTHONPATH` before regenerating the client.

### Dual-card readiness and BYTES regression tests

Stop the Sigmoid example if it occupies the test ports, or use an isolated container network. This test simulates a queue synchronization failure on device 0. It checks that device 1 remains available and that HTTP and gRPC readiness recover. It also tests JSON and binary strings, invalid lengths, and batching. Set `LD_PRELOAD` only for this isolated test process. The commands require an installed server, the Neuware development environment, the client generated above, and onnx.

```bash
mkdir -p build
work=$(mktemp -d "$PWD/build/mlu-readiness.XXXXXXXX")
python3 tests/cambricon/test_readiness_bytes.py prepare "$work/models"
g++ -fPIC -shared -std=c++17 -I"$NEUWARE_HOME/include" \
  tests/cambricon/fail_queue_sync.cc -L"$NEUWARE_HOME/lib64" -lcnrt -ldl \
  -o "$work/fail_queue_sync.so"
(
  set -e
  CAMBRICON_TEST_FAULT_FILE="$work/fault" LD_PRELOAD="$work/fail_queue_sync.so" \
    "$TRITON_INSTALL_PREFIX/bin/tritonserver" --model-repository="$work/models" \
    --backend-directory="$TRITON_INSTALL_PREFIX/backends" --model-control-mode=explicit \
    --http-address=127.0.0.1 --grpc-address=127.0.0.1 >"$work/server.log" 2>&1 &
  pid=$!
  trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid"' EXIT
  for i in {1..40}; do
    kill -0 "$pid"
    if curl -fs http://127.0.0.1:8000/v2/health/ready; then break; fi
    sleep 0.5
  done
  python3 tests/cambricon/test_readiness_bytes.py verify "$work/fault" \
    --http 127.0.0.1:8000 --grpc 127.0.0.1:8001
)
```

### Multi-model integration tests

Both test suites start temporary servers on dedicated local ports. Reuse `CAMBRICON_DEPS`, `TRITON_INSTALL_PREFIX`, and the runtime library paths from the build. Set `CAMBRICON_EP_ROOT` to the full path of the standalone EP source tree. Keep the modules targeted by symlinks in `scripts/`. Install onnxruntime in the Python environment for CPU reference results. The reference host uses Python 3.11.14, onnxruntime 1.24.4, onnx 1.20.1, NumPy 2.2.6, tritonclient 2.69.0, and Python Protobuf 6.33.6. Its descriptors were generated with protoc 3.21.12.

- The dual-card test reads `yolov8n.onnx`, `yolo11n.onnx`, `yolo26n.onnx`, and `bus.jpg` from `$CAMBRICON_DEPS/models/`. It also requires `$CAMBRICON_DEPS/upstream/backend/examples/model_repos/bls_models/bls_fp32/config.pbtxt` and `$TRITON_INSTALL_PREFIX/backends/bls/libtriton_bls.so`. Supply the BLS plugin separately in the test environment. Set `TRITON_TEST_RATE_LIMIT=1` to test resource rate limiting and model warmup as well.
- The OCR and RF-DETR tests require the EP's data preparation modules, OpenCV, pyclipper, PyYAML, and a model directory containing `export/` and sample data. The example uses device 1. On a single-card host, substitute the actual device ID.

```bash
export PYTHONPATH="${CAMBRICON_EP_ROOT:?Set CAMBRICON_EP_ROOT to the EP source directory}/scripts:$PYTHONPATH"
python3 tests/cambricon/test_triton.py
python3 tests/cambricon/test_ocr_rfdetr_triton.py \
  --fixtures "$CAMBRICON_DEPS/models/ocr-rfdetr" --device 1
```

## Sync with upstream

See [src/UPSTREAM](../src/UPSTREAM) for component revisions. Cambricon's [original-sources.lock.json](../backends/cambricon_onnx/original-sources.lock.json) records the sources used for the port. If you have a local baseline branch, use `git diff upstream-r26.11..HEAD -- src/core src/common src/server` to inspect committed changes. Use `git diff` separately for unstaged changes. During upgrades, compare the local protocol and compatibility patches, regenerate the client, and verify each accelerator. Upstream QA also covers other frameworks and hardware, so the default build disables `BUILD_TESTING`.
