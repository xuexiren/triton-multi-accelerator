# Serving models and troubleshooting

[简体中文](serve.md) | **English**

Run these commands from the repository root. For native deployments, [build from source](build.en.md) first and keep `TRITON_INSTALL_PREFIX` set. For containers, prepare a model below, follow [Container deployment](containers.en.md) to start the server, then return here to send requests. Inside the container, the model repository is mounted at `/models`.

## 1. Choose a model

Create a subdirectory for each model. Its name must match `name` in the configuration. Place all files for each version in its numbered directory. See the example configurations for [Sigmoid](../examples/sigmoid/model_repository/sigmoid/config.pbtxt) and [YOLO11m](../examples/yolo11m/model_repository).

```text
model_repository/
└── my_model/
    ├── config.pbtxt
    └── 1/
        ├── model.onnx
        └── weights/       Only needed if the ONNX model references this relative directory
```

- Set `backend` to the plugin directory name and `default_model_filename` to the model file inside the version directory. For external weights, preserve the relative directory structure specified by `external_data.location`. Ascend graph mode rejects absolute paths and paths containing `..` for external weights.
- In `instance_group`, `count` sets the number of instances **per device**. Use the logical IDs reported by the backend without duplicates. Specifying a device kind with an empty ID list selects all visible devices of that kind. Cambricon requires an explicit `KIND_MLU`. On a single-card host, replace the sample ID with the visible device's logical ID.
- With `max_batch_size: 0`, `dims` includes the entire shape. When batching is enabled, omit the leading batch dimension from `dims` in the configuration but include it in client requests. The `dynamic_batching` setting lets the scheduler combine compatible requests.

### Sigmoid on Cambricon

The repository includes the model. The default configuration creates two instances on device 0. For multiple devices, set `mlus` to the appropriate logical IDs.

```bash
export MODEL_REPOSITORY="$PWD/examples/sigmoid/model_repository"
export MODEL=sigmoid
```

### YOLO11m on Ascend or Denglin

Prepare an FP32 ONNX model with input `images [1,3,640,640]` and output `output0 [1,84,8400]`. The original example weights have SHA-256 digest `744065d649b82a4bf9f952a633687dd84ffd0d0baf836e568d5572252bee68fb`. Set `TARGET` to `ascend` or `denglin`. Both examples use logical device 0. Create a fresh directory containing only the model for the selected plugin. If you do not have the weights, use the [small-model tests](development.en.md).

```bash
export TARGET=denglin  # For Ascend, set TARGET=ascend
export YOLO11M_ONNX=/path/to/yolo11m.onnx
export MODEL="yolo11m_$TARGET"
mkdir -p build
export MODEL_REPOSITORY=$(mktemp -d "$PWD/build/yolo11m.XXXXXXXX")
install -Dm644 "examples/yolo11m/model_repository/$MODEL/config.pbtxt" "$MODEL_REPOSITORY/$MODEL/config.pbtxt"
install -Dm644 "$YOLO11M_ONNX" "$MODEL_REPOSITORY/$MODEL/1/model.onnx"
```

Denglin requires explicit input and output configurations. Implicit batching supports a fixed leading dimension of 1 (see `reshape` in the example). Explicit batching supports a dynamic leading dimension with all other dimensions fixed. For a fixed leading dimension greater than 1, use the full shape with `max_batch_size: 0`.

## 2. Start the native server

Use the SDK environment from the build. Run only the environment setup block for your accelerator. On Ascend, source the environment script from its actual installation path. The driver paths match the [Ascend image](../packaging/ascend/serve.sh). On Denglin, the compiler subprocess sources `env.sh`. Set `DENGLIN_PYTHON` to an interpreter that can import the matching onnx package. Keep `/tmp` writable.

```bash
# Ascend
source "${CANN_ENV_SCRIPT:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export LD_LIBRARY_PATH="$TRITON_INSTALL_PREFIX/backends/ascend_onnx:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

```bash
# Denglin
export DENGLIN_PYTHON=/dl/python/bin/python3
export SDK_DIR="$DENGLIN_SDK_ROOT" DLI_V2=ON DLICC_PATH="$DENGLIN_SDK_ROOT/bin"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$DENGLIN_SDK_ROOT/lib"
```

```bash
# Cambricon
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64:$BUILD_DEPS_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Start the server in the foreground and press Ctrl+C to stop it. To load two models, specify `--load-model` twice. All three vendors use the same HTTP and gRPC options.

```bash
export LD_LIBRARY_PATH="$TRITON_INSTALL_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$TRITON_INSTALL_PREFIX/bin/tritonserver" \
  --model-repository="$MODEL_REPOSITORY" --backend-directory="$TRITON_INSTALL_PREFIX/backends" \
  --model-control-mode=explicit --load-model="$MODEL" \
  --http-address=127.0.0.1 --http-port=8000 --grpc-address=127.0.0.1 --grpc-port=8001
```

## 3. Send requests from another terminal

```bash
url=http://127.0.0.1:8000  # Ascend and Denglin containers default to http://127.0.0.1:18182
api="$url/v2"
curl -fsS "$api/health/live"
curl -fsS "$api/health/ready"
curl -fsS "$api"
```

Successful health checks return HTTP 200 and may have an empty response body. Check the target model's readiness separately. In the Sigmoid example below, output `y0` should have shape `[1,10]` with all ten values equal to 0.5.

```bash
curl -fsS "$api/models/sigmoid/ready"
curl -fsS "$api/models/sigmoid/infer" -H 'Content-Type: application/json' \
  -d '{"inputs":[{"name":"x","datatype":"FP32","shape":[1,10],"data":[0,0,0,0,0,0,0,0,0,0]}]}'
```

The YOLO client requires NumPy and Pillow. It requests model version 1 using the HTTP binary extension. In this terminal, set `MODEL` to the name of the model you loaded so that `--model` selects it. The response is a JSON array. Each detection includes `class_id`, `label`, `score`, and `xyxy` coordinates in pixels of the original image.

```bash
python3 examples/yolo11m/infer.py --url "$url" \
  --model "$MODEL" examples/yolo11m/samples/grace_hopper.jpg
```

## 4. Update a model

In explicit model control mode, file changes do not take effect automatically. Finish writing the version directory, weights, and configuration before sending a load request. Query the effective configuration, readiness, and execution statistics. Unload the model only when you want to stop serving subsequent requests for it.

```bash
model=my_model  # Replace with the actual model directory name
curl -fsS -X POST "$api/repository/models/$model/load"
curl -fsS "$api/models/$model/config"
curl -fsS "$api/models/$model/ready"
curl -fsS "$api/models/$model/stats"
# Run only when taking the model offline
curl -fsS -X POST "$api/repository/models/$model/unload"
```

## 5. Troubleshooting

| Symptom | What to check |
|---|---|
| gRPC or grpc_cpp_plugin is missing | Install libgrpc++-dev and protobuf-compiler-grpc. Run `pkg-config --modversion grpc++` and `command -v grpc_cpp_plugin`. |
| CMake cannot find Python or Protobuf | Check `cmake --version`, `python3.11-config --embed --ldflags`, `protoc --version`, and the development libraries. Use a new build directory after changing toolchains. |
| Missing `libtritonserver.so` or provider, or an undefined symbol | Run `ldd` as described in [Pre-deployment checks](build.en.md). Verify that the entire installation comes from one build. Check the SDK environment, ORT version, and symlinks. Use only the selected vendor's installation prefix. |
| Connection or readiness check fails | Compare the host and container ports. Read the foreground output or `docker logs`. Use `POST /v2/repository/index` to find model load errors. Initial compilation may take time. |
| No visible devices or invalid device ID | Check the host driver, container device nodes, device ID field, and instance groups. Use `gpus` for Denglin, `npus` for Ascend, and `mlus` for Cambricon. |
| Model loads but inference fails | Compare input names, types, dimensions, and the request batch size with `/config`. Check operator support in the engine. By default, Ascend enables CANN graph mode and disables CPU fallback. Cambricon defaults to `fallback=strict`. |
| Denglin reports `gcc: not found` or missing `cmath` at load time | Run `gcc --version` and `g++ --version` in the server's runtime environment. Install the C++ standard library development headers. For containers, rebuild the Denglin image. |
| Denglin compilation fails | Check execute permissions on `compile-model.sh` and `compile-dlnne`, the SDK's `env.sh`, the matching Python environment, free space in `/tmp`, and the leading dimension of each input. |
| External weight file error | Resolve the relative path stored in the ONNX file. Check the version directory, mount boundaries, and read permissions. Make sure the mounted directory exposes the weights inside the container. |
| gRPC custom fields are missing or descriptor errors occur | Follow [Development and testing](development.en.md) to generate a client compatible with the installed Python Protobuf version. |
| Cambricon logs `no pinned memory pool` during warmup | The message `falling back to non-pinned system memory` means the server switched to regular host memory. Check model readiness and actual inference results. This warning can appear in dual-card warmup tests. |
