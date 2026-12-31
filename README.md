# Triton Multi-Accelerator

[简体中文](README.zh-CN.md) | **English**

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

Triton Multi-Accelerator extends Triton Inference Server r26.11 ([2.75.0](src/server/TRITON_VERSION)) with device configuration and ONNX inference backends for Ascend, Denglin, and Cambricon accelerators. Clients use the Triton V2 API. In each model's `config.pbtxt`, operators select the backend, logical device IDs, and number of instances per device. Use this project to deploy models, test batching, and maintain backend plugins on Linux hosts with the appropriate drivers and SDKs.

All three deployments use [build-core.sh](scripts/build-core.sh) to build the same server with **HTTP, gRPC, and Ensemble** support. The server handles inference protocols, and the plugins run the models. Choose one row below. You only need the vendor dependencies for that target.

| Reference platform | Backend and instance group | Execution engine | Native build order |
|---|---|---|---|
| ARM64 Ascend 310P | `ascend_onnx` · `KIND_NPU npus: [0]` | ONNX Runtime 1.23.2 with the CANN execution provider (EP) | `TRITON_EMBED_PYTHON=ON ./scripts/build-core.sh` → `./scripts/build-ascend.sh` |
| ARM64 Denglin MR 5 | `dlnne_onnx` · `KIND_DENGLIN gpus: [0]` | DLNNE compiles ONNX models at load time | `./scripts/build-core.sh` → `./scripts/build-denglin.sh` |
| x86_64 Cambricon MLU370 | `cambricon_onnx` · `KIND_MLU mlus: [0]` | ONNX Runtime 1.24.4 with the standalone Cambricon EP | `./scripts/build-cambricon.sh` invokes both the plugin and server build scripts |

Set the environment variables in [Building from source](docs/build.en.md). For Docker, run `./packaging/build.sh ascend` or `./packaging/build.sh denglin`. For Cambricon, follow [Container deployment](docs/containers.en.md) to package the native installation. Each image contains only the selected vendor's plugin. Supply the SDKs, drivers, ONNX Runtime (ORT) shared libraries, Cambricon EP, and YOLO weights separately as needed. This build does not include an NVIDIA CUDA backend.

## Quick start

Run the commands in Bash on Linux from the repository root. If you already have the source, change to that directory. Otherwise, set `REPO_URL` to the Git repository URL and run the following commands.

```bash
git clone "${REPO_URL:?Set REPO_URL to the repository URL}" triton-multi-accelerator
cd triton-multi-accelerator
```

### Test the server without an accelerator

You need Docker, BuildKit, and network access to the Ubuntu 22.04 base image, Ubuntu package repositories, and PyPI. The commands below build the server and test it with an empty model repository in a temporary container. The test picks local ports, checks liveness, readiness, the server version, the repository index, and the gRPC listener, then stops the server.

```bash
docker build --target build -f packaging/Dockerfile.core -t triton-core-check .
docker run --rm -v "$PWD:/repo:ro" -w /repo --entrypoint python3 \
  triton-core-check tests/smoke_core.py /out
```

The last line should read `Triton 2.75.0 HTTP and gRPC listener smoke test passed`. This test uses the Python standard library to check the HTTP API and open a TCP connection to the gRPC port. For a real gRPC inference request, see [Hardware regression tests](docs/development.en.md).

If your Linux host already has a toolchain, run the commands below directly. You need C++20, CMake ≥ 3.31.8, Ninja, gRPC, Protobuf, and the [system development packages](docs/build.en.md). This checks the server alone. Inference also requires a device plugin.

```bash
export BUILD_DIR="$PWD/build/$(uname -m)-core"
export TRITON_INSTALL_PREFIX="$BUILD_DIR/install"
./scripts/build-core.sh
python3 tests/smoke_core.py "$TRITON_INSTALL_PREFIX"
```

### Run your first inference on hardware

- **Ascend or Denglin** — [Build and install the plugin](docs/build.en.md) or [build a vendor-specific image](docs/containers.en.md). The [small-model regression tests](docs/development.en.md) generate test models locally, so you can get started without downloading YOLO. For object detection on real images, follow the [YOLO11m setup instructions](docs/serve.en.md).
- **Cambricon** — [Build and install the server and plugin](docs/build.en.md), then [send your first HTTP request](docs/serve.en.md) to the bundled [Sigmoid model](examples/sigmoid/model_repository/sigmoid). Ten zeros should produce ten values of 0.5.

Once the server is ready, check its version and list the loaded models. Native deployments and the Cambricon container use port 8000 for HTTP and 8001 for gRPC. Ascend and Denglin containers map these to host ports 18182 and 18183 by default. For those containers, change the HTTP port below to 18182.

```bash
api=http://127.0.0.1:8000/v2
curl -fsS "$api/health/ready"
curl -fsS "$api"
curl -fsS -X POST "$api/repository/index" -H 'Content-Type: application/json' -d '{"ready":true}'
```

## How Triton handles a request

![HTTP and gRPC requests pass through Triton Core to the Ascend, Denglin, or Cambricon backend.](docs/request-flow.en.svg)

When loading a model, Triton Core reads `backend` and loads `backends/<backend>/libtriton_<backend>.so`. It validates instance groups against the visible devices reported by the plugin, then creates `count` instances per device. For each inference call, Core schedules and batches requests according to the model configuration. The backend runs the model and splits the outputs by request. The protocol layer returns each response. Always send a real request after loading a model because some operators compile on first use.

## Repository layout and guides

```text
CMakeLists.txt          Shared server build with HTTP, gRPC, and Ensemble support
compat/                 CPython main-thread initialization, gRPC discovery, Boost headers
src/                    Pinned Triton sources and local patches
  common/protobuf/      Model configuration and client protocols
  core/src/             Model lifecycle, device validation, scheduling
  server/src/           Entry point, command-line options, HTTP, and gRPC
  triton_backend/       Shared utilities for the Cambricon backend
  third_party/libevhtp/ Bundled HTTP server dependency
backends/               Three backend plugins and the Denglin compiler helpers
scripts/                Native builds and Python gRPC client generation
packaging/              Shared build environment and vendor-specific Dockerfiles
examples/               Sigmoid and YOLO11m configurations and clients
tests/                  Server smoke tests, device regression tests, shared memory tests
third_party/            ONNX protocol definitions, picojson, and licenses
docs/                   Build, deployment, operations, and development guides
```

| Task | Guide |
|---|---|
| Prepare toolchains and SDKs, build the server, and copy the installation | [Building from source](docs/build.en.md) |
| Build images, mount devices and models, and start or stop containers | [Container deployment](docs/containers.en.md) |
| Configure and reload models, send requests, and troubleshoot startup or inference | [Serving models and troubleshooting](docs/serve.en.md) |
| Trace requests, change protocols, and run regression tests on hardware | [Development and testing](docs/development.en.md) |

See [src/UPSTREAM](src/UPSTREAM) for upstream revisions. `src/server` also contains upstream documentation, build tools, and QA tests. The top-level build scripts and the guides above define what this project ships.

## License

Original code in this project is licensed under the [BSD 3-Clause License](LICENSE).

NVIDIA Triton Inference Server and other third-party components retain their respective copyright notices and licenses. See [third_party/licenses](third_party/licenses) for the license files.
