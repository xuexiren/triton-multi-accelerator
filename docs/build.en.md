# Building from source

[简体中文](build.md) | **English**

Run these commands from the repository root on a Linux host or in a development container for the target architecture. You can build on a separate machine and copy the installation to a host with a compatible CPU architecture, system ABI, accelerator runtime, and driver. Replace the sample SDK paths with your own.

## Shared server

The [top-level CMake file](../CMakeLists.txt) builds HTTP, gRPC, Ensemble, logging, and statistics support together. The server requires C++20, CMake ≥ 3.31.8, Ninja, pkg-config, Protobuf, gRPC C++, and `grpc_cpp_plugin`. The repository includes libevhtp sources and a Boost span compatibility header. Match the versions of `protoc`, the C++ headers, and the shared libraries. Core and gRPC share the generated message library `libtriton-model-proto.so`. Include it when deploying the server.

The ARM64 reference environment uses Ubuntu 22.04, GCC 11.4, CMake 3.31.10, Boost 1.74, Protobuf 3.12.4, and gRPC C++ 1.30.2. Only Ascend requires the CPython 3.11 development libraries for embedding. The reference version is 3.11.14. Denglin runs Python in a separate SDK compiler process. Both plugins use C++17.

In an Ubuntu 22.04 container with GCC, Python 3, and pip installed, run the following commands with package installation privileges. Alternatively, build the `tools` stage of [Dockerfile.core](../packaging/Dockerfile.core).

```bash
apt-get update
apt-get install -y --no-install-recommends libboost-dev libre2-dev libprotobuf-dev \
  protobuf-compiler libgrpc++-dev protobuf-compiler-grpc rapidjson-dev ninja-build libevent-dev libb64-dev libnuma-dev zlib1g-dev pkg-config
python3 -m pip install cmake==3.31.10
```

Follow the [README](../README.md) to test the server with an empty model repository and no accelerator. For deployment, choose a vendor below and give it a separate build directory and installation prefix. `JOBS` controls build parallelism for Core and Cambricon and defaults to 4. Use a fresh build directory when switching architectures or toolchains. Plugins install under `$TRITON_INSTALL_PREFIX/backends/<backend>/`.

## Denglin

Use a matching DLNNE SDK with `include/`, `lib/libdlnne.so`, `lib/libcurt.so`, `env.sh`, and the corresponding Python and onnx packages. The server build requires no CANN, ORT, or Python embedding libraries. DLNNE invokes the host compiler when loading a model, so the runtime environment also needs GCC, G++, C++ standard library development headers, and libgomp. On Ubuntu, install `g++ libgomp1`. Keep `compile-model.sh`, `compile-dlnne`, and `batch_profile.py` in the deployed plugin directory.

```bash
export BUILD_DIR="$PWD/build/$(uname -m)-denglin"
export TRITON_INSTALL_PREFIX="$BUILD_DIR/install"
export DENGLIN_SDK_ROOT=/path/to/denglin/sdk
./scripts/build-core.sh
./scripts/build-denglin.sh
python3 tests/smoke_core.py "$TRITON_INSTALL_PREFIX"
```

## Ascend

Install the ACL and driver headers for the CANN toolkit and a compatible ORT 1.23.2 build. The reference environment uses CANN 8.5.0. The ORT directory must contain `libonnxruntime.so`, its versioned symlinks and targets, `libonnxruntime_providers_cann.so`, and `libonnxruntime_providers_shared.so`. Set `ASCEND_DEVLIB` if the HAL link library is in a nonstandard location. Build the plugin with matching versions of `protoc` and the C++ Protobuf development package. Deploy `libprotobuf` with the same ABI. **Enable CPython initialization when building the server.**

```bash
export BUILD_DIR="$PWD/build/$(uname -m)-ascend"
export TRITON_INSTALL_PREFIX="$BUILD_DIR/install"
export CANN_ROOT=/path/to/ascend-toolkit/latest
export ASCEND_ORT_LIB_DIR=/path/to/cann-enabled-ort/lib
TRITON_EMBED_PYTHON=ON ./scripts/build-core.sh
./scripts/build-ascend.sh
python3 tests/smoke_core.py "$TRITON_INSTALL_PREFIX"
```

Ascend supports ONNX models with embedded or external weights. Resolve each `external_data.location` relative to the ONNX file. For example, if `1/model.onnx` references `weights/shared.data`, place the weights at `1/weights/shared.data`. Specify only the ONNX file in the model configuration. Different models and versions can reuse the same weight file name.

To generate test cases in a test repository, run `python3 tests/ascend/verify_external_data.py --create /path/to/test-repository` with the Python onnx and NumPy packages installed. Start the test server in explicit model control mode. Then run `python3 tests/ascend/verify_external_data.py --url http://127.0.0.1:8000` to check first inference, isolation of identically named weight files, model reloads, and missing-file errors.

## Cambricon

Prepare the following dependencies in a compatible x86_64 Neuware development environment. This build also requires C++20, CMake ≥ 3.31.8, libnuma, and matching development packages for libevent, libb64, gRPC, Protobuf, and RE2. The server and plugin use the r26.11 protocol definitions and Core in this repository.

The dual-card MLU370-S4 reference setup uses an Ubuntu 22.04 container with GCC 11.4, CMake 3.31.8, Boost 1.85, Protobuf 3.21.12, gRPC C++ 1.54.3, and libevent 2.1.13. The host driver version is 4.20.7, and the container uses CNRT 6.14.1. Recheck ABI compatibility when changing this combination.

| Input | Requirements |
|---|---|
| `NEUWARE_HOME` | `include/cnrt.h`, CNRT, and compatible versions of CNNL, MLU-OPS, and other libraries required by the execution provider (EP) |
| `CAMBRICON_DEPS/ort` | The `include/` and `lib/` directories from ONNX Runtime 1.24.4, including `libonnxruntime.so` |
| `CAMBRICON_EP_LIBRARY` | `libonnxruntime_ep_cambricon.so` from a build or release of the standalone `onnxruntime-ep-cambricon` project, matching the target CPU, ORT, and SDK |
| `BUILD_DEPS_PREFIX` | Local toolchain prefix with CMake, Ninja, protoc, gRPC C++, Protobuf, Abseil, Boost, RapidJSON, RE2, libevent, libb64, CMake package files, and pkg-config metadata. Defaults to `$CAMBRICON_DEPS/builddeps`. |

```bash
export BUILD_DIR="$PWD/build/$(uname -m)-mlu"
export TRITON_INSTALL_PREFIX="$BUILD_DIR/install"
export NEUWARE_HOME=/path/to/neuware
export CAMBRICON_DEPS=/path/to/dependencies
export BUILD_DEPS_PREFIX="$CAMBRICON_DEPS/builddeps"
export CAMBRICON_EP_LIBRARY=/path/to/libonnxruntime_ep_cambricon.so
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64:$BUILD_DEPS_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$BUILD_DEPS_PREFIX/bin:$PATH"
```

On Ubuntu, install `libb64-dev` for libb64. Run the command below to build the plugin and shared server. If only the plugin changed, run `./scripts/build-cambricon-backend.sh` separately.

```bash
./scripts/build-cambricon.sh
```

This script builds the HTTP/gRPC server, Core, and the Cambricon plugin, then copies ORT and the EP to `$TRITON_INSTALL_PREFIX/backends/cambricon_onnx/`. Check that pkg-config and CMake metadata point to valid local installation paths. Copying a toolchain prefix with absolute paths from another machine can cause linking to fail even if configuration succeeds.

### Standalone Python wheel

Python applications can load the Cambricon EP directly. The build in [packaging/cambricon/wheel](../packaging/cambricon/wheel) compiles C++ and BANG C sources from the standalone EP repository and reuses its `python/cambricon_session.py` wrapper. By default, the build looks for `onnxruntime-ep-cambricon` next to this repository. Set `CAMBRICON_EP_SOURCE` to an absolute path to use a different location.

Build from this repository's root in a Neuware development environment for the target architecture. Install C++17, CMake ≥ 3.18, Ninja, cncc, and the development files for CNRT, CNNL, CNNL Extra, and MLU-OPS. Set `ORT_INCLUDE_DIR` to the ORT 1.24.4 header directory containing `onnxruntime_ep_c_api.h`, or supply the headers under `CAMBRICON_DEPS/ort/include`. See `dependencies/sources.lock.json` in the EP repository for header versions and hashes.

```bash
export NEUWARE_HOME=/usr/local/neuware
export ORT_INCLUDE_DIR=/path/to/onnxruntime-1.24.4/include/onnxruntime/core/session
export CMAKE_BUILD_PARALLEL_LEVEL=4
python3 -m pip install build
python3 -m build --wheel --outdir artifacts packaging/cambricon/wheel
```

The wheel contains the EP shared library and Python wrapper. At install time, pip resolves `onnxruntime==1.24.4` and NumPy. Inference requires Python ≥ 3.11, a visible MLU370, a compatible driver, and the complete Neuware runtime library directory. The current EP requires CNNL 1.28.6. Copying only the direct dependencies reported by `ldd` can prevent CNNL kernels from loading.

```bash
export NEUWARE_HOME=/usr/local/neuware
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 -m pip install artifacts/onnxruntime_ep_cambricon-0.1.0-py3-none-linux_x86_64.whl
python3 tests/cambricon/verify_wheel.py --device 0
```

```python
import numpy as np
import onnxruntime_ep_cambricon as mlu

session = mlu.InferenceSession(
    "examples/sigmoid/model_repository/sigmoid/1/model.onnx", device_id=0
)
x = np.zeros((1, 10), dtype=np.float32)
print(session.run(["y0"], {"x": x})[0])
```

`device_id` is the logical CNRT device index within the process. `InferenceSession` accepts a model path or serialized bytes and returns a native ORT session. The default is `fallback="strict"`. Pass `fallback="allow"` to let the CPU execute some nodes. For finer control over ORT, call `mlu.session_options(device_id=0)`.

### Standalone Python image for the Cambricon EP

[Dockerfile.ep](../packaging/cambricon/Dockerfile.ep) uses `python:3.11-slim` and installs the wheel above, ONNX Runtime, and NumPy with uv. The image includes the Neuware runtime libraries. It requires no PyTorch, torch-mlu, or Triton installation. The example targets Linux x86_64 and MLU370. The tested runtime versions are CNNL 1.28.6, CNRT 6.14.1, CNNL Extra 1.12.3, and MLU-OPS 1.4.2.

Run the commands from the repository root with `NEUWARE_HOME` pointing to the matching SDK. The build context needs just one wheel and the complete `lib64` directory. Preserve symlinks when copying the libraries.

```bash
image=local/onnxruntime-ep-cambricon:0.1.0-ort1.24.4-py311-mlu370
ctx=$(mktemp -d)
mkdir -p "$ctx/neuware/lib64"
cp -a "${NEUWARE_HOME:-/usr/local/neuware}/lib64/." "$ctx/neuware/lib64/"
cp artifacts/onnxruntime_ep_cambricon-0.1.0-py3-none-linux_x86_64.whl "$ctx/"
docker build -f packaging/cambricon/Dockerfile.ep -t "$image" "$ctx"
```

Install a compatible MLU driver on the host. This example exposes only host device 1, which becomes logical device 0 in the container. To select another card, change the suffixes of both `cambricon_dev1` and `cambricon_ipcm1`. The verification script checks which backend executed the Sigmoid node and validates the numerical output.

```bash
docker run --rm --network none \
  --device /dev/cambricon_ctl \
  --device /dev/cambricon_dev1 --device /dev/cambricon_ipcm1 \
  -v "$PWD/tests:/verify/tests:ro" -v "$PWD/examples:/verify/examples:ro" \
  "$image" python /verify/tests/cambricon/verify_wheel.py --device 0
```

## Pre-deployment checks

Copy the entire installation prefix, preserving executable permissions, versioned library symlinks, and plugin helper files. Provide the SDK, driver, and compatible runtime libraries separately on the target host. Set up the environment as described in [Serving models](serve.en.md), then check dynamic dependencies on the target.

```bash
ldd "$TRITON_INSTALL_PREFIX/bin/tritonserver"
ldd "$TRITON_INSTALL_PREFIX/lib/libtritonserver.so"
ldd "$TRITON_INSTALL_PREFIX"/backends/*/libtriton_*.so
```

Look for `not found` in the output. Load a model and run inference as well, since some providers load at runtime and cannot be verified with `ldd` alone. See [Container deployment](containers.en.md) for image builds and startup, and [Development and testing](development.en.md) for test procedures.
