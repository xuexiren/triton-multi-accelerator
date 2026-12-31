# 源码构建

**简体中文** | [English](build.en.md)

在目标架构的 Linux 主机或开发容器中，从仓库根目录执行以下命令。可在同一架构的构建机编译，再将安装目录部署到 CPU 架构、系统 ABI、加速运行库和驱动兼容的目标机。以下示例中的 SDK 路径均可替换。

## 公共服务

[根 CMake](../CMakeLists.txt) 统一编译 HTTP、gRPC、Ensemble、日志和统计。服务需要 C++20、CMake ≥ 3.31.8、Ninja、pkg-config、Protobuf、gRPC C++ 和 `grpc_cpp_plugin`。仓库提供 libevhtp 源码和 Boost span 兼容头。确保 `protoc`、C++ 头文件和共享库版本匹配。Core 和 gRPC 共用生成的消息库 `libtriton-model-proto.so`，部署时须一并复制。

ARM64 参考环境为 Ubuntu 22.04、GCC 11.4、CMake 3.31.10、Boost 1.74、Protobuf 3.12.4、gRPC C++ 1.30.2。仅昇腾需要 CPython 3.11 嵌入开发库，参考版本 3.11.14。登临的 Python 用在独立的 SDK 编译子进程中。两个插件均用 C++17。

在已有 GCC 和 Python 3、pip 的 Ubuntu 22.04 容器中，用有安装权限的账号准备其余依赖。也可直接构建 [Dockerfile.core](../packaging/Dockerfile.core) 的 `tools` 阶段。

```bash
apt-get update
apt-get install -y --no-install-recommends libboost-dev libre2-dev libprotobuf-dev \
  protobuf-compiler libgrpc++-dev protobuf-compiler-grpc rapidjson-dev ninja-build libevent-dev libb64-dev libnuma-dev zlib1g-dev pkg-config
python3 -m pip install cmake==3.31.10
```

无需加速卡即可按 [README](../README.zh-CN.md) 验证空服务。部署时从下方选择一个厂商，使用独立的构建目录和安装前缀。`JOBS` 控制 Core 和寒武纪编译并行度，默认 4。切换架构或工具链时换新的构建目录。插件安装在 `$TRITON_INSTALL_PREFIX/backends/<backend>/` 下。

## 登临

需要配套的 DLNNE SDK，含 `include/`、`lib/libdlnne.so`、`lib/libcurt.so`、`env.sh` 和配套 Python/onnx。编译服务不需要 CANN、ORT 或 Python 嵌入库。模型加载时，DLNNE 会调用宿主编译器。运行环境也需要 GCC、G++、C++ 标准库开发头和 libgomp，Ubuntu 可安装 `g++ libgomp1`。部署时需要保留插件目录中的 `compile-model.sh`、`compile-dlnne` 和 `batch_profile.py`。

```bash
export BUILD_DIR="$PWD/build/$(uname -m)-denglin"
export TRITON_INSTALL_PREFIX="$BUILD_DIR/install"
export DENGLIN_SDK_ROOT=/path/to/denglin/sdk
./scripts/build-core.sh
./scripts/build-denglin.sh
python3 tests/smoke_core.py "$TRITON_INSTALL_PREFIX"
```

## 昇腾

需要 CANN toolkit 的 ACL 和驱动头文件及匹配的 ORT 1.23.2，参考环境为 CANN 8.5.0。ORT 路径应包含 `libonnxruntime.so`、版本链接及目标、`libonnxruntime_providers_cann.so`、`libonnxruntime_providers_shared.so`。若 HAL 链接库位于非标准位置，设置 `ASCEND_DEVLIB`。编译插件也需要匹配版本的 `protoc` 和 C++ Protobuf 开发包，部署时使用相同 ABI 的 `libprotobuf`。构建服务时务必开启 CPython 初始化。

```bash
export BUILD_DIR="$PWD/build/$(uname -m)-ascend"
export TRITON_INSTALL_PREFIX="$BUILD_DIR/install"
export CANN_ROOT=/path/to/ascend-toolkit/latest
export ASCEND_ORT_LIB_DIR=/path/to/cann-enabled-ort/lib
TRITON_EMBED_PYTHON=ON ./scripts/build-core.sh
./scripts/build-ascend.sh
python3 tests/smoke_core.py "$TRITON_INSTALL_PREFIX"
```

昇腾支持内嵌权重的 ONNX，也支持 ONNX 的外部权重。将权重按 ONNX 中 `external_data.location` 指定的相对路径放在模型旁边。例如 `1/model.onnx` 引用 `weights/shared.data` 时，将文件放在 `1/weights/shared.data`。模型配置仍只指定 ONNX 文件。不同模型和版本可使用相同的权重文件名。

在测试仓库中可运行 `python3 tests/ascend/verify_external_data.py --create /path/to/test-repository` 生成用例（依赖 Python onnx 和 NumPy）。用显式模型控制启动测试服务后，执行 `python3 tests/ascend/verify_external_data.py --url http://127.0.0.1:8000`，检查首次推理、同名权重隔离、重新加载及缺失文件错误。

## 寒武纪

在匹配的 x86_64 Neuware 开发环境中准备以下输入。此路径也需要 C++20、CMake ≥ 3.31.8 和 libnuma。还需匹配的 libevent、libb64、gRPC、Protobuf 和 RE2 开发包。服务及插件使用仓库中的 r26.11 协议和 Core。

MLU370-S4 双卡参考环境使用 Ubuntu 22.04 容器、GCC 11.4、CMake 3.31.8、Boost 1.85、Protobuf 3.21.12、gRPC C++ 1.54.3、libevent 2.1.13。宿主驱动为 4.20.7，容器内 CNRT 为 6.14.1。更换版本组合时需重新核对 ABI。

| 输入 | 要求 |
|---|---|
| `NEUWARE_HOME` | 含 `include/cnrt.h`、CNRT 和 EP 所需的兼容 CNNL、MLU-OPS 等库 |
| `CAMBRICON_DEPS/ort` | ONNX Runtime 1.24.4 的 `include/`、`lib/`（含 `libonnxruntime.so`） |
| `CAMBRICON_EP_LIBRARY` | 独立项目 `onnxruntime-ep-cambricon` 构建或发布的 `libonnxruntime_ep_cambricon.so`，与目标 CPU、ORT 和 SDK 匹配 |
| `BUILD_DEPS_PREFIX` | 本机安装的构建工具链前缀，含 CMake、Ninja、protoc、gRPC C++、Protobuf、Abseil、Boost、RapidJSON、RE2、libevent、libb64 等，提供 CMake 包和 pkg-config 元数据；默认 `$CAMBRICON_DEPS/builddeps` |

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

在 Ubuntu 中可用 `libb64-dev` 提供 libb64。执行下方命令编译插件和公共服务。仅修改插件时可以单独运行 `./scripts/build-cambricon-backend.sh`。

```bash
./scripts/build-cambricon.sh
```

此入口会编译 HTTP/gRPC 服务、Core 和寒武纪插件，并将 ORT 和 EP 复制到 `$TRITON_INSTALL_PREFIX/backends/cambricon_onnx/`。开发工具的 pkg-config / CMake 元数据应指向本机有效的安装路径。从其他机器直接复制带绝对路径的工具前缀，可能导致配置成功但链接失败。

### 独立 Python wheel

Python 应用可以直接加载寒武纪 EP。打包入口在 [packaging/cambricon/wheel](../packaging/cambricon/wheel)，它编译独立 EP 仓库中的 C++ 和 BANG C 源码，并复用该仓库的 `python/cambricon_session.py`。默认从当前仓库的同级目录 `onnxruntime-ep-cambricon` 读取源码，其他位置可用 `CAMBRICON_EP_SOURCE` 指定绝对路径。

在目标架构的 Neuware 开发环境中，从当前仓库根目录构建。需要 C++17、CMake ≥ 3.18、Ninja、cncc、CNRT、CNNL、CNNL Extra 和 MLU-OPS 开发文件。`ORT_INCLUDE_DIR` 指向包含 `onnxruntime_ep_c_api.h` 的 ORT 1.24.4 头文件目录，也可以通过 `CAMBRICON_DEPS/ort/include` 提供。头文件版本和哈希见 EP 仓库的 `dependencies/sources.lock.json`。

```bash
export NEUWARE_HOME=/usr/local/neuware
export ORT_INCLUDE_DIR=/path/to/onnxruntime-1.24.4/include/onnxruntime/core/session
export CMAKE_BUILD_PARALLEL_LEVEL=4
python3 -m pip install build
python3 -m build --wheel --outdir artifacts packaging/cambricon/wheel
```

wheel 内含 EP 动态库和 Python 封装。安装时 pip 解析 `onnxruntime==1.24.4` 和 NumPy。推理需要 Python ≥ 3.11、可见的 MLU370、匹配驱动和完整的 Neuware 运行库目录，当前 EP 要求 CNNL 1.28.6。只收集 `ldd` 的直接依赖可能导致 CNNL 内核加载失败。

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

`device_id` 是进程内的 CNRT 逻辑序号。`InferenceSession` 接受模型路径或序列化字节，返回原生 ORT 会话。默认 `fallback="strict"`，需要允许 CPU 执行部分节点时传入 `fallback="allow"`。需要进一步定制 ORT 配置时可调用 `mlu.session_options(device_id=0)`。

### 独立 Python 寒武纪 EP 镜像

[Dockerfile.ep](../packaging/cambricon/Dockerfile.ep) 基于 `python:3.11-slim`，通过 uv 安装上面的 wheel、ONNX Runtime 和 NumPy。镜像内置 Neuware 运行库，无需安装 PyTorch、torch-mlu 或 Triton。以下示例适用于 Linux x86_64 和 MLU370，验证过的运行库为 CNNL 1.28.6、CNRT 6.14.1、CNNL Extra 1.12.3 和 MLU-OPS 1.4.2。

从仓库根目录执行，确保 `NEUWARE_HOME` 指向匹配的 SDK。构建上下文只需一个 wheel 和完整的 `lib64` 目录，复制时保留符号链接。

```bash
image=local/onnxruntime-ep-cambricon:0.1.0-ort1.24.4-py311-mlu370
ctx=$(mktemp -d)
mkdir -p "$ctx/neuware/lib64"
cp -a "${NEUWARE_HOME:-/usr/local/neuware}/lib64/." "$ctx/neuware/lib64/"
cp artifacts/onnxruntime_ep_cambricon-0.1.0-py3-none-linux_x86_64.whl "$ctx/"
docker build -f packaging/cambricon/Dockerfile.ep -t "$image" "$ctx"
```

宿主机需安装兼容的 MLU 驱动。下面只映射宿主机的 1 号卡，在容器中使用逻辑序号 0。使用其他卡时同步修改 `cambricon_dev1` 和 `cambricon_ipcm1` 的后缀。验证脚本会检查 Sigmoid 节点的执行后端和数值结果。

```bash
docker run --rm --network none \
  --device /dev/cambricon_ctl \
  --device /dev/cambricon_dev1 --device /dev/cambricon_ipcm1 \
  -v "$PWD/tests:/verify/tests:ro" -v "$PWD/examples:/verify/examples:ro" \
  "$image" python /verify/tests/cambricon/verify_wheel.py --device 0
```

## 交付前检查

复制整个安装前缀，保留可执行权限、动态库版本链接和各插件的辅助文件。SDK、驱动和匹配的运行库须在目标机另行提供。按[运行指南](serve.md)设置环境后，在目标机检查动态依赖。

```bash
ldd "$TRITON_INSTALL_PREFIX/bin/tritonserver"
ldd "$TRITON_INSTALL_PREFIX/lib/libtritonserver.so"
ldd "$TRITON_INSTALL_PREFIX"/backends/*/libtriton_*.so
```

检查输出中有无 `not found`，再加载模型并实际推理。部分 provider 在运行时加载，单靠 `ldd` 无法验证。镜像构建与启动见[容器部署](containers.md)，测试步骤见[开发指南](development.md)。
