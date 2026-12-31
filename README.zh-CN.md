# Triton Multi-Accelerator

**简体中文** | [English](README.md)

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

本项目在 Triton Inference Server r26.11（[2.75.0](src/server/TRITON_VERSION)）中增加三种加速卡的设备配置和 ONNX 推理后端。客户端使用 Triton V2 接口，部署人员通过模型目录中的 `config.pbtxt` 选择引擎、逻辑卡号和每卡实例数。适合在已有厂商驱动和 SDK 的 Linux 机器上部署模型、验证批处理和维护设备插件。

三种部署都由 [build-core.sh](scripts/build-core.sh) 编译同一套 **HTTP、gRPC 和 Ensemble** 服务。选择一行即可，编译和运行各自只需要对应厂商的依赖。推理协议由服务端提供，插件负责执行模型。

| 参考环境 | 后端与实例组 | 执行方式 | 原生构建顺序 |
|---|---|---|---|
| ARM64 昇腾 310P | `ascend_onnx` · `KIND_NPU npus: [0]` | ONNX Runtime 1.23.2 + CANN EP | `TRITON_EMBED_PYTHON=ON ./scripts/build-core.sh` → `./scripts/build-ascend.sh` |
| ARM64 登临 MR 5 | `dlnne_onnx` · `KIND_DENGLIN gpus: [0]` | DLNNE 加载时编译 ONNX | `./scripts/build-core.sh` → `./scripts/build-denglin.sh` |
| x86_64 寒武纪 MLU370 | `cambricon_onnx` · `KIND_MLU mlus: [0]` | ONNX Runtime 1.24.4 + 独立 Cambricon EP | `./scripts/build-cambricon.sh` 调用插件和公共服务构建脚本 |

先按[源码构建](docs/build.md)准备环境变量。使用 Docker 时，昇腾执行 `./packaging/build.sh ascend`，登临执行 `./packaging/build.sh denglin`，寒武纪按[容器部署](docs/containers.md)打包原生安装目录。每个镜像只含对应插件。SDK、驱动、ORT 动态库、寒武纪 EP 和 YOLO 权重须另行准备。当前构建未集成 NVIDIA CUDA 后端。

## 快速开始

在 Linux Bash 下执行。已有源码时直接进入仓库根目录。新环境先将 `REPO_URL` 设为实际 Git 地址，再运行以下两行。后续命令都从仓库根目录执行。

```bash
git clone "${REPO_URL:?请设置仓库地址}" triton-multi-accelerator
cd triton-multi-accelerator
```

### 先验证服务，无需设备

开发机需要 Docker、BuildKit 和访问 Ubuntu 22.04 基础镜像、Ubuntu 软件源及 PyPI 的网络。以下命令编译服务并在临时容器中用空模型仓库测试。测试自动选择本地端口，检查存活、就绪、版本、仓库索引和 gRPC 端口监听，随后停止服务。

```bash
docker build --target build -f packaging/Dockerfile.core -t triton-core-check .
docker run --rm -v "$PWD:/repo:ro" -w /repo --entrypoint python3 \
  triton-core-check tests/smoke_core.py /out
```

末行应为 `Triton 2.75.0 HTTP and gRPC listener smoke test passed`。这一步用标准库检查 HTTP API 和 gRPC TCP 连接。实际 gRPC 推理见[设备回归](docs/development.md)。

已有工具链的 Linux 主机可直接执行下列命令。需要 C++20、CMake ≥ 3.31.8、Ninja、gRPC、Protobuf 和[系统开发包](docs/build.md)。此步骤只验证服务，推理还需要设备插件。

```bash
export BUILD_DIR="$PWD/build/$(uname -m)-core"
export TRITON_INSTALL_PREFIX="$BUILD_DIR/install"
./scripts/build-core.sh
python3 tests/smoke_core.py "$TRITON_INSTALL_PREFIX"
```

### 在真机完成第一次推理

- **昇腾或登临**　按[原生构建](docs/build.md)安装对应插件，或按[容器部署](docs/containers.md)构建对应厂商镜像。可用[小模型回归](docs/development.md)生成测试模型，无需下载 YOLO。要观察真实图片的检测结果，按[运行指南](docs/serve.md)准备 YOLO11m。
- **寒武纪**　按[原生构建](docs/build.md)安装服务和插件，用仓库自带的 [Sigmoid 模型](examples/sigmoid/model_repository/sigmoid)运行[首个 HTTP 请求](docs/serve.md)。输入 10 个零应返回 10 个 0.5。

服务就绪后可用以下命令查看版本和已加载的模型。原生服务和寒武纪容器使用 HTTP 8000、gRPC 8001。昇腾或登临容器默认映射到 18182、18183，下面示例中的 HTTP 端口需相应调整。

```bash
api=http://127.0.0.1:8000/v2
curl -fsS "$api/health/ready"
curl -fsS "$api"
curl -fsS -X POST "$api/repository/index" -H 'Content-Type: application/json' -d '{"ready":true}'
```

## 请求如何执行

![Triton 推理请求流程图，展示从 HTTP 或 gRPC 到昇腾、登临和寒武纪后端的调度路径](docs/request-flow.svg)

加载模型时，Core 按 `backend` 加载 `backends/<backend>/libtriton_<backend>.so`，用插件上报的可见设备校验实例组，再按每卡 `count` 创建实例。收到推理请求后，Core 根据配置调度和合批，后端执行并按请求拆分输出，由协议层返回。模型加载成功后仍应做一次真实推理，部分算子会在首次请求时编译。

## 目录与维护入口

```text
CMakeLists.txt          公共服务构建入口，包含 HTTP、gRPC 和 Ensemble
compat/                 CPython 主线程初始化、gRPC 发现和 Boost 兼容头
src/                    固定的 Triton 源码和本项目补丁
  common/protobuf/      模型配置和客户端协议
  core/src/             模型生命周期、设备校验、调度
  server/src/           main、命令行、HTTP 和 gRPC
  triton_backend/       寒武纪后端使用的公共工具
  third_party/libevhtp/ HTTP 服务的内置依赖
backends/               三个插件及登临编译辅助程序
scripts/                原生构建、Python gRPC 客户端生成
packaging/              公共构建环境与各厂商独立的 Docker 配方
examples/               Sigmoid、YOLO11m 配置和客户端
tests/                  服务冒烟、设备回归、共享内存测试
third_party/            ONNX 协议、picojson 和许可证
docs/                   构建、部署、运维和开发指南
```

| 需要完成的工作 | 说明 |
|---|---|
| 准备工具链、SDK、构建和复制安装目录 | [源码构建](docs/build.md) |
| 构建镜像、挂载设备与模型、启动和停止容器 | [容器部署](docs/containers.md) |
| 配置模型、发请求、热加载、定位启动和推理错误 | [服务与排障](docs/serve.md) |
| 阅读调用链、修改协议、运行设备回归 | [开发与测试](docs/development.md) |

上游来源见 [src/UPSTREAM](src/UPSTREAM)。`src/server` 中还保留上游文档、构建工具和 QA 用例，本项目的交付范围以根目录构建入口和上述指南为准。

## 开源许可证

本项目的原创代码采用 [BSD-3-Clause](LICENSE) 开源许可证。

NVIDIA Triton Inference Server 和其他第三方组件保留各自的版权声明，适用各自的许可证。相关许可文件见 [third_party/licenses](third_party/licenses)。
