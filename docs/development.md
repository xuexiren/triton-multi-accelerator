# 开发与回归测试

**简体中文** | [English](development.en.md)

## 代码入口

1. [根 CMake](../CMakeLists.txt) 编译公共 Core、HTTP 和 gRPC 端点。Core 和服务端链接同一份 `libtriton-model-proto.so`，避免重复注册描述符。只有昇腾启用 `TRITON_EMBED_PYTHON`，由[兼容入口](../compat/server_main.cc)先在主线程初始化 CPython 和 threading，再调用改名后的上游 `TritonServerMain`，便于 CANN 工作线程导入编译器模块。
2. [main.cc](../src/server/src/main.cc) 解析服务参数、初始化 Core 并启动协议端点。[backend_manager.cc](../src/core/src/backend_manager.cc) 动态解析插件导出符号。删除看似没有静态调用者的 `TRITONBACKEND_*` 函数前必须检查这里。
3. [模型配置协议](../src/common/protobuf/model_config.proto)和 [C API](../src/core/include/triton/core/tritonserver.h) 定义实例类型。后端通过 `TRITONBACKEND_GetBackendAttribute` 上报设备。[配置处理](../src/core/src/model_config_utils.cc)校验卡号，[实例管理](../src/core/src/backend_model.cc)创建实例，[限流器](../src/core/src/rate_limiter.cc)管理调度资源。
4. 插件在 `TRITONBACKEND_ModelInstanceInitialize` 绑定逻辑设备，在 `TRITONBACKEND_ModelInstanceExecute` 执行请求。新增设备时同步核对协议字段编号、实例类型字符串、设备列表、调度资源、模型配置、构建与部署脚本。保留已有枚举值和字段编号。

| 插件 | 关键实现 |
|---|---|
| [ascend_onnx](../backends/ascend_onnx) | `ascend_onnx.cc` 创建 ORT 会话并处理输入输出。`external_data.cc` 用 [ONNX 协议](../third_party/onnx/ascend_model.proto) 解析外部权重，在 CANN 会话使用的图中重写路径。默认 `enable_cann_graph=1`、`disable_cpu_ep_fallback=1`、`dump_om_model=0`、`intra_op_thread_count=1`，配置值用 `parameters` 的 `string_value` |
| [dlnne_onnx](../backends/dlnne_onnx) | `backend.cc` 启动 `compile-model.sh`。启用批处理时由 `batch_profile.py` 识别首维，再执行 `compile-dlnne`。固定形状或隐式批处理返回序列化引擎。显式批处理由 `batch_worker.cc` 在 SDK 子进程执行，可用设备 IPC 或共享主机缓冲区 |
| [cambricon_onnx](../backends/cambricon_onnx/src) | `onnxruntime_loader.cc` 注册插件旁的 `libonnxruntime_ep_cambricon.so` 并发现 MLU。`onnxruntime.cc` 处理模型、请求和就绪探测。默认 `fallback=strict` |

## 测试准备

从仓库根目录运行。测试脚本直接调用，部分会加载、重载、卸载模型或验证失败响应，使用独立的空闲测试服务。勿使用 `python -O`，它会关闭断言。先按[构建指南](build.md)运行 `tests/smoke_core.py` 验证 HTTP API 和 gRPC 监听端口。

建议使用独立的 Python 3.11 客户端环境，避免影响厂商 SDK 自带 Python。仅测试 HTTP 小模型时安装 NumPy、onnx 即可。Pillow 用于 YOLO 图片。以下为一组客户端依赖版本。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==2.4.6 onnx==1.23.2 Pillow==13.0.0
```

## ARM64 小模型回归

### 创建独立的测试仓库

设置 `TARGET`，只创建对应设备的模型。用例选逻辑卡 0。仓库包含故意构造的失败用例，启动时不要加载全部模型。

```bash
export TARGET=denglin  # 昇腾请改为 ascend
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

### 启动测试服务

使用[对应厂商的镜像](containers.md)时沿用上面的仓库，指定独立容器名和未占用的端口。在同一终端继续测试。

```bash
export CONTAINER_NAME="triton-$TARGET-regression"
export HTTP_PORT=18182 GRPC_PORT=18183
./packaging/start.sh "$TARGET" --model-control-mode=explicit --allow-client-shm=true
url="http://127.0.0.1:$HTTP_PORT"
```

原生环境先按[运行指南](serve.md)设置 SDK 和动态库路径。在另一个终端激活测试环境并设置相同的 `TARGET` 及 `HTTP_PORT=8000 GRPC_PORT=8001 url=http://127.0.0.1:8000`。

```bash
"$TRITON_INSTALL_PREFIX/bin/tritonserver" \
  --backend-directory="$TRITON_INSTALL_PREFIX/backends" --model-repository="$MODEL_REPOSITORY" \
  --model-control-mode=explicit --allow-client-shm=true \
  --http-address=127.0.0.1 --http-port=8000 --grpc-address=127.0.0.1 --grpc-port=8001
```

### 按厂商执行回归

等 `curl -fsS "$url/v2/health/ready"` 成功后执行匹配所选设备的用例。

**昇腾**的 I/O 用例允许 CPU 回退并关闭 CANN 图模式。它验证混合类型、动态形状、字符串、指定输出和合批。外部权重测试禁用 CPU 回退，自行控制模型加载和卸载。

```bash
for model in io_batch io_nonzero io_strings io_types; do
  curl -fsS -X POST "$url/v2/repository/models/$model/load"
done
python3 tests/ascend/verify_io.py --url "$url"
python3 tests/ascend/verify_external_data.py --url "$url"
```

可再发送一次单样本请求，预期 `sum` 为 `[4,6]`，`delta` 为 `[-2,-2]`。

```bash
curl -fsS "$url/v2/models/io_batch/infer" -H 'Content-Type: application/json' \
  -d '{"inputs":[{"name":"x","shape":[1,2],"datatype":"FP32","data":[1,2]},{"name":"y","shape":[1,2],"datatype":"FP32","data":[3,4]}]}'
```

**登临**用例自行加载模型，覆盖隐式、显式和固定批次，以及超限请求和非法模型。

```bash
python3 tests/denglin/verify_batch.py --url "$url"
```

### HTTP、gRPC 和 Ensemble

缺少外部权重的 `external_weights_missing` 和批维非法的 `wrong` 是有意构造的反例。它们加载失败后，严格就绪检查可能使 `/v2/health/ready` 返回 400。可查 `/v2/models/<模型名>/ready` 确认目标模型状态。测试结束后销毁测试容器，勿将反例部署到生产仓库。

先完成对应厂商的回归。测试通过 gRPC 加载 Ensemble，使用相同的两个 FP32 张量分别发出 HTTP、gRPC 单次和 gRPC 流式推理，检查输出等于两者之和，最后卸载 Ensemble。预期打印 `HTTP, gRPC and streaming OK`。客户端只做推理时可直接使用 tritonclient。若要读取自定义实例组字段，按下文生成与仓库协议匹配的客户端。

```bash
python3 -m pip install 'tritonclient[http,grpc]==2.75.0'
python3 tests/verify_protocols.py "$TARGET" --http "127.0.0.1:$HTTP_PORT" --grpc "127.0.0.1:$GRPC_PORT"
```

### 系统共享内存

仅在需要时对可信测试服务启用 `--allow-client-shm=true`。测试使用 Python 3.8 以上的 `multiprocessing.shared_memory`，需与服务共享 IPC 命名空间并有读写权限。此机制与登临内部的设备 IPC 不同。容器示例在同一容器执行，按厂商选择模型名。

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

原生服务可直接执行 `python3 tests/verify_system_shm.py --url "$url" io_batch`。测试完成后按[停止步骤](containers.md)清理测试容器或用 Ctrl+C 退出原生服务。

## 寒武纪目标机验证

以下步骤需要 x86_64 Neuware 及 MLU 运行环境。先用[运行指南](serve.md)启动 Sigmoid。客户端用例需要 NumPy 和带 HTTP/gRPC 的 tritonclient。读取自定义设备枚举和卡号还需要生成项目的模型配置描述符。

```bash
python3 -m pip install 'tritonclient[http,grpc]==2.75.0' grpcio-tools==1.81.2 protobuf==6.33.6
./scripts/build-grpc-client.sh
export PYTHONPATH="$PWD/build/client${PYTHONPATH:+:$PYTHONPATH}"
python3 examples/sigmoid/smoke.py --http 127.0.0.1:8000 --grpc 127.0.0.1:8001
```

预期两个端点均打印 `sigmoid batch 2 OK`。生成脚本优先用当前解释器中的 `grpc_tools.protoc`，没有时使用系统 `protoc`。系统 3.12 生成的 Python 描述符与新版 Python Protobuf 不兼容。重新生成前请从 `PYTHONPATH` 移除生成目录。

### 双卡就绪和 BYTES 回归

先停止占用测试端口的 Sigmoid 示例，或使用独立的容器网络。此用例模拟卡 0 的队列同步失败，检查卡 1 是否仍可用、HTTP/gRPC 就绪状态能否恢复，并验证 JSON 和二进制字符串、非法长度及合批。只给本次独立测试进程设置 `LD_PRELOAD`。以下命令需要已安装的服务、Neuware 开发环境、上面生成的客户端和 onnx。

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

### 多模型集成

两组测试都会启动临时服务，使用本机独立端口。沿用构建时的 `CAMBRICON_DEPS`、`TRITON_INSTALL_PREFIX` 和运行库路径。将独立 EP 项目的完整源码路径设为 `CAMBRICON_EP_ROOT`，保留 `scripts/` 中符号链接指向的模块。Python 侧需安装 onnxruntime，作为 CPU 对照。目标机参考环境为 Python 3.11.14、onnxruntime 1.24.4、onnx 1.20.1、NumPy 2.2.6、tritonclient 2.69.0 和 Python Protobuf 6.33.6，描述符用 protoc 3.21.12 生成。

- 双卡用例读取 `$CAMBRICON_DEPS/models/` 下的 `yolov8n.onnx`、`yolo11n.onnx`、`yolo26n.onnx` 和 `bus.jpg`。还需 `$CAMBRICON_DEPS/upstream/backend/examples/model_repos/bls_models/bls_fp32/config.pbtxt` 与 `$TRITON_INSTALL_PREFIX/backends/bls/libtriton_bls.so`。BLS 插件由测试环境另行提供。设置 `TRITON_TEST_RATE_LIMIT=1` 可额外测试资源限流和模型预热。
- OCR 和 RF-DETR 用例依赖 EP 的数据准备模块、OpenCV、pyclipper、PyYAML，以及带有 `export/` 和样本的模型目录。下例用卡 1，单卡改为实际卡号。

```bash
export PYTHONPATH="${CAMBRICON_EP_ROOT:?请指定 EP 源码根目录}/scripts:$PYTHONPATH"
python3 tests/cambricon/test_triton.py
python3 tests/cambricon/test_ocr_rfdetr_triton.py \
  --fixtures "$CAMBRICON_DEPS/models/ocr-rfdetr" --device 1
```

## 上游同步

组件版本见 [src/UPSTREAM](../src/UPSTREAM)。寒武纪的 [original-sources.lock.json](../backends/cambricon_onnx/original-sources.lock.json) 记录移植来源。若本地有基线分支，可用 `git diff upstream-r26.11..HEAD -- src/core src/common src/server` 查看已提交的改动。工作区改动另用 `git diff` 查看。升级时对照本地协议和兼容补丁，重新生成客户端，再按设备验证。上游 QA 包含其他框架和硬件场景，默认构建关闭 `BUILD_TESTING`。
