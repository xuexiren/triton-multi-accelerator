# 启动、推理与排障

**简体中文** | [English](serve.en.md)

从仓库根目录执行。原生服务先完成[源码构建](build.md)，并保留 `TRITON_INSTALL_PREFIX`。使用容器时先准备本节的模型，按[容器部署](containers.md)启动，再回到本页发送请求。容器内的模型路径是 `/models`。

## 1. 选择模型

每个模型一个子目录，名称应与配置中的 `name` 一致。每个数字版本目录下放置完整的模型文件。配置示例见 [Sigmoid](../examples/sigmoid/model_repository/sigmoid/config.pbtxt) 和 [YOLO11m](../examples/yolo11m/model_repository)。

```text
model_repository/
└── my_model/
    ├── config.pbtxt
    └── 1/
        ├── model.onnx
        └── weights/       仅在 ONNX 引用此相对目录时需要
```

- `backend` 指向插件目录名，`default_model_filename` 指向版本内的模型文件。外部权重须保留 `external_data.location` 中的相对层级。昇腾图模式拒绝绝对路径和含 `..` 的外部权重路径。
- `instance_group` 中 `count` 表示每张卡的实例数。用后端上报的逻辑编号，不能重复。指定设备类型但留空卡号列表会选中该类型的所有可见设备。寒武纪需显式声明 `KIND_MLU`。在单卡机器上将示例卡号改为实际可见编号。
- `max_batch_size: 0` 时 `dims` 包含完整形状。启用批处理时，配置的 `dims` 不含最前面的 batch 维，客户端仍要发送它。`dynamic_batching` 允许调度器合并兼容请求。

### 寒武纪 Sigmoid

仓库含模型。默认在卡 0 建两个实例。多卡时按实际逻辑编号修改 `mlus`。

```bash
export MODEL_REPOSITORY="$PWD/examples/sigmoid/model_repository"
export MODEL=sigmoid
```

### 昇腾或登临 YOLO11m

准备 FP32 ONNX，输入 `images [1,3,640,640]`，输出 `output0 [1,84,8400]`。原示例权重 SHA-256 为 `744065d649b82a4bf9f952a633687dd84ffd0d0baf836e568d5572252bee68fb`。根据设备将 `TARGET` 设为 `ascend` 或 `denglin`，示例都使用逻辑卡 0。在新目录中只准备对应插件的模型。没有权重时可用[小模型测试](development.md)。

```bash
export TARGET=denglin  # 昇腾请改为 ascend
export YOLO11M_ONNX=/path/to/yolo11m.onnx
export MODEL="yolo11m_$TARGET"
mkdir -p build
export MODEL_REPOSITORY=$(mktemp -d "$PWD/build/yolo11m.XXXXXXXX")
install -Dm644 "examples/yolo11m/model_repository/$MODEL/config.pbtxt" "$MODEL_REPOSITORY/$MODEL/config.pbtxt"
install -Dm644 "$YOLO11M_ONNX" "$MODEL_REPOSITORY/$MODEL/1/model.onnx"
```

登临要求显式配置输入和输出。其批处理模式支持固定首维 1 的隐式批处理（参考示例 `reshape`）或动态首维、其余维度固定的显式批处理。固定首维大于 1 的模型可使用完整形状和 `max_batch_size: 0`。

## 2. 启动原生服务

使用安装时对应的 SDK 环境。下列环境变量只需设置所用的设备。昇腾按实际安装位置加载环境脚本，驱动路径与[昇腾镜像](../packaging/ascend/serve.sh)一致。登临的 `env.sh` 由编译子进程加载，`DENGLIN_PYTHON` 要指向能导入配套 onnx 的解释器。保留可写的 `/tmp`。

```bash
# 昇腾
source "${CANN_ENV_SCRIPT:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export LD_LIBRARY_PATH="$TRITON_INSTALL_PREFIX/backends/ascend_onnx:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

```bash
# 登临
export DENGLIN_PYTHON=/dl/python/bin/python3
export SDK_DIR="$DENGLIN_SDK_ROOT" DLI_V2=ON DLICC_PATH="$DENGLIN_SDK_ROOT/bin"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$DENGLIN_SDK_ROOT/lib"
```

```bash
# 寒武纪
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64:$BUILD_DEPS_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

前台启动，按 Ctrl+C 停止。需要同时加载两个模型时，重复传入 `--load-model`。三个厂商使用相同的 HTTP 和 gRPC 参数。

```bash
export LD_LIBRARY_PATH="$TRITON_INSTALL_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$TRITON_INSTALL_PREFIX/bin/tritonserver" \
  --model-repository="$MODEL_REPOSITORY" --backend-directory="$TRITON_INSTALL_PREFIX/backends" \
  --model-control-mode=explicit --load-model="$MODEL" \
  --http-address=127.0.0.1 --http-port=8000 --grpc-address=127.0.0.1 --grpc-port=8001
```

## 3. 在另一个终端发请求

```bash
url=http://127.0.0.1:8000  # 昇腾或登临容器默认用 http://127.0.0.1:18182
api="$url/v2"
curl -fsS "$api/health/live"
curl -fsS "$api/health/ready"
curl -fsS "$api"
```

健康检查成功时 HTTP 状态码为 200，响应体可以为空。另查目标模型就绪状态。Sigmoid 请求示例如下，输出 `y0` 的形状为 `[1,10]`，10 个值均为 0.5。

```bash
curl -fsS "$api/models/sigmoid/ready"
curl -fsS "$api/models/sigmoid/infer" -H 'Content-Type: application/json' \
  -d '{"inputs":[{"name":"x","datatype":"FP32","shape":[1,10],"data":[0,0,0,0,0,0,0,0,0,0]}]}'
```

YOLO 客户端依赖 NumPy、Pillow，使用 HTTP 二进制扩展请求版本 1。按实际加载的模型选择 `--model`。返回 JSON 数组，每项包含 `class_id`、`label`、`score` 和原图像素坐标 `xyxy`。

```bash
python3 examples/yolo11m/infer.py --url "$url" \
  --model "$MODEL" examples/yolo11m/samples/grace_hopper.jpg
```

## 4. 更新模型

显式控制模式下，文件变更不会自动生效。先写好版本目录、权重和配置，再发加载请求。查询服务实际采用的配置、就绪状态和执行统计。必要时卸载，卸载会中断该模型的后续服务。

```bash
model=my_model  # 换成实际目录名
curl -fsS -X POST "$api/repository/models/$model/load"
curl -fsS "$api/models/$model/config"
curl -fsS "$api/models/$model/ready"
curl -fsS "$api/models/$model/stats"
# 仅在需要下线时执行
curl -fsS -X POST "$api/repository/models/$model/unload"
```

## 5. 常见问题

| 现象 | 检查与处理 |
|---|---|
| 找不到 gRPC 或 grpc_cpp_plugin | 确认安装 libgrpc++-dev 和 protobuf-compiler-grpc，检查 `pkg-config --modversion grpc++` 和 `command -v grpc_cpp_plugin` |
| CMake 找不到 Python 或 Protobuf | 核对 `cmake --version`、`python3.11-config --embed --ldflags`、`protoc --version` 和开发库。更换工具链后换新的构建目录 |
| 找不到 `libtritonserver.so`、provider 或出现 undefined symbol | 按[构建检查](build.md)执行 `ldd`。确认整个安装目录来自同一次构建，检查 SDK 环境、ORT 版本及软链接。仅使用该厂商对应的安装前缀 |
| 连接失败、就绪检查失败 | 对照宿主端口和容器端口，查看前台日志或 `docker logs`。查询 `POST /v2/repository/index` 查看加载失败原因。首次编译可能耗时 |
| 无可见设备或卡号非法 | 核对宿主驱动、容器设备节点、卡号字段及实例组。登临使用 `gpus`，昇腾使用 `npus`，寒武纪使用 `mlus` |
| 模型已加载但推理失败 | 核对 `/config` 中的输入名、类型、维度和请求 batch。检查引擎的算子支持。昇腾默认开启 CANN 图模式并禁止 CPU 回退，寒武纪默认 `fallback=strict` |
| 登临加载时报 `gcc: not found` 或 `cmath` 缺失 | 在实际运行服务的环境检查 `gcc --version` 和 `g++ --version`，确认 C++ 标准库开发头已安装。使用容器时重新构建登临镜像 |
| 登临编译失败 | 检查 `compile-model.sh`、`compile-dlnne` 的执行权限、SDK 的 `env.sh`、配套 Python 环境、`/tmp` 可用空间及每个输入的首维 |
| 返回外部权重文件错误 | 按 ONNX 内的相对路径检查版本目录、挂载范围及读权限。确认权重也在容器可见的挂载目录中 |
| gRPC 缺少自定义字段或报描述符错误 | 按[开发指南](development.md)生成与当前 Python Protobuf 兼容的客户端 |
| 寒武纪预热时出现 `no pinned memory pool` | 日志中的 `falling back to non-pinned system memory` 表示已改用普通主机内存。检查模型就绪状态和实际推理结果。双卡预热回归中可见此警告 |
