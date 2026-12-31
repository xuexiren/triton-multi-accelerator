# 容器部署

**简体中文** | [English](containers.en.md)

在仓库根目录执行。构建机和运行机使用相同 CPU 架构。厂商驱动安装在宿主机，容器使用与驱动兼容的用户态库。示例将服务端口限制在宿主机回环地址。请只加载可信的模型仓库，模型管理接口可改变运行状态。

## ARM64 镜像构建

选择与设备对应的一节。需要 Docker、BuildKit、Buildx、能使用本地镜像的 builder，以及访问 Ubuntu 软件源和 PyPI 的网络。参考环境为 Docker 24.0.2、Buildx 0.14.1、默认 `docker` 驱动。

[构建脚本](../packaging/build.sh)先用 [Dockerfile.core](../packaging/Dockerfile.core) 生成带工具链的构建镜像，再用对应厂商的 Dockerfile 编译和打包单个插件。默认标签为 `local/triton-multi-accelerator:<厂商>-builder` 和 `local/triton-multi-accelerator:<厂商>-dev`，可通过 `BUILDER_IMAGE`、`IMAGE` 指定不同标签。脚本更新本地标签，不推送镜像。模型只在运行时挂载。

### 登临

需要 Ubuntu 22.04 基础镜像和配套登临 SDK 镜像。将 `DL_IMAGE` 设为已导入的镜像名和标签。若厂商交付压缩包，先执行 `docker load -i "$DL_IMAGE_ARCHIVE"`，使用输出的完整镜像名。参考 SDK 为 MR 5.0.2、Kylin、aarch64。[登临 Dockerfile](../packaging/denglin/Dockerfile) 从中复制 `/denglinsdk/sdk`、`/dl/python`、Python 3.6 和编译器依赖，其他 SDK 布局需先核对 COPY 源路径。运行镜像保留 G++ 工具链供 DLNNE 在加载模型时编译。

```bash
export TARGET=denglin
export DL_IMAGE=${DL_IMAGE:?请设置登临 SDK 镜像名和标签}
./packaging/build.sh denglin
```

### 昇腾

[昇腾 Dockerfile](../packaging/ascend/Dockerfile) 使用 CANN 8.5.0、310P、Ubuntu 22.04、Python 3.11 基础镜像，可通过 `CANN_IMAGE` 覆盖[默认镜像](../packaging/build.sh)。`ASCEND_ORT_LIB_DIR` 是单独传给 BuildKit 的 ARM64 ORT 1.23.2 库目录，必须包含 [源码构建](build.md)列出的库及链接。确保其中没有无关文件。

```bash
export TARGET=ascend
export ASCEND_ORT_LIB_DIR=/path/to/cann-enabled-ort/lib
./packaging/build.sh ascend
```

## 启动 ARM64 容器

按[运行指南](serve.md)为所选 `TARGET` 准备 YOLO11m，得到 `MODEL_REPOSITORY` 和 `MODEL`。也可以直接按[开发指南](development.md)生成无需外部权重的测试模型并启动。脚本将本地模型目录只读挂载到 `/models`。默认端口只发布到宿主回环地址，HTTP 18182 对应容器 8000，gRPC 18183 对应 8001。

```bash
export CONTAINER_NAME="triton-$TARGET"
export HTTP_PORT=18182 GRPC_PORT=18183
./packaging/start.sh "$TARGET" --model-control-mode=explicit --load-model="$MODEL"
docker logs --tail 40 "$CONTAINER_NAME"
```

[启动脚本](../packaging/start.sh) 仅映射所选厂商在宿主上存在的设备。模型选卡由实例组控制。不传额外参数时镜像默认显式加载仓库中的全部模型，传参会整体替换默认参数。仓库中包含故意失败的测试模型时，启动时只传 `--model-control-mode=explicit`，再按需加载。

| 目标 | 设备和环境 |
|---|---|
| 登临 | 映射 `/dev/dlgpu数字`、`dlgpu-{ctrl,uvm,shm,dmabuf}`、`dl-shmem` 和匹配的 `dlgpu-caps` 节点。[入口](../packaging/denglin/serve.sh) 加载 DLNNE 运行库，模型加载时调用 SDK 编译器 |
| 昇腾 | 映射 `/dev/davinci数字`、`davinci_manager`、`devmm_svm`、`hisi_hdc`，只读挂载宿主 `/usr/local/Ascend/driver` 和 `/etc/ascend_install.info`（若存在）。[入口](../packaging/ascend/serve.sh) 加载 CANN 环境，在可写的 `/tmp` 中建立缓存 |

待日志出现 `Started GRPCInferenceService` 和 `Started HTTPService` 后执行。客户端需 NumPy 和 Pillow。预期示例照片检出 person，黑图无检测框。gRPC 推理和流式请求见[协议测试](development.md)。

```bash
url="http://127.0.0.1:$HTTP_PORT"
curl -fsS "$url/v2/health/ready"
curl -fsS "$url/v2/models/$MODEL/ready"
python3 examples/yolo11m/verify.py --url "$url" --model "$MODEL"
```

## x86_64 寒武纪

先按[源码构建](build.md)生成安装前缀，沿用其中的环境变量。双卡 MLU370-S4 已用下方基础镜像验证 HTTP 和 gRPC。该镜像需另行获取，也可设置 `RUNTIME_BASE` 指向提供兼容 Neuware、CNRT、CNNL、MLU-OPS 和系统库的镜像。收集脚本在构建机上运行 `ldd`，复制工具链的部分动态库和许可证，SDK 库由基础镜像提供。每次使用新目录，以免混入上次的库。

```bash
mkdir -p build
ctx=$(mktemp -d "$PWD/build/mlu-runtime.XXXXXXXX")
export RUNTIME_BASE=${RUNTIME_BASE:-cambricon-base/pytorch:v25.01-torch2.5.0-torchmlu1.24.1-ubuntu22.04-py310}
python3 packaging/cambricon/stage_runtime.py "$TRITON_INSTALL_PREFIX" "$ctx/tritonserver"
docker build -f packaging/cambricon/Dockerfile.runtime \
  --build-arg "RUNTIME_BASE=$RUNTIME_BASE" \
  -t local/triton-multi-accelerator:mlu "$ctx"
```

Sigmoid 示例使用逻辑卡 0。按驱动实际节点调整映射。镜像默认启动参数指定 `/models` 和插件目录。如需覆盖参数，请同时传入这两个路径。

```bash
export CONTAINER_NAME=triton-mlu
docker run -d --name "$CONTAINER_NAME" \
  --device /dev/cambricon_ctl --device /dev/cambricon_dev0 \
  --device /dev/cambricon_ipcm0 \
  -v "$PWD/examples/sigmoid/model_repository:/models:ro" \
  -p 127.0.0.1:8000:8000 -p 127.0.0.1:8001:8001 local/triton-multi-accelerator:mlu
docker logs --tail 40 "$CONTAINER_NAME"
```

日志中应出现逻辑卡 0 的实例初始化记录，以及 `Started GRPCInferenceService` 和 `Started HTTPService`。按[运行指南](serve.md)发送 Sigmoid 请求，或按[客户端准备步骤](development.md)安装依赖后检查双协议。

```bash
curl -fsS http://127.0.0.1:8000/v2/models/sigmoid/ready
python3 examples/sigmoid/smoke.py --http 127.0.0.1:8000 --grpc 127.0.0.1:8001
```

## 停止与重新部署

确认 `CONTAINER_NAME` 指向本次启动的容器。仅停止时执行第一行。更换镜像、设备或挂载路径时，在停止后移除该容器并重新执行启动命令。容器可写层中的缓存也会随之移除。

```bash
docker stop -t 45 "$CONTAINER_NAME"
docker rm "$CONTAINER_NAME"
```
