# Container deployment

[简体中文](containers.md) | **English**

Run the commands from the repository root. Use the same CPU architecture on the build and deployment hosts. Install vendor drivers on the host and compatible user-space libraries in the container. The examples bind service ports to the host's loopback address. Load only trusted model repositories. Model management calls can change the state of the running server.

## Build ARM64 images

Follow the section for your device. You need Docker, BuildKit, Buildx, a builder that can use local images, and network access to the Ubuntu package repositories and PyPI. The reference environment uses Docker 24.0.2 and Buildx 0.14.1 with the default `docker` driver.

The [build script](../packaging/build.sh) first builds a toolchain image from [Dockerfile.core](../packaging/Dockerfile.core). It then uses the vendor's Dockerfile to compile and package one plugin. The default tags are `local/triton-multi-accelerator:<vendor>-builder` and `local/triton-multi-accelerator:<vendor>-dev`. Override them with `BUILDER_IMAGE` and `IMAGE`, respectively. The script updates local tags without pushing images. Mount the models at runtime.

### Denglin

You need the Ubuntu 22.04 base image and a compatible Denglin SDK image. Set `DL_IMAGE` to the imported image name and tag. If the vendor supplies an archive, run `docker load -i "$DL_IMAGE_ARCHIVE"` first and use the full image name it prints. The reference SDK is MR 5.0.2 for Kylin on aarch64. The [Denglin Dockerfile](../packaging/denglin/Dockerfile) copies `/denglinsdk/sdk`, `/dl/python`, Python 3.6, and compiler dependencies from that image. Check the `COPY` source paths if the SDK layout differs. The runtime image keeps the G++ toolchain because DLNNE compiles models at load time.

```bash
export TARGET=denglin
export DL_IMAGE=${DL_IMAGE:?Set DL_IMAGE to the Denglin SDK image name and tag}
./packaging/build.sh denglin
```

### Ascend

The [Ascend Dockerfile](../packaging/ascend/Dockerfile) uses a base image with CANN 8.5.0 for the 310P, Ubuntu 22.04, and Python 3.11. Set `CANN_IMAGE` to override the [default image](../packaging/build.sh). BuildKit receives `ASCEND_ORT_LIB_DIR` as a separate directory of ARM64 ORT 1.23.2 libraries. Include all libraries and symlinks listed in [Building from source](build.en.md) and remove unrelated files from the build context.

```bash
export TARGET=ascend
export ASCEND_ORT_LIB_DIR=/path/to/cann-enabled-ort/lib
./packaging/build.sh ascend
```

## Start an ARM64 container

Follow [Serving models](serve.en.md) to prepare YOLO11m for your `TARGET` and set `MODEL_REPOSITORY` and `MODEL`. Alternatively, follow [Development and testing](development.en.md) to generate and serve test models without external weights. The script mounts the local model directory read-only at `/models`. By default, it publishes ports only on the host's loopback address. Host HTTP port 18182 maps to container port 8000, and host gRPC port 18183 maps to container port 8001.

```bash
export CONTAINER_NAME="triton-$TARGET"
export HTTP_PORT=18182 GRPC_PORT=18183
./packaging/start.sh "$TARGET" --model-control-mode=explicit --load-model="$MODEL"
docker logs --tail 40 "$CONTAINER_NAME"
```

The [startup script](../packaging/start.sh) maps only devices present on the host for the selected vendor. Instance groups determine which devices each model uses. With no extra arguments, the image explicitly loads all models in the repository. Any arguments you supply replace the entire default argument list. If the repository contains test models designed to fail, pass only `--model-control-mode=explicit` at startup and load models individually.

| Target | Devices and environment |
|---|---|
| Denglin | Maps `/dev/dlgpu<number>`, `dlgpu-{ctrl,uvm,shm,dmabuf}`, `dl-shmem`, and the corresponding `dlgpu-caps` nodes. The [entrypoint](../packaging/denglin/serve.sh) loads the DLNNE runtime. The SDK compiler runs when a model loads. |
| Ascend | Maps `/dev/davinci<number>`, `davinci_manager`, `devmm_svm`, and `hisi_hdc`. Mounts the host's `/usr/local/Ascend/driver` and `/etc/ascend_install.info` read-only when available. The [entrypoint](../packaging/ascend/serve.sh) initializes the CANN environment and creates a cache under a writable `/tmp`. |

Wait for `Started GRPCInferenceService` and `Started HTTPService` in the logs. The client requires NumPy and Pillow. Expect a `person` detection in the sample photo and no bounding boxes in the black image. See [Protocol tests](development.en.md) for gRPC inference and streaming requests.

```bash
url="http://127.0.0.1:$HTTP_PORT"
curl -fsS "$url/v2/health/ready"
curl -fsS "$url/v2/models/$MODEL/ready"
python3 examples/yolo11m/verify.py --url "$url" --model "$MODEL"
```

## Cambricon on x86_64

First follow [Building from source](build.en.md) to create the installation prefix. Keep the environment variables from that guide. HTTP and gRPC were tested on two MLU370-S4 cards using the base image below. Obtain it separately or set `RUNTIME_BASE` to an image with compatible Neuware, CNRT, CNNL, MLU-OPS, and system libraries. The collection script runs `ldd` on the build host and copies selected toolchain shared libraries and licenses. The base image supplies the SDK libraries. Use a fresh directory for each build to avoid including stale libraries.

```bash
mkdir -p build
ctx=$(mktemp -d "$PWD/build/mlu-runtime.XXXXXXXX")
export RUNTIME_BASE=${RUNTIME_BASE:-cambricon-base/pytorch:v25.01-torch2.5.0-torchmlu1.24.1-ubuntu22.04-py310}
python3 packaging/cambricon/stage_runtime.py "$TRITON_INSTALL_PREFIX" "$ctx/tritonserver"
docker build -f packaging/cambricon/Dockerfile.runtime \
  --build-arg "RUNTIME_BASE=$RUNTIME_BASE" \
  -t local/triton-multi-accelerator:mlu "$ctx"
```

The Sigmoid example uses logical device 0. Adjust the mappings to match the device nodes exposed by the driver. The default image arguments specify `/models` and the plugin directory. If you override the arguments, supply both paths.

```bash
export CONTAINER_NAME=triton-mlu
docker run -d --name "$CONTAINER_NAME" \
  --device /dev/cambricon_ctl --device /dev/cambricon_dev0 \
  --device /dev/cambricon_ipcm0 \
  -v "$PWD/examples/sigmoid/model_repository:/models:ro" \
  -p 127.0.0.1:8000:8000 -p 127.0.0.1:8001:8001 local/triton-multi-accelerator:mlu
docker logs --tail 40 "$CONTAINER_NAME"
```

Look for an instance initialization message for logical device 0, followed by `Started GRPCInferenceService` and `Started HTTPService`. Send a Sigmoid request as described in [Serving models](serve.en.md), or install the [client dependencies](development.en.md) and check both protocols.

```bash
curl -fsS http://127.0.0.1:8000/v2/models/sigmoid/ready
python3 examples/sigmoid/smoke.py --http 127.0.0.1:8000 --grpc 127.0.0.1:8001
```

## Stop and redeploy

Verify that `CONTAINER_NAME` identifies the container you started. To stop it, run only the first command. To change the image, devices, or mount paths, stop and remove the container, then repeat the startup steps. Removing the container also discards caches in its writable layer.

```bash
docker stop -t 45 "$CONTAINER_NAME"
docker rm "$CONTAINER_NAME"
```
