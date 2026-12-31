ARG BUILDER_IMAGE
ARG DL_IMAGE
FROM ${DL_IMAGE} AS denglin-source
FROM scratch AS denglin-sdk
COPY --from=denglin-source /denglinsdk/sdk /denglinsdk/sdk
COPY --from=denglin-source /dl/python /dl/python
COPY --from=denglin-source /usr/local/bin/python3.6 /usr/local/bin/python3.6
COPY --from=denglin-source /usr/local/lib/libpython3.6m.so.1.0 /usr/local/lib/libpython3.6m.so.1.0
COPY --from=denglin-source /usr/local/lib/python3.6 /usr/local/lib/python3.6
COPY --from=denglin-source /usr/local/bin/dl-modprobe /usr/local/bin/dl-modprobe
COPY --from=denglin-source /usr/lib64/libprotobuf.so.20.0.0 /opt/dl-compiler/lib/libprotobuf.so.20
COPY --from=denglin-source /usr/lib64/libssl.so.1.1.1f /opt/dl-compiler/lib/libssl.so.1.1
COPY --from=denglin-source /usr/lib64/libcrypto.so.1.1.1f /opt/dl-compiler/lib/libcrypto.so.1.1

FROM ${BUILDER_IMAGE} AS build
COPY --from=denglin-sdk /denglinsdk/sdk /denglinsdk/sdk
COPY third_party/picojson third_party/picojson
COPY backends/dlnne_onnx backends/dlnne_onnx
COPY scripts/build-denglin.sh scripts/
RUN TRITON_INSTALL_PREFIX=/out DENGLIN_SDK_ROOT=/denglinsdk/sdk scripts/build-denglin.sh

FROM ubuntu:22.04
# DLNNE invokes the host compiler and includes C++ headers during model loading.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    g++ python3 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=denglin-sdk / /
COPY --from=build /out/ /opt/tritonserver/
COPY packaging/denglin/serve.sh /opt/tritonserver/bin/
EXPOSE 8000 8001
ENTRYPOINT ["/opt/tritonserver/bin/serve.sh"]
CMD ["--model-control-mode=explicit", "--load-model=*"]
