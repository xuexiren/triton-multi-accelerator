ARG BUILDER_IMAGE
ARG CANN_IMAGE
FROM ${BUILDER_IMAGE} AS build
COPY third_party/picojson third_party/picojson
COPY third_party/onnx third_party/onnx
COPY backends/ascend_onnx backends/ascend_onnx
COPY scripts/build-ascend.sh scripts/
COPY --from=ascend_ort / /ort-lib/
RUN TRITON_INSTALL_PREFIX=/out CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest \
    ASCEND_ORT_LIB_DIR=/ort-lib scripts/build-ascend.sh

FROM ${CANN_IMAGE}
RUN python3 -m pip install --no-cache-dir --disable-pip-version-check --index-url https://pypi.org/simple \
    numpy==2.4.6 scipy==1.17.1 sympy==1.14.0 decorator==5.3.2 attrs==26.1.0 \
    psutil==7.2.2 packaging==26.4 protobuf==3.20.3 cloudpickle==3.1.3 absl-py==2.5.1 \
    pyyaml==6.0.4 ml-dtypes==0.7.0 tornado==6.6.2 jinja2==3.1.6
COPY --from=build /out/ /opt/tritonserver/
COPY packaging/ascend/serve.sh /opt/tritonserver/bin/
EXPOSE 8000 8001
ENTRYPOINT ["/opt/tritonserver/bin/serve.sh"]
CMD ["--model-control-mode=explicit", "--load-model=*"]
