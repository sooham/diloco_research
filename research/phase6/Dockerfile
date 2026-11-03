FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_DRIVER_CAPABILITIES=compute,utility PYTHONUNBUFFERED=1
WORKDIR /workspace
COPY requirements.cuda.lock /tmp/requirements.cuda.lock
RUN python -m pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.cuda.lock
CMD ["bash"]
