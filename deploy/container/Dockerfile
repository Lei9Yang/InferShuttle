# syntax=docker/dockerfile:1
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
FROM ${PYTHON_IMAGE} AS dependencies
COPY requirements/platform.txt requirements/platform.lock /build/
RUN python -m pip install --disable-pip-version-check --no-cache-dir --no-compile \
    --only-binary=:all: --prefix=/install -r /build/platform.txt -c /build/platform.lock

FROM ${PYTHON_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /etc/infershuttle
WORKDIR /srv/infershuttle
COPY --from=dependencies /install/ /usr/local/
COPY di ./di
RUN chmod 0555 ./di && python -m pip check
COPY LICENSE ./
COPY configs/lab.toml ./configs/
COPY infer/ ./infer/
COPY deploy/container/lifecycle.py ./lifecycle.py
USER 10001:10001
EXPOSE 14000
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=20s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "lifecycle.py", "live"]
ENTRYPOINT ["./di", "serve"]
CMD ["--config", "/etc/infershuttle/serve.toml"]
