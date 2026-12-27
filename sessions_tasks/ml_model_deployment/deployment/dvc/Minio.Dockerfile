# Собираем сервер из исходного кода для arm64 и amd64
FROM golang:1.25-bookworm AS build
WORKDIR /src
RUN git clone --depth 1 --branch RELEASE.2025-10-15T17-29-55Z https://github.com/minio/minio.git .
RUN --mount=type=cache,target=/go/pkg/mod --mount=type=cache,target=/root/.cache/go-build \
    CGO_ENABLED=0 go build -p 2 -trimpath -o /bin/minio .

FROM busybox:1.37
COPY --from=build /bin/minio /usr/local/bin/minio
RUN mkdir /data && chown 10001:10001 /data
ENV HOME=/tmp
USER 10001:10001
ENTRYPOINT ["minio", "server", "/data", "--console-address", ":9001"]
