ARG VICTORIALOGS_VERSION=v1.54.0
# Образ VictoriaLogs собран FROM scratch, без shell и wget healthcheck не написать
FROM busybox:1.38.0-musl AS busybox
FROM victoriametrics/victoria-logs:${VICTORIALOGS_VERSION}
COPY --from=busybox /bin/busybox /bin/wget
