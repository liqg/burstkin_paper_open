#!/usr/bin/env bash
# Build the BurstKin analysis runtime image.
#
# Proxy users: export HTTPS_PROXY/HTTP_PROXY/NO_PROXY before running.  The
# script passes both upper- and lower-case forms to BuildKit explicitly,
# because the build steps (R libcurl, git, uv) differ in which they honour.
#
# Set BUILD_NETWORK=host when the Docker daemon's default bridge/slirp network
# is slow for large downloads.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
cd "${ROOT}"

IMAGE="${IMAGE:-burstkin-paper:4.2.3}"
BURSTKIN_REPO="${BURSTKIN_REPO:-https://github.com/liqg/burstkin.git}"
BURSTKIN_COMMIT="${BURSTKIN_COMMIT:-37692a10e3b817ae154a6ad8b19fb326e58d2c4a}"

if ! docker buildx inspect default >/dev/null 2>&1; then
  docker buildx create --use --name burstkin-builder >/dev/null
fi

EXTRA_ARGS=()
if [[ -n "${R_IMAGE:-}" ]]; then
  EXTRA_ARGS+=(--build-arg "R_IMAGE=${R_IMAGE}")
fi
if [[ -n "${BUILD_NETWORK:-}" ]]; then
  EXTRA_ARGS+=(--network="${BUILD_NETWORK}")
fi
if [[ -n "${HTTPS_PROXY:-}" ]]; then
  EXTRA_ARGS+=(--build-arg "HTTPS_PROXY=${HTTPS_PROXY}"
              --build-arg "https_proxy=${HTTPS_PROXY}")
fi
if [[ -n "${HTTP_PROXY:-}" ]]; then
  EXTRA_ARGS+=(--build-arg "HTTP_PROXY=${HTTP_PROXY}"
              --build-arg "http_proxy=${HTTP_PROXY}")
fi
if [[ -n "${NO_PROXY:-}" ]]; then
  EXTRA_ARGS+=(--build-arg "NO_PROXY=${NO_PROXY}"
              --build-arg "no_proxy=${NO_PROXY}")
fi

docker buildx build \
  --platform linux/amd64 \
  "${EXTRA_ARGS[@]}" \
  --build-arg BURSTKIN_REPO="${BURSTKIN_REPO}" \
  --build-arg BURSTKIN_COMMIT="${BURSTKIN_COMMIT}" \
  --progress=plain \
  --load \
  -t "${IMAGE}" \
  -f Dockerfile \
  .
