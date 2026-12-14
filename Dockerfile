# syntax=docker/dockerfile:1
#
# Reproducible runtime for the BurstKin paper analysis.
#
#   R 4.2.3          public rocker/r-ver image (Ubuntu 22.04), pinned by digest
#   Python 3.11.11   installed by a pinned uv binary into /opt/venv
#   CUDA PyTorch     torch 2.13.0+cu130 from download.pytorch.org
#   burstkin         cloned from GitHub at BURSTKIN_COMMIT
#
# The build context is the repository root.  No raw data, results/ or tmp/
# directories are copied into the image; the repository is bind-mounted at
# run time.
#
# Build:
#   docker build -t burstkin-paper:4.2.3 .
# or:
#   docker/build.sh
#
# The uv-managed CPython and the public GitHub fallbacks below are downloaded
# over HTTPS.  On networks where GitHub is reachable only through a proxy,
# export HTTPS_PROXY/HTTP_PROXY before building; docker/build.sh passes both
# upper- and lower-case forms to BuildKit explicitly.

ARG R_IMAGE=rocker/r-ver:4.2.3@sha256:6dff804fb051f7c38cf9ebcaf307b5102b46e5187ffe2ce921d760a26facd693
FROM ${R_IMAGE}

ARG BURSTKIN_REPO=https://github.com/liqg/burstkin.git
ARG BURSTKIN_COMMIT=37692a10e3b817ae154a6ad8b19fb326e58d2c4a
ARG PYTHON_VERSION=3.11.11
ARG UV_VERSION=0.13.6
ARG UV_WHEEL_URL=https://files.pythonhosted.org/packages/5c/43/0688ff5142934238f2812e348f4a24e09b57d48bfb38dd8f850325a0d9de/uv-0.13.6-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
ARG UV_WHEEL_SHA256=22759b8895e1103578de6fb4cd27e94b4399d021023378d29f01333717751fba

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=Etc/UTC \
    PYTHONNOUSERSITE=1 \
    RETICULATE_PYTHON=/opt/venv/bin/python \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_CACHE_DIR=/opt/uv-cache \
    PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin

# System libraries needed to compile/run the pinned R closure:
#   curl/openssl        -> libcurl, libssl
#   ragg/systemfonts    -> libpng, libjpeg, libtiff, libwebp, freetype,
#                          fontconfig, harfbuzz, fribidi
#   stringi             -> libicu
#   pbdZMQ (IRkernel)   -> libzmq
#   httpuv (shiny)      -> libuv, zlib
#   nloptr (lme4/car)   -> libnlopt-dev, cmake
#   glmnet/akima        -> gfortran
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates curl unzip git openssh-client \
      build-essential gfortran pkg-config cmake libnlopt-dev \
      libcurl4-openssl-dev libssl-dev libxml2-dev \
      libpng-dev libjpeg-dev libtiff-dev libwebp-dev zlib1g-dev \
      libbz2-dev liblzma-dev libreadline-dev \
      libfreetype6-dev libfontconfig1-dev libharfbuzz-dev libfribidi-dev \
      libicu-dev libzmq3-dev libuv1-dev \
      pandoc && \
    rm -rf /var/lib/apt/lists/*

# The pinned R closure (direct imports + unavoidable transitive packages).
# Installed before Python so this expensive layer is independent of the
# Python/CUDA layers and can be reused when only Python inputs change.
COPY docker/R-packages.txt docker/install-R-packages.R /tmp/
RUN --mount=type=cache,target=/var/cache/R-packages \
    Rscript /tmp/install-R-packages.R /tmp/R-packages.txt

# Drop the installer inputs; kept as a separate layer so the expensive R
# install layer above stays cacheable across Dockerfile edits.
RUN rm -f /tmp/R-packages.txt /tmp/install-R-packages.R

# Pinned uv binary, extracted from the official PyPI wheel.  No system Python
# is installed; uv downloads the standalone CPython build.
RUN curl -4 -fsSL -o /tmp/uv.whl "${UV_WHEEL_URL}" && \
    echo "${UV_WHEEL_SHA256}  /tmp/uv.whl" | sha256sum -c - && \
    unzip -p /tmp/uv.whl "uv-${UV_VERSION}.data/scripts/uv" > /usr/local/bin/uv && \
    chmod 0755 /usr/local/bin/uv && \
    rm -f /tmp/uv.whl && \
    uv --version

COPY docker/requirements.txt /tmp/requirements.txt

# PyPI is the primary index.  torch and its CUDA-13 runtime come from the
# official PyTorch wheel index.  unsafe-best-match is required because the
# PyTorch index also mirrors a few stale packages (e.g. packaging).
RUN --mount=type=cache,target=/opt/uv-cache \
    uv python install "${PYTHON_VERSION}" && \
    uv venv /opt/venv --python "${PYTHON_VERSION}" && \
    uv pip install --python /opt/venv/bin/python \
      --index-strategy unsafe-best-match \
      --index-url https://pypi.org/simple \
      --extra-index-url https://download.pytorch.org/whl/cu130 \
      -r /tmp/requirements.txt && \
    rm -f /tmp/requirements.txt && \
    /opt/venv/bin/python -c "import sys; print('Python', sys.version.split()[0])"

# Register the IR kernel used by the R plotting notebooks.
RUN Rscript -e 'IRkernel::installspec(name = "ir", displayname = "R", user = FALSE)'

# burstkin core package: fetched from GitHub at a pinned commit.
RUN mkdir -p /opt/src && \
    git clone --quiet "${BURSTKIN_REPO}" /opt/src/burstkin && \
    cd /opt/src/burstkin && \
    git checkout --quiet "${BURSTKIN_COMMIT}" && \
    test "$(git rev-parse HEAD)" = "$(git rev-parse "${BURSTKIN_COMMIT}")" && \
    uv pip install --python /opt/venv/bin/python --no-cache \
      --no-deps --no-build-isolation /opt/src/burstkin && \
    git rev-parse HEAD > /opt/burstkin-commit && \
    cd / && rm -rf /opt/src

# Runtime mount point: the repository is mounted at /workspace/burstkin_paper.
RUN mkdir -p /workspace/burstkin_paper
WORKDIR /workspace/burstkin_paper

EXPOSE 49088
CMD ["bash"]
