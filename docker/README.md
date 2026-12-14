# BurstKin analysis runtime

Reproducible Docker environment for the analyses in this repository.  It
contains R 4.2.3, Python 3.11, CUDA PyTorch and the `burstkin` package at a
pinned commit.  Raw data and large result objects are **not** baked into the
image; the repository is bind-mounted at run time.

```
R 4.2.3          rocker/r-ver:4.2.3 (Ubuntu 22.04), pinned by digest
Python 3.11.11   installed by uv 0.13.6 into /opt/venv
PyTorch          2.13.0+cu130 (CUDA 13.0 wheels)
pandoc           2.9.x (Ubuntu 22.04 package, optional PDF builds)
burstkin         github.com/liqg/burstkin @ 37692a1
```

## Build

```bash
docker/build.sh
```

Equivalent manual command (from the repository root):

```bash
docker buildx build --load \
  --build-arg BURSTKIN_COMMIT=37692a10e3b817ae154a6ad8b19fb326e58d2c4a \
  -t burstkin-paper:4.2.3 -f Dockerfile .
```

`burstkin` is cloned over HTTPS.  Set `BURSTKIN_REPO` to use a different
remote or a fork.

The Dockerfile defaults to the public digests:

- `rocker/r-ver:4.2.3@sha256:6dff804f...`
- `uv` 0.13.6 wheel, verified by SHA-256
- CPython 3.11.11 from python-build-standalone (downloaded by uv)
- `torch==2.13.0+cu130` from `https://download.pytorch.org/whl/cu130`

### Proxy / restricted networks

If outbound HTTPS needs a proxy, export `HTTPS_PROXY`, `HTTP_PROXY` and
`NO_PROXY` before building.  `docker/build.sh` passes both upper- and
lower-case forms to BuildKit explicitly, because R's libcurl, git and uv do
not all honour the same spelling.  On a host where the Docker daemon's
bridge/slirp network is slow for large downloads, use
`BUILD_NETWORK=host docker/build.sh`.

## Run

```bash
docker/run.sh                       # interactive bash
docker/run.sh python analysis/fig1/scripts/01_build_cluster8.py
docker/run.sh Rscript analysis/fig1/scripts/06_fig1_plot.R
docker/run.sh docker/smoke-test.sh
```

`docker/run.sh` performs:

```bash
docker run --gpus all -it --rm \
  -v "$PWD:/workspace/burstkin_paper" \
  -w /workspace/burstkin_paper \
  -p 49088:49088 \
  burstkin-paper:4.2.3
```

Input data are resolved relative to the repository root; see
`REPRODUCE.md` for the expected layout.

## Smoke test

`docker/smoke-test.sh` checks R 4.2.3, the direct R packages, Python 3.11,
torch/CUDA, `burstkin`, the IR kernel and pandoc.

## Dependency inventory

### Python (direct)

| Package | Reason |
| --- | --- |
| numpy, pandas, scipy | numerical core, table I/O |
| anndata, scanpy | `.h5ad` input, AnnData objects |
| scvelo | velocity benchmarks |
| torch | NB2D model and training, DCA implementation |
| numba | burstkin feature extraction |
| h5py | HDF5/h5ad support |
| scikit-learn | ML baselines and metrics |
| matplotlib | all Python figures |
| joblib | burstkin parallel prediction |
| pillow | multi-panel figure assembly |
| pyyaml | reference registry |
| magic-impute | MAGIC external denoiser |
| libpysal, esda | burstkin spatial statistics (Moran's I) |
| nbconvert | executing notebooks headlessly |

`docker/requirements.txt` is a fully resolved lock: 121 pinned distributions,
including unavoidable transitive dependencies.  It deliberately omits
torchvision, JupyterLab, pytest/dev extras and the `tensorflow` extra of
`magic-impute`.

### R (direct)

| Package | Reason |
| --- | --- |
| data.table | R scripts |
| Seurat, Matrix, reticulate | AnnData -> Seurat conversion |
| ggplot2, cowplot, patchwork, ggpubr, scales, viridis, ragg | figures |
| readxl | FISH / NASC tables |
| stringr, magrittr | string and pipe helpers |
| matrixStats | notebook summaries |
| png | panel image composition |
| akima | interpolation in Fig. 1 plotting |
| MASS, cluster | base/recommended packages shipped with R 4.2.3 |
| IRkernel | `ir` kernel for R notebooks |
| ALRA, SAVER | external denoisers |

`docker/R-packages.txt` is the equivalent of a lockfile: it lists the full
transitive closure (190 packages, 188 CRAN + 2 GitHub) with exact versions,
source URLs and a topological `InstallOrder`.  `docker/install-R-packages.R`
installs that table in order.

Only direct packages plus unavoidable `Depends`/`Imports`/`LinkingTo` are
installed (no `Suggests`, no tests, no dev packages).  Matrix is pinned to
1.6-5 because R 4.2.3 ships 1.5-x and current CRAN Matrix requires R >= 4.4.

## Image size

Measured on the validated environment (uncompressed, `docker images`):

| Layer | Size |
| --- | --- |
| R 4.2.3 base (Ubuntu 22.04) | 0.83 GB |
| build tools, dev libraries, pandoc + 190 R packages | ~1.3 GB |
| CPython 3.11.11 + `/opt/venv` (torch + CUDA 13 + scientific stack) | ~6.0 GB |
| **Total** | **8.13 GB** |

The CUDA wheels dominate.  Build-cache mounts for `/opt/uv-cache` and
`/var/cache/R-packages` are not part of the image.

## Caveats

- **Public base.** The image starts from `rocker/r-ver:4.2.3` (Ubuntu 22.04),
  pinned by digest.  If the digest cannot be pulled (some registry mirrors
  stall on large layers), build from a locally available tag with
  `R_IMAGE=rocker/r-ver:4.2.3 docker/build.sh`; the R version is the same.
- **R 4.2.3 / CRAN binaries.** R 4.2 is outside Posit Package Manager's binary
  support window, so the R closure compiles from source.  Expect a 60-90 minute
  build.  `MAKEFLAGS=-j4` keeps memory use bounded.  `libnlopt-dev` and
  `cmake` are required by `nloptr` 2.2.1 (a dependency of `lme4`/`car`).
- **ALRA / SAVER.** These are not in Bioconductor 3.16 (ALRA is not on CRAN;
  SAVER's Bioc package was removed from the release repo).  They are installed
  from pinned public GitHub commits (`KlugerLab/ALRA@f34d465`,
  `mohuangx/SAVER@f28d719`).
- **CUDA driver.** `torch 2.13.0+cu130` requires a driver new enough for CUDA
  13.0.  Run with `--gpus all`; the CPU path still works without a GPU.
- **No JupyterLab.** Only `nbconvert` and the `ir` kernel are installed.  Port
  49088 is exposed but nothing listens on it by default.
- **Pandoc** is the Ubuntu 22.04 package (2.9.x) and is only needed for the
  optional PDF build.

## Rebuild checklist

1. Update `BURSTKIN_COMMIT` when the core package changes.
2. Re-run `uv pip compile` (command at the top of `requirements.txt`) after
   changing Python inputs.
3. Regenerate `R-packages.txt` if the R closure changes; keep `InstallOrder`
   topological.
4. Run `docker/smoke-test.sh` and at least one figure script before release.
