#!/usr/bin/env bash
# Verify that the image exposes the versions and imports used by the
# manuscript analysis.  Run inside the container:
#   docker/run.sh docker/smoke-test.sh
set -euo pipefail

echo "== R =="
R --version | head -n 1
Rscript -e '
stopifnot(getRversion() == numeric_version("4.2.3"))
pkgs <- c("data.table", "Seurat", "Matrix", "reticulate", "MASS", "cluster",
          "akima", "readxl", "stringr", "magrittr", "ggplot2", "cowplot",
          "patchwork", "viridis", "scales", "ragg", "ggpubr", "matrixStats",
          "png", "IRkernel", "ALRA", "SAVER")
bad <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(bad)) stop("missing R packages: ", paste(bad, collapse = ", "))
cat("R packages OK:", length(pkgs), "\n")
cat("Seurat", as.character(packageVersion("Seurat")), "\n")
'

echo "== Python =="
python - <<'PY'
import sys
import torch
import anndata, scanpy, scvelo, numba, h5py
import burstkin
from magic import MAGIC  # noqa: F401
print("Python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "devices", torch.cuda.device_count())
print("anndata", anndata.__version__, "scanpy", scanpy.__version__,
      "scvelo", scvelo.__version__, "numba", numba.__version__,
      "h5py", h5py.__version__)
print("burstkin", getattr(burstkin, "__version__", "unknown"))
PY

echo "== burstkin commit =="
cat /opt/burstkin-commit

echo "== IR kernel =="
jupyter kernelspec list | grep -w ir

echo "== pandoc =="
pandoc --version | head -n 1

echo "smoke test passed"
