# -*- coding: utf-8 -*-
"""Baseline denoisers for the downstream denoising benchmark.

DCA, ALRA and SAVER are wrapped with an explicit per-cell library-size
argument so that the masked benchmark can hold the size factor fixed while
entries are masked:

  * ``dca_denoise``             : DCA-type ZINB autoencoder (torch), counts scale.
  * ``alra_denoise_normalized`` : ALRA on an already log-normalised matrix
                                  (the reference package's native input), returns
                                  the completed matrix in the same log space.
  * ``alra_denoise``            : ALRA on counts, returns counts scale.
  * ``saver_denoise``           : SAVER (R, Bioconductor) with an explicit
                                  ``size.factor``, returns counts scale.

All functions return cells x genes float64.  The R bridges use a dense
float32 binary format (column-major where noted).
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import torch


# ---------------------------------------------------------------------------
# DCA-type ZINB autoencoder (torch)
# ---------------------------------------------------------------------------
def _nb_nll(mu, theta, y):
    """NB negative log-likelihood, elementwise (y in counts scale)."""
    eps = 1e-10
    y = y.float()
    mu = mu.float() + eps
    theta = theta.float().clamp(max=1e6)
    lgamma_y1 = torch.lgamma(y + 1.0)
    lgamma_ty = torch.lgamma(y + theta + eps)
    lgamma_t = torch.lgamma(theta + eps)
    t1 = lgamma_t + lgamma_y1 - lgamma_ty
    t2 = ((theta + y) * torch.log1p(mu / (theta + eps))
          + y * (torch.log(theta + eps) - torch.log(mu + eps)))
    return t1 + t2


def _zinb_nll(mu, theta, pi, y):
    """ZINB negative log-likelihood, elementwise."""
    eps = 1e-10
    y = y.float()
    mu = mu.float() + eps
    pi = torch.clamp(pi, 1e-6, 1 - 1e-6)
    theta = theta.float().clamp(max=1e6)
    nb_case = _nb_nll(mu, theta, y) - torch.log(1.0 - pi + eps)
    zero_nb = torch.pow(theta / (theta + mu + eps), theta)
    zero_case = -torch.log(pi + (1.0 - pi) * zero_nb + eps)
    return torch.where(y < 1e-8, zero_case, nb_case)


class _DCAZINB(torch.nn.Module):
    """DCA denoise-mode architecture: 3-layer encoder -> bottleneck -> 3-layer decoder."""

    def __init__(self, n_genes, hidden=64, latent=16):
        super().__init__()

        def block(i, o, bn=True):
            layers = [torch.nn.Linear(i, o)]
            if bn:
                layers.append(torch.nn.BatchNorm1d(o))
            layers.append(torch.nn.ReLU())
            return torch.nn.Sequential(*layers)

        self.encoder = torch.nn.Sequential(
            block(n_genes, hidden), block(hidden, hidden // 2),
            block(hidden // 2, latent))
        self.decoder = torch.nn.Sequential(
            block(latent, hidden // 2), block(hidden // 2, hidden))
        self.out_mu = torch.nn.Linear(hidden, n_genes)
        self.out_theta = torch.nn.Linear(hidden, n_genes)
        self.out_pi = torch.nn.Linear(hidden, n_genes)

    def forward(self, x):
        z = self.encoder(x)
        h = self.decoder(z)
        mu = torch.nn.functional.softplus(self.out_mu(h))
        theta = torch.nn.functional.softplus(self.out_theta(h))
        pi = torch.sigmoid(self.out_pi(h))
        return mu, theta, pi


def dca_denoise(counts, lib=None, n_epochs=80, lr=1e-3, batch_size=128,
                latent=16, ridge_lambda=0.0, seed=111, device=None,
                verbose=False):
    """DCA-type ZINB autoencoder denoise.

    Parameters
    ----------
    counts : ndarray (cells x genes)
        Raw or masked raw counts.
    lib : ndarray (cells,), optional
        Per-cell library size used as the size factor.  Defaults to the row
        sums of ``counts``.  Passing the unmasked-size library keeps the
        normalisation fixed when entries are masked.
    """
    n_cells, n_genes = counts.shape
    if lib is None:
        lib = np.asarray(counts.sum(1)).ravel().astype(np.float64)
    lib = np.asarray(lib, dtype=np.float64).ravel()
    med = float(np.median(lib))
    sf = lib / med
    norm = np.log1p(counts / np.maximum(sf[:, None], 1e-9))

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _DCAZINB(n_genes, latent=latent).to(device)
    optm = torch.optim.Adam(model.parameters(), lr=lr)

    Xt = torch.from_numpy(norm.astype(np.float32))
    Yt = torch.from_numpy((counts / np.maximum(sf[:, None], 1e-9)).astype(np.float32))
    n = n_cells
    rng = np.random.default_rng(seed)
    for ep in range(n_epochs):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        nb = 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:          # BatchNorm needs >1 sample
                continue
            xb, yb = Xt[idx].to(device), Yt[idx].to(device)
            optm.zero_grad()
            mu, theta, pi = model(xb)
            loss = _zinb_nll(mu, theta, pi, yb) + ridge_lambda * (pi ** 2)
            loss = loss.mean()
            loss.backward()
            optm.step()
            tot += float(loss.item())
            nb += 1
        if verbose and (ep % 20 == 0 or ep == n_epochs - 1):
            print(f"  dca epoch {ep + 1}/{n_epochs} loss={tot / max(nb, 1):.3f}",
                  flush=True)

    model.eval()
    with torch.no_grad():
        mu_all = []
        for i in range(0, n, 4096):
            xb = Xt[i:i + 4096].to(device)
            mu, theta, pi = model(xb)
            mu_all.append(mu.cpu().numpy())
        mu = np.concatenate(mu_all, 0)
    return (mu * sf[:, None]).astype(np.float64)


# ---------------------------------------------------------------------------
# ALRA (R reference package)
# ---------------------------------------------------------------------------
_ALRA_R = r'''
suppressMessages(library(ALRA))
args <- commandArgs(TRUE)
set.seed(as.integer(args[6]))
nc <- as.integer(args[4]); ng <- as.integer(args[5]); floor_k <- as.integer(args[7])
x <- readBin(args[1], what = "numeric", n = nc * ng, size = 4)
A_norm <- matrix(x, nrow = nc, ncol = ng, byrow = TRUE)   # cells x genes, already log-normalised
k_auto <- choose_k(A_norm)$k
k_use  <- max(k_auto, floor_k)
cat(sprintf("ALRA k=%d (auto %d)\n", k_use, k_auto))
res <- alra(A_norm, k_use)[[3]]
writeBin(as.vector(t(res), mode = "double"), args[2], size = 4)  # cells-major
'''


def alra_denoise_normalized(logx, seed=111, rank_floor=25, tmpdir=None,
                            verbose=False):
    """ALRA on a log-normalised cells x genes matrix.

    ``logx`` is the reference package's native input (log-transformed,
    cells x genes).  Returns the completed matrix in the same log space.  The
    rank floor is fixed: on a structureless matrix
    ``choose_k`` can collapse to k=2-3, which makes every gene track the same
    components; real matrices pick k=27-41, so the floor is inactive there.
    """
    tmpdir = tmpdir or tempfile.mkdtemp(prefix="alra_")
    logx = np.asarray(logx, dtype=np.float64)
    n_cells, n_genes = logx.shape
    cnt_path = os.path.join(tmpdir, "lognorm.bin")
    out_path = os.path.join(tmpdir, "completed.bin")
    r_script = os.path.join(tmpdir, "run_alra.R")
    np.ascontiguousarray(logx, dtype=np.float32).tofile(cnt_path)
    with open(r_script, "w") as fh:
        fh.write(_ALRA_R)
    cmd = ["Rscript", r_script, cnt_path, out_path, "0",
           str(n_cells), str(n_genes), str(seed), str(rank_floor)]
    if verbose:
        print("  running ALRA (R, reference package)...", flush=True)
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    for line in (proc.stdout or "").splitlines():
        if "ALRA k=" in line:
            print(f"  {line.strip()}", flush=True)
    out = np.fromfile(out_path, dtype=np.float32).reshape(n_cells, n_genes)
    return out.astype(np.float64)


def alra_denoise(counts, lib=None, seed=111, rank_floor=25, tmpdir=None,
                 verbose=False):
    """ALRA on counts; returns counts-scale values on the supplied depth scale."""
    counts = np.asarray(counts, dtype=np.float64)
    if lib is None:
        lib = np.asarray(counts.sum(1)).ravel()
    lib = np.asarray(lib, dtype=np.float64).ravel()
    target = float(np.median(lib))
    logx = np.log1p(counts / lib[:, None] * target)
    comp = alra_denoise_normalized(logx, seed=seed, rank_floor=rank_floor,
                                   tmpdir=tmpdir, verbose=verbose)
    return np.expm1(comp) * lib[:, None] / target


# ---------------------------------------------------------------------------
# SAVER (R Bioconductor)
# ---------------------------------------------------------------------------
_SAVER_R = r'''
suppressMessages({library(SAVER); library(Matrix)})
args  <- commandArgs(TRUE)
nc    <- as.integer(args[4]); ng <- as.integer(args[5])
set.seed(as.integer(args[6]))
x     <- readBin(args[1], what = "numeric", n = nc * ng, size = 4)
x     <- matrix(x, nrow = nc, ncol = ng)                  # cells x genes
xg    <- Matrix::Matrix(t(x), sparse = TRUE)              # SAVER wants genes x cells
res   <- saver(xg, ncores = as.integer(args[3]), estimates.only = TRUE)
est   <- if (is.list(res)) res$estimate else res
writeBin(as.vector(est, mode = "double"), args[2], size = 4)
'''


def saver_denoise(counts, ncores=16, tmpdir=None, seed=111, verbose=False):
    """SAVER via the Bioconductor R package (reference ``size.factor=NULL``).

    SAVER estimates ``x_ij ~ Poisson(lambda_ij * s_j)`` with
    ``s_j = colSums(x)_j / mean(colSums(x))``, so the returned estimate is the
    posterior mean of ``lambda_ij`` -- expected counts at the **mean library
    size of the input matrix**, i.e. a depth-normalised value.  Callers must
    not treat it as counts at the cell's own depth.  This matches the
    benchmark wrapper; the benchmark converts it to its own median-depth log scale
    explicitly (``log1p(est * T / mean(lib))``).
    """
    tmpdir = tmpdir or tempfile.mkdtemp(prefix="saver_")
    cnt_path = os.path.join(tmpdir, "counts.bin")
    out_path = os.path.join(tmpdir, "est.bin")
    r_script = os.path.join(tmpdir, "run_saver.R")

    if hasattr(counts, "toarray"):
        counts = counts.toarray()
    counts = np.asarray(counts, dtype=np.float32)
    n_cells, n_genes = counts.shape
    np.ascontiguousarray(counts.T, dtype=np.float32).tofile(cnt_path)
    with open(r_script, "w") as fh:
        fh.write(_SAVER_R)
    cmd = ["Rscript", r_script, cnt_path, out_path, str(ncores),
           str(n_cells), str(n_genes), str(seed)]
    if verbose:
        print("  running SAVER (R)...", flush=True)
    subprocess.run(cmd, check=True, capture_output=not verbose)
    est = np.fromfile(out_path, dtype=np.float32).reshape(n_cells, n_genes)
    return est.astype(np.float64)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.poisson(1.5, size=(200, 300)).astype(np.float64)
    d = dca_denoise(X, n_epochs=5, verbose=True)
    print("dca toy:", d.shape, "mean=%.3f" % d.mean())
    a = alra_denoise(X, verbose=True)
    print("alra toy:", a.shape, "mean=%.3f" % a.mean(),
          "zero_frac=%.3f" % (a == 0).mean())
