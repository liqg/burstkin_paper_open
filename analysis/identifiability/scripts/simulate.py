"""Synthetic count generators for the NB2D identifiability analysis.

Three scenarios are used:

``smooth_nb2d``
    NB2D counts with smooth ``r`` and ``b`` along a latent cell axis.
``mean_only``
    The same smooth mean, but ``r`` is independent of the latent axis; only
    ``r * b`` is structured.  This is the unidentifiable regime for ``r``.
``burst``
    Beta-Poisson counts from smooth ``kon``, ``koff`` and ``ksyn``.

The generators return the AnnData object and a dict of true cell-by-gene
arrays.  No BurstKin fit is performed here.
"""
from __future__ import annotations

import numpy as np
import anndata as ad
import scipy.sparse as sp
from scipy.stats import beta as beta_dist
from scipy.stats import nbinom, poisson


def _base(rng: np.random.Generator, n_cells: int, n_genes: int):
    t = rng.uniform(0.0, 1.0, n_cells)
    phase = rng.uniform(0.0, 2.0 * np.pi, n_genes)
    gene_effect = rng.normal(0.0, 0.25, n_genes)
    library = np.exp(rng.normal(np.log(4000.0), 0.35, n_cells))
    return t, phase, gene_effect, library


def _annulus(t, phase, gene_effect, library, n_cells, n_genes, counts):
    a = ad.AnnData(
        X=sp.csr_matrix(counts.astype(np.float32)),
        obs={"cell": [f"c{i}" for i in range(n_cells)]},
        var={"gene": [f"g{j}" for j in range(n_genes)]},
    )
    a.obs_names = a.obs["cell"].astype(str)
    a.var_names = a.var["gene"].astype(str)
    a.obs["latent"] = t
    a.obs["library_size"] = counts.sum(axis=1)
    return a


def _nb_counts(rng, r, b, library):
    mu = r * b * (library[:, None] / np.median(library))
    p = r / (r + mu)
    return nbinom.rvs(n=r, p=p, random_state=rng)


def smooth_nb2d(seed: int = 0, n_cells: int = 2500, n_genes: int = 400):
    rng = np.random.default_rng(seed)
    t, phase, gene_effect, library = _base(rng, n_cells, n_genes)
    wave = np.sin(2.0 * np.pi * t[:, None] + phase[None, :])
    log_r = np.log(2.5) + 0.55 * wave + gene_effect[None, :]
    log_b = np.log(3.0) + 0.45 * np.cos(2.0 * np.pi * t[:, None]
                                         + phase[None, :]) + 0.7 * gene_effect[None, :]
    r = np.exp(np.clip(log_r, -1.5, 3.5))
    b = np.exp(np.clip(log_b, -1.5, 3.5))
    counts = _nb_counts(rng, r, b, library)
    true = {"log_mu": np.log(r * b), "log_r": np.log(r),
            "log_b": np.log(b), "log_F": np.log(_f_eff(r)),
            "log_B": np.log(_b_eff(r, b))}
    return _annulus(t, phase, gene_effect, library, n_cells, n_genes,
                    counts), true


def mean_only(seed: int = 0, n_cells: int = 2500, n_genes: int = 400):
    rng = np.random.default_rng(seed)
    t, phase, gene_effect, library = _base(rng, n_cells, n_genes)
    log_mu = np.log(7.5) + 0.55 * np.sin(2.0 * np.pi * t[:, None]
                                         + phase[None, :]) + gene_effect[None, :]
    mu_norm = np.exp(np.clip(log_mu, -1.5, 3.5))
    log_r = np.log(2.5) + rng.normal(0.0, 0.75, (n_cells, n_genes))
    r = np.exp(np.clip(log_r, -1.5, 3.5))
    b = mu_norm / r
    counts = _nb_counts(rng, r, b, library)
    true = {"log_mu": np.log(r * b), "log_r": np.log(r),
            "log_b": np.log(b), "log_F": np.log(_f_eff(r)),
            "log_B": np.log(_b_eff(r, b))}
    return _annulus(t, phase, gene_effect, library, n_cells, n_genes,
                    counts), true


def burst(seed: int = 0, n_cells: int = 2500, n_genes: int = 400):
    rng = np.random.default_rng(seed)
    t, phase, gene_effect, library = _base(rng, n_cells, n_genes)
    wave = np.sin(2.0 * np.pi * t[:, None] + phase[None, :])
    wave2 = np.cos(2.0 * np.pi * t[:, None] + phase[None, :])
    kon = np.exp(np.log(2.0) + 0.55 * wave + 0.5 * gene_effect[None, :])
    koff = np.exp(np.log(1.5) + 0.35 * wave2 - 0.3 * gene_effect[None, :])
    ksyn = np.exp(np.log(10.0) + 0.45 * wave2 + 0.8 * gene_effect[None, :])
    total = ksyn * (library[:, None] / np.median(library))
    z = beta_dist.rvs(kon, koff, random_state=rng)
    counts = poisson.rvs(z * total, random_state=rng)
    pon = kon / (kon + koff)
    mu_norm = ksyn * pon
    f_eff = kon * koff / (kon + koff)
    b_eff = ksyn / koff
    true = {"log_mu": np.log(mu_norm), "log_r": None, "log_b": None,
            "log_F": np.log(f_eff), "log_B": np.log(ksyn)}
    return _annulus(t, phase, gene_effect, library, n_cells, n_genes,
                    counts), true


def _f_eff(r):
    kon = np.sqrt(1.0 + r) - 1.0
    return kon / (kon + 1.0)


def _b_eff(r, b):
    kon = np.sqrt(1.0 + r) - 1.0
    pon = kon / (kon + 1.0)
    return r * b / pon


def effective_from_nb2d(r, b):
    """Return the effective burst coordinates implied by NB2D ``r``/``b``."""
    kon = np.sqrt(1.0 + np.maximum(r, 0.0)) - 1.0
    pon = kon / (kon + 1.0)
    return {
        "log_mu": np.log(np.maximum(r * b, 1e-12)),
        "log_r": np.log(np.maximum(r, 1e-12)),
        "log_b": np.log(np.maximum(b, 1e-12)),
        "log_F": np.log(np.maximum(kon / (kon + 1.0), 1e-12)),
        "log_B": np.log(np.maximum(r * b / np.maximum(pon, 1e-12), 1e-12)),
    }
