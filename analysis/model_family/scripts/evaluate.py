#!/usr/bin/env python3
"""Held-out calibration, variance_calibration_error and common predictive scores for S6.

Metric definitions (all computed on held-out cells only)
--------------------------------------------------------
Mean calibration
  * ``mean_cell_R_median`` / ``mean_cell_slope_median``: per gene, Pearson R
    and OLS slope of the observed count on the predicted mean across held-out
    cells (``y ~ mu_hat``), then the median across genes.  The slope is 1 when
    the predicted cell-to-cell mean variation has the right scale.
  * ``mean_gene_R`` / ``mean_gene_slope``: per gene, the mean observed count
    and mean predicted mean over held-out cells; Pearson R and OLS slope of
    ``log10(obs_mean) ~ log10(pred_mean)`` across genes.
  * ``mean_ratio_median``: median over genes of ``pred_mean / obs_mean``.
  * ``mean_abs_log10_ratio_median``: median over genes of
    ``|log10(pred_mean / obs_mean)|``.

Variance calibration
  * Per gene, ``pred_var_gene = mean_i(var_i + mu_i^2) - mean_i(mu_i)^2`` is
    the model-implied marginal variance of counts across the held-out cells,
    directly comparable with the observed sample variance of ``y``.
  * ``var_gene_R`` / ``var_gene_slope``: Pearson R and OLS slope of
    ``log10(obs_var) ~ log10(pred_var)`` across genes.
  * ``variance_calibration_error`` (mean calibration of variance): median over genes of
    ``|ln(pred_var_gene / obs_var_gene)|``.  Lower is better; 0 is perfect.
  * ``var_ratio_median``: median over genes of ``pred_var / obs_var``.
  * ``var_cell_R_median`` / ``var_cell_slope_median``: per gene, Pearson R
    and OLS slope of the squared residual ``(y - mu_hat)^2`` on the predicted
    per-cell variance ``var_hat`` across held-out cells, median across genes.

Predictive score
  * Common NB2 score: every arm is scored by a negative-binomial PMF whose
    first two moments are the arm's own predicted ``mu`` and ``var``
    (``r = mu^2 / (var - mu)``).  When ``var <= mu`` the Poisson limit is
    used.  This is a proper log score for a *common* evaluation family, so
    values are comparable across arms; raw training NLLs are never compared.
  * Common Poisson score: ``Pois(mu)`` log score, a mean-only proper score.
  * Native score (optional): the arm's own predictive family (NB2 for NB2D,
    Poisson for the Poisson arm, Beta-Poisson for BP3R, discretised
    log1p-normal for the Gaussian arm).  Reported as a secondary diagnostic;
    the primary cross-arm comparison is the common NB2 score.

All code is English only.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from scipy.special import gammaln, xlogy

from burstkin.features import get_feature_extractor
from burstkin.models import BetaPoissonAnalytic

import common

LOG_EPS = 1e-300
_BP_INTEGRATOR = BetaPoissonAnalytic()


# ------------------------- density helpers -------------------------
def logp_poisson(x: np.ndarray, mu: np.ndarray) -> np.ndarray:
    mu = np.clip(np.asarray(mu, dtype=np.float64), LOG_EPS, None)
    x = np.asarray(x, dtype=np.float64)
    return xlogy(x, mu) - mu - gammaln(x + 1.0)


def logp_nb2(x: np.ndarray, mu: np.ndarray, r: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mu = np.clip(np.asarray(mu, dtype=np.float64), LOG_EPS, None)
    r = np.maximum(np.asarray(r, dtype=np.float64), 1e-9)
    log_r = np.log(r)
    log_rmu = np.log(r + mu)
    out = (gammaln(x + r) - gammaln(r) - gammaln(x + 1.0)
           + r * (log_r - log_rmu) + x * (np.log(mu) - log_rmu))
    huge = r > 1e6
    if np.any(huge):
        out = np.where(huge, logp_poisson(x, mu), out)
    return out


def logp_common_nb2(x: np.ndarray, mu: np.ndarray,
                    var: np.ndarray) -> np.ndarray:
    """Common NB2 log score using each arm's predicted first two moments."""
    x = np.asarray(x, dtype=np.float64)
    mu = np.clip(np.asarray(mu, dtype=np.float64), LOG_EPS, 1e12)
    var = np.asarray(var, dtype=np.float64)
    over = var > mu * (1.0 + 1e-8)
    out = np.empty_like(mu)
    if np.any(over):
        excess = var[over] - mu[over]
        r = np.clip(mu[over] ** 2 / np.maximum(excess, 1e-12), 1e-9, 1e12)
        out[over] = logp_nb2(x[over], mu[over], r)
    if np.any(~over):
        out[~over] = logp_poisson(x[~over], mu[~over])
    return out


def logp_bp(x: np.ndarray, kon: np.ndarray, koff: np.ndarray,
            ksyn: np.ndarray, scale: np.ndarray,
            chunk: int = 4000) -> np.ndarray:
    """Beta-Poisson log density, lambda = ksyn * depth scale."""
    shape = np.shape(x)
    xf = np.array(x, dtype=np.float64, order="C").ravel()
    konf = np.array(np.broadcast_to(
        np.asarray(kon, dtype=np.float64), shape), order="C").ravel()
    kofff = np.array(np.broadcast_to(
        np.asarray(koff, dtype=np.float64), shape), order="C").ravel()
    lamf = np.array(np.broadcast_to(
        np.asarray(ksyn, dtype=np.float64)
        * np.asarray(scale, dtype=np.float64), shape), order="C").ravel()
    out = np.full(xf.shape, np.nan, dtype=np.float64)
    for start in range(0, xf.size, chunk):
        end = min(start + chunk, xf.size)
        with torch.no_grad():
            alpha = torch.from_numpy(konf[start:end])
            beta = torch.from_numpy(kofff[start:end])
            lam = torch.from_numpy(lamf[start:end])
            xb = torch.from_numpy(xf[start:end])
            out[start:end] = _BP_INTEGRATOR.forward_log_prob(
                alpha, beta, lam, xb).numpy()
    return out.reshape(shape)


def logp_gaussian_log1p(x: np.ndarray, m: np.ndarray,
                        sigma2: float,
                        scale: Optional[np.ndarray] = None) -> np.ndarray:
    """Proper PMF from a discretised Normal on the log1p scale.

    Bin edges are the midpoints between consecutive ``log1p(y)`` values, with
    the first lower edge at ``-inf``; P(y) is the Normal mass in the bin.
    When ``scale`` is supplied the Normal is on the depth-normalised scale
    ``log1p(y * scale)``, i.e. the Gaussian log1p arm trained on normalised
    expression; ``scale`` broadcasts over the last axis.
    """
    from scipy.special import ndtr
    x = np.asarray(x, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    sigma = np.sqrt(max(float(sigma2), 1e-12))
    if scale is None:
        z = x
        z_prev = np.maximum(x - 1.0, 0.0)
        z_next = x + 1.0
    else:
        scale = np.asarray(scale, dtype=np.float64)
        z = x * scale
        z_prev = np.maximum(x - 1.0, 0.0) * scale
        z_next = (x + 1.0) * scale
    log1p_z = np.log1p(z)
    lower = np.where(
        x > 0, 0.5 * (np.log1p(z_prev) + log1p_z),
        -np.inf)
    upper = 0.5 * (log1p_z + np.log1p(z_next))
    p = ndtr((upper - m) / sigma) - ndtr((lower - m) / sigma)
    return np.log(np.clip(p, LOG_EPS, 1.0))


# ------------------------- moment prediction -------------------------
def _trunk_net(model):
    return getattr(model, "model", model)


@torch.no_grad()
def moments_for_block(adata, model, arm: str, cells: np.ndarray,
                      genes: np.ndarray, extractor, device: str,
                      gaussian_sigma2: Optional[float] = None,
                      gaussian_mapping: str = "lognormal"
                      ) -> Dict[str, np.ndarray]:
    """Predict count-scale moments for a block of genes on selected cells.

    Features are extracted in one call per block (gene-major order) so the
    Numba parallel loop is amortised over thousands of samples.  Returns
    arrays of shape ``(n_genes_block, n_cells)`` plus per-observation params.
    """
    net = _trunk_net(model).to(device).eval()
    n_genes = len(genes)
    n_cells = len(cells)
    batch_cells = np.tile(np.asarray(cells, dtype=np.int64), n_genes)
    batch_genes = np.repeat(np.asarray(genes, dtype=np.int64), n_cells)
    feats = extractor.extract(batch_cells, batch_genes).float().to(device)
    out = net(feats).cpu().numpy().astype(np.float64)
    out = out.reshape(n_genes, n_cells, -1)
    scale = common.depth_scale(adata, cells)[None, :]

    if arm == "nb2d":
        r = np.exp(out[:, :, 0])
        b = np.exp(out[:, :, 1])
        mu = (r * b) * scale
        var = mu + mu ** 2 / np.maximum(r, 1e-12)
        params = {"r": r, "b": b}
    elif arm == "bp3r":
        kon = np.exp(out[:, :, 0])
        koff = np.exp(out[:, :, 1])
        ksyn = np.exp(out[:, :, 2])
        lam = ksyn * scale
        denom = kon + koff
        pon = kon / np.maximum(denom, 1e-12)
        mu = lam * pon
        var = mu + lam ** 2 * kon * koff / (
            np.maximum(denom, 1e-12) ** 2 * (denom + 1.0))
        params = {"kon": kon, "koff": koff, "ksyn": ksyn}
    elif arm == "poisson":
        mu = np.exp(out[:, :, 0]) * scale
        var = mu.copy()
        params = {}
    elif arm in ("gaussian", "gaussian_norm"):
        if gaussian_sigma2 is None:
            raise ValueError("gaussian arm needs sigma2")
        m = out[:, :, 0]
        s2 = float(gaussian_sigma2)
        if gaussian_mapping == "lognormal":
            # If log(1+Z) ~ Normal(m, s2), then 1+Z is lognormal.
            mu_norm = np.exp(m + 0.5 * s2) - 1.0
            var_norm = (np.exp(s2) - 1.0) * np.exp(2.0 * m + s2)
        elif gaussian_mapping == "naive":
            # Plain inverse link plus a first-order (delta-method) variance.
            mu_norm = np.expm1(m)
            var_norm = (1.0 + mu_norm) ** 2 * s2
        else:
            raise ValueError(gaussian_mapping)
        if arm == "gaussian_norm":
            # Z = Y / scale is the depth-normalised count.
            mu = mu_norm * scale
            var = var_norm * scale ** 2
        else:
            mu = mu_norm
            var = var_norm
        params = {"log1p_mean": m}
    else:
        raise ValueError(f"unknown arm {arm!r}")

    mu = np.clip(mu, 1e-12, 1e12)
    var = np.clip(var, 1e-12, 1e12)
    return {"mu": mu, "var": var, "params": params}


# ------------------------- per-gene metrics -------------------------
def _corr_and_slope(y: np.ndarray, x: np.ndarray):
    """Pearson R and OLS slope of y on x; NaN when x has no variance."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return np.nan, np.nan
    vx = np.var(x)
    vy = np.var(y)
    if vx < 1e-18 or vy < 1e-18:
        return np.nan, np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        r = float(np.corrcoef(y, x)[0, 1])
    slope = float(np.cov(y, x, bias=True)[0, 1] / vx)
    return r, slope


def metrics_for_gene(y: np.ndarray, mu: np.ndarray, var: np.ndarray,
                     arm: str, params: Dict[str, np.ndarray],
                     scale: np.ndarray,
                     gaussian_sigma2: Optional[float] = None,
                     native_bp: bool = False,
                     native_score: Optional[float] = None
                     ) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    n = y.size

    obs_mean = float(np.mean(y))
    obs_var = float(np.var(y, ddof=1)) if n > 1 else np.nan
    pred_mean = float(np.mean(mu))
    pred_var = float(np.mean(var + mu ** 2) - pred_mean ** 2)

    cell_R_mean, cell_slope_mean = _corr_and_slope(y, mu)
    resid2 = (y - mu) ** 2
    cell_R_var, cell_slope_var = _corr_and_slope(resid2, var)

    nb2_score = float(np.mean(logp_common_nb2(y, mu, var)))
    pois_score = float(np.mean(logp_poisson(y, mu)))

    if native_score is None or not np.isfinite(native_score):
        native_score = np.nan
    else:
        native_score = float(native_score)

    return {
        "n_held": float(n),
        "obs_mean": obs_mean,
        "pred_mean": pred_mean,
        "obs_var": obs_var,
        "pred_var": pred_var,
        "mean_ratio": pred_mean / obs_mean if obs_mean > 0 else np.nan,
        "mean_abs_log10_ratio": (abs(np.log10(pred_mean / obs_mean))
                                 if obs_mean > 0 and pred_mean > 0 else np.nan),
        "var_ratio": pred_var / obs_var if obs_var > 0 else np.nan,
        "var_abs_log_ratio": (abs(np.log(pred_var / obs_var))
                              if obs_var > 0 and pred_var > 0 else np.nan),
        "cell_R_mean": cell_R_mean,
        "cell_slope_mean": cell_slope_mean,
        "cell_R_var": cell_R_var,
        "cell_slope_var": cell_slope_var,
        "nb2_logscore": nb2_score,
        "poisson_logscore": pois_score,
        "native_logscore": native_score,
    }


def _gene_level_calibration(obs: np.ndarray, pred: np.ndarray):
    """Across-gene log10 R and OLS slope of observed on predicted."""
    ok = (np.isfinite(obs) & np.isfinite(pred) & (obs > 0) & (pred > 0))
    if ok.sum() < 10:
        return np.nan, np.nan, int(ok.sum())
    lo = np.log10(obs[ok])
    lp = np.log10(pred[ok])
    vp = np.var(lp)
    if vp < 1e-18:
        return np.nan, np.nan, int(ok.sum())
    r = float(np.corrcoef(lo, lp)[0, 1])
    slope = float(np.cov(lo, lp, bias=True)[0, 1] / vp)
    return r, slope, int(ok.sum())


def summarise_genes(rows: Dict[str, np.ndarray],
                    sigma2: Optional[float] = None) -> Dict[str, float]:
    """Aggregate per-gene metric arrays into one summary row."""
    def med(key):
        arr = np.asarray(rows[key], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return float(np.median(arr)) if arr.size else np.nan

    mean_R, mean_slope, n_mean = _gene_level_calibration(
        rows["obs_mean"], rows["pred_mean"])
    var_R, var_slope, n_var = _gene_level_calibration(
        rows["obs_var"], rows["pred_var"])

    out = {
        "mean_cell_R_median": med("cell_R_mean"),
        "mean_cell_slope_median": med("cell_slope_mean"),
        "mean_gene_R": mean_R,
        "mean_gene_slope": mean_slope,
        "mean_gene_ratio_median": med("mean_ratio"),
        "mean_abs_log10_ratio_median": med("mean_abs_log10_ratio"),
        "var_gene_R": var_R,
        "var_gene_slope": var_slope,
        "var_ratio_median": med("var_ratio"),
        "var_abs_log_ratio_median": med("var_abs_log_ratio"),
        "variance_calibration_error": med("var_abs_log_ratio"),
        "var_cell_R_median": med("cell_R_var"),
        "var_cell_slope_median": med("cell_slope_var"),
        "common_nb2_logscore": float(np.mean(rows["nb2_logscore"])),
        "common_poisson_logscore": float(np.mean(rows["poisson_logscore"])),
        "native_logscore": (
            float(np.nanmean(rows["native_logscore"]))
            if np.isfinite(rows["native_logscore"]).any() else np.nan),
        "n_genes_mean_cal": n_mean,
        "n_genes_var_cal": n_var,
        "n_genes": int(len(rows["obs_mean"])),
        "gaussian_sigma2": np.nan if sigma2 is None else float(sigma2),
    }
    return out


def evaluate_arm(adata, model, arm: str, held: np.ndarray,
                 device: str = "cuda",
                 gaussian_sigma2: Optional[float] = None,
                 gaussian_mapping: str = "lognormal",
                 native_bp: bool = False,
                 n_threads: int = 8,
                 gene_block: int = 256) -> Dict[str, np.ndarray]:
    """Evaluate all held-out genes in blocks, predicting moments once."""
    import numba
    numba.set_num_threads(int(n_threads))

    cells = np.asarray(held, dtype=np.int64)
    extractor = get_feature_extractor("v3")(adata)
    scale = common.depth_scale(adata, cells)
    keys = ("n_held", "obs_mean", "pred_mean", "obs_var", "pred_var",
            "mean_ratio", "mean_abs_log10_ratio", "var_ratio",
            "var_abs_log_ratio", "cell_R_mean", "cell_slope_mean",
            "cell_R_var", "cell_slope_var", "nb2_logscore",
            "poisson_logscore", "native_logscore")
    rows = {k: np.empty(adata.n_vars, dtype=np.float64) for k in keys}
    gene_names = np.asarray(adata.var_names, dtype=object)

    for start in range(0, adata.n_vars, gene_block):
        end = min(start + gene_block, adata.n_vars)
        genes = np.arange(start, end, dtype=np.int64)
        mom = moments_for_block(
            adata, model, arm, cells, genes, extractor, device,
            gaussian_sigma2=gaussian_sigma2,
            gaussian_mapping=gaussian_mapping)
        sub = adata.layers["counts"][:, start:end]
        if hasattr(sub, "tocsr"):
            sub = sub.tocsr()[cells, :]
            y_block = sub.toarray()
        else:
            y_block = np.asarray(sub)[cells, :]

        # y_block is (cells, genes); the density helpers expect (genes, cells).
        yt = y_block.T
        native_block = None
        if arm == "nb2d":
            native_block = logp_nb2(
                yt, mom["mu"], np.maximum(mom["params"]["r"], 1e-9))
        elif arm == "poisson":
            native_block = logp_poisson(yt, mom["mu"])
        elif arm in ("gaussian", "gaussian_norm"):
            native_block = logp_gaussian_log1p(
                yt, mom["params"]["log1p_mean"], gaussian_sigma2,
                scale=(scale[None, :] if arm == "gaussian_norm" else None))
        elif arm == "bp3r" and native_bp:
            native_block = logp_bp(
                yt, mom["params"]["kon"], mom["params"]["koff"],
                mom["params"]["ksyn"], scale[None, :])

        for i, g in enumerate(genes):
            params = {k: v[i] for k, v in mom["params"].items()}
            native_score = (float(np.mean(native_block[i]))
                            if native_block is not None else np.nan)
            metrics = metrics_for_gene(
                y_block[:, i], mom["mu"][i], mom["var"][i], arm, params,
                scale, gaussian_sigma2=gaussian_sigma2, native_bp=native_bp,
                native_score=native_score)
            for k in keys:
                rows[k][g] = metrics[k]
        if end == adata.n_vars or (end // gene_block) % 10 == 0:
            print(f"[eval] {end}/{adata.n_vars} genes", flush=True)

    rows["gene_names"] = gene_names
    return rows
