"""Shared utilities for the M6 burst-agreement analyses.

All functions are read-only with respect to the frozen inputs.  Code,
comments and printed output are in English per the repository convention.
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import stats

N_BOOT = 5000
BOOT_SEED = 20261117
DEFAULT_CHUNK = 2000


def read_gtf_maps(path: Path | str) -> tuple[dict[str, str], dict[str, str]]:
    """Return versioned and unversioned Ensembl ID -> gene symbol maps."""
    pat_id = re.compile(r'gene_id "([^"]+)"')
    pat_name = re.compile(r'gene_name "([^"]+)"')
    full: dict[str, str] = {}
    base: dict[str, str] = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if "\tgene\t" not in line:
                continue
            match_id = pat_id.search(line)
            match_name = pat_name.search(line)
            if match_id is None or match_name is None:
                continue
            gene_id = match_id.group(1)
            symbol = match_name.group(1)
            full[gene_id] = symbol
            base[gene_id.split(".")[0]] = symbol
    return full, base


def map_gene_ids(
    ids: pd.Series,
    full: dict[str, str],
    base: dict[str, str],
    symbol_universe: set[str],
) -> tuple[pd.Series, pd.Series]:
    """Map gene identifiers to symbols with version/base/direct fallbacks.

    The fallback order is pre-specified in the M6 README: versioned
    Ensembl ID, unversioned Ensembl ID, then direct symbol match.
    """
    symbols: list[str | float] = []
    methods: list[str] = []
    for gene_id in ids.astype(str):
        if gene_id in full:
            symbols.append(full[gene_id])
            methods.append("versioned")
            continue
        base_id = gene_id.split(".")[0]
        if base_id in base:
            symbols.append(base[base_id])
            methods.append("base")
            continue
        if gene_id in symbol_universe:
            symbols.append(gene_id)
            methods.append("symbol")
            continue
        symbols.append(np.nan)
        methods.append("unmapped")
    return (
        pd.Series(symbols, index=ids.index, name="symbol"),
        pd.Series(methods, index=ids.index, name="map_method"),
    )


def h5ad_var_names(path: Path | str) -> list[str]:
    """Read the var index of an h5ad file without loading the matrix."""
    with h5py.File(path, "r") as handle:
        return [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in handle["var/_index"][:]
        ]


def h5ad_obs_names(path: Path | str) -> list[str]:
    """Read the obs index of an h5ad file without loading the matrix."""
    with h5py.File(path, "r") as handle:
        return [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in handle["obs/_index"][:]
        ]


def cluster_mask(path: Path | str, level: str = "C4", key: str = "cluster8") -> np.ndarray:
    """Return a boolean cell mask for one stored categorical level."""
    with h5py.File(path, "r") as handle:
        categories = [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in handle[f"obs/{key}/categories"][:]
        ]
        codes = handle[f"obs/{key}/codes"][:]
    if level not in categories:
        raise KeyError(f"{level!r} not in obs/{key}/categories: {categories}")
    return codes == categories.index(level)


def effective_transforms(
    r: np.ndarray, b: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute per-cell effective burst coordinates from NB2D r and b.

    Primary B_eff follows the pre-specified M6 definition
    ``b * sqrt(1 + r)``.  ``B_SI`` is the literal Supplementary
    Information form ``ksyn_eff / koff_eff =
    b * sqrt(1 + r) * (sqrt(1 + r) + 1)`` and is reported as a labelled
    sensitivity, not as the primary burst size.
    """
    r = np.clip(np.asarray(r, dtype=np.float64), 0.0, None)
    b = np.clip(np.asarray(b, dtype=np.float64), 0.0, None)
    root = np.sqrt(1.0 + r)
    kon = root - 1.0
    return {
        "F": kon / (kon + 1.0),
        "B": b * root,
        "B_SI": b * (kon + 1.0) * (kon + 2.0),
        "mu": r * b,
        "b": b,
    }


def load_gene_means(
    path: Path | str,
    masks: dict[str, np.ndarray],
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, pd.DataFrame]:
    """Arithmetic gene-level means of effective parameters over cells.

    Parameters
    ----------
    path
        h5ad file with dense layers ``r`` and ``b``.
    masks
        Mapping from output name to a boolean cell mask.  Each mask must
        have one entry per cell.  ``np.ones(n_cells, bool)`` means all
        cells.
    chunk
        Number of genes read per h5py slice.

    Returns
    -------
    dict
        Mapping from mask name to a DataFrame indexed by gene symbol with
        columns ``F``, ``B``, ``B_SI``, ``mu``, ``b`` and ``n_cells``.
    """
    keys = ("F", "B", "B_SI", "mu", "b")
    with h5py.File(path, "r") as handle:
        genes = [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in handle["var/_index"][:]
        ]
        n_cells, n_genes = handle["layers/r"].shape
        checked: dict[str, np.ndarray] = {}
        for name, mask in masks.items():
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != (n_cells,):
                raise ValueError(
                    f"mask {name!r} has shape {mask.shape}, expected ({n_cells},)"
                )
            checked[name] = mask
        sums = {
            name: {key: np.zeros(n_genes, dtype=np.float64) for key in keys}
            for name in checked
        }
        counts = {
            name: {key: np.zeros(n_genes, dtype=np.int64) for key in keys}
            for name in checked
        }
        for start in range(0, n_genes, chunk):
            stop = min(start + chunk, n_genes)
            r = handle["layers/r"][:, start:stop]
            b = handle["layers/b"][:, start:stop]
            values = effective_transforms(r, b)
            for name, mask in checked.items():
                use_all = bool(mask.all())
                for key, array in values.items():
                    sub = array if use_all else array[mask]
                    finite = np.isfinite(sub)
                    sums[name][key][start:stop] = np.where(
                        finite, sub, 0.0
                    ).sum(axis=0)
                    counts[name][key][start:stop] = finite.sum(axis=0)
    out: dict[str, pd.DataFrame] = {}
    for name, mask in checked.items():
        data = {}
        for key in keys:
            numerator = sums[name][key]
            denominator = counts[name][key]
            with np.errstate(invalid="ignore", divide="ignore"):
                data[key] = np.where(
                    denominator > 0, numerator / denominator, np.nan
                )
        frame = pd.DataFrame(data, index=pd.Index(genes, name="gene"))
        frame["n_cells"] = int(mask.sum())
        out[name] = frame
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation without a warning for constant input."""
    a_centered = a - a.mean()
    b_centered = b - b.mean()
    denominator = np.sqrt(
        float(np.dot(a_centered, a_centered))
        * float(np.dot(b_centered, b_centered))
    )
    if denominator <= 0:
        return float("nan")
    return float(np.dot(a_centered, b_centered) / denominator)


def spearman_boot(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, float | int]:
    """Spearman rho, gene-bootstrap 95% CI and two-sided p.

    The bootstrap resamples genes with replacement (5,000 draws by
    default) and recomputes the Spearman correlation on the average ranks.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    n = int(x.size)
    if n < 3:
        return {"n": n, "rho": np.nan, "ci_lo": np.nan,
                "ci_hi": np.nan, "p": np.nan}
    rank_x = stats.rankdata(x)
    rank_y = stats.rankdata(y)
    rho = _pearson(rank_x, rank_y)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for index in range(n_boot):
        draw = rng.integers(0, n, size=n)
        boot[index] = _pearson(rank_x[draw], rank_y[draw])
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    if not np.isfinite(rho) or abs(rho) >= 1.0:
        p_value = 0.0 if np.isfinite(rho) else np.nan
    else:
        t_stat = rho * np.sqrt((n - 2) / (1.0 - rho * rho))
        p_value = 2.0 * stats.t.sf(abs(t_stat), n - 2)
    return {
        "n": n,
        "rho": float(rho),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p": float(p_value),
    }


def _rank_residual(values: np.ndarray, covariate: np.ndarray) -> np.ndarray:
    """Residual of rank(values) after linear regression on rank(covariate)."""
    design = np.column_stack(
        [np.ones_like(covariate, dtype=np.float64), covariate]
    )
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coefficients


def partial_spearman_boot(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, float | int]:
    """Partial Spearman rho controlling for z, with gene bootstrap CI.

    Ranks are residualised once on the full sample; the bootstrap then
    resamples the residual pairs over genes.  The p-value uses the
    asymptotic t approximation with df = n - 3.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[finite], y[finite], z[finite]
    n = int(x.size)
    if n < 4:
        return {"n": n, "rho": np.nan, "ci_lo": np.nan,
                "ci_hi": np.nan, "p": np.nan}
    rank_x = stats.rankdata(x)
    rank_y = stats.rankdata(y)
    rank_z = stats.rankdata(z)
    resid_x = _rank_residual(rank_x, rank_z)
    resid_y = _rank_residual(rank_y, rank_z)
    rho = _pearson(resid_x, resid_y)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for index in range(n_boot):
        draw = rng.integers(0, n, size=n)
        boot[index] = _pearson(resid_x[draw], resid_y[draw])
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    if not np.isfinite(rho) or abs(rho) >= 1.0:
        p_value = 0.0 if np.isfinite(rho) else np.nan
    else:
        t_stat = rho * np.sqrt((n - 3) / (1.0 - rho * rho))
        p_value = 2.0 * stats.t.sf(abs(t_stat), n - 3)
    return {
        "n": n,
        "rho": float(rho),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p": float(p_value),
    }


def format_p_value(p_value: float) -> str:
    """Format a p-value, marking double-underflow as ``<1e-300``."""
    if not np.isfinite(p_value):
        return "NA"
    if p_value == 0.0:
        return "<1e-300"
    return f"{p_value:.3g}"


def expression_bins(
    df: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    comparison: str,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Within-expression-bin Spearman rho on complete positive pairs."""
    work = df[[x, y, z]].apply(pd.to_numeric, errors="coerce").dropna()
    work = work[(work[x] > 0) & (work[y] > 0)]
    work = work.assign(log_z=np.log1p(work[z]))
    bin_id = pd.qcut(
        work["log_z"], n_bins, labels=False, duplicates="drop"
    )
    rows = []
    for number, group in work.groupby(bin_id, sort=True):
        if len(group) < 3:
            continue
        rho, p_value = stats.spearmanr(group[x], group[y])
        rows.append(
            {
                "comparison": comparison,
                "bin": int(number) + 1,
                "n_genes": int(len(group)),
                "spearman_rho": float(rho),
                "p_value": float(p_value),
                "log_expression_lo": float(group["log_z"].min()),
                "log_expression_hi": float(group["log_z"].max()),
            }
        )
    return pd.DataFrame(rows)


def summary_row(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    analysis_id: str,
    checkpoint: str,
    cell_set: str,
    reference: str,
    comparison: str,
    gene_filter: pd.Series | None = None,
    notes: str = "",
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, object]:
    """Build one row of the long summary table."""
    work = df if gene_filter is None else df.loc[gene_filter]
    work = work[[x, y]].apply(pd.to_numeric, errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan).dropna()
    work = work[(work[x] > 0) & (work[y] > 0)]
    result = spearman_boot(work[x].to_numpy(), work[y].to_numpy(),
                           n_boot=n_boot, seed=seed)
    return {
        "analysis_id": analysis_id,
        "checkpoint": checkpoint,
        "cell_set": cell_set,
        "reference": reference,
        "comparison": comparison,
        "x_quantity": x,
        "y_quantity": y,
        "gene_filter": "none" if gene_filter is None else analysis_id,
        "n_genes": result["n"],
        "spearman_rho": result["rho"],
        "ci_lo": result["ci_lo"],
        "ci_hi": result["ci_hi"],
        "p_value": result["p"],
        "p_value_text": format_p_value(result["p"]),
        "n_bootstrap": n_boot,
        "bootstrap_seed": seed,
        "notes": notes,
    }


def partial_summary_row(
    df: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    *,
    analysis_id: str,
    checkpoint: str,
    cell_set: str,
    reference: str,
    comparison: str,
    notes: str = "",
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, object]:
    """Build one partial-Spearman row of the long summary table."""
    work = df[[x, y, z]].apply(pd.to_numeric, errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan).dropna()
    result = partial_spearman_boot(
        work[x].to_numpy(), work[y].to_numpy(), work[z].to_numpy(),
        n_boot=n_boot, seed=seed,
    )
    return {
        "analysis_id": analysis_id,
        "checkpoint": checkpoint,
        "cell_set": cell_set,
        "reference": reference,
        "comparison": comparison,
        "x_quantity": x,
        "y_quantity": y,
        "gene_filter": f"partial:{z}",
        "n_genes": result["n"],
        "spearman_rho": result["rho"],
        "ci_lo": result["ci_lo"],
        "ci_hi": result["ci_hi"],
        "p_value": result["p"],
        "p_value_text": format_p_value(result["p"]),
        "n_bootstrap": n_boot,
        "bootstrap_seed": seed,
        "notes": notes,
    }
