#!/usr/bin/env python3
"""M6: NB2D effective parameters vs NASC-seq2 pooled 4sU ML estimates.

Primary analysis (pre-specified in analysis/burst_agreement/README.md)
--------------------------------------------------------------------------
Checkpoint : analysis/denoising_preprocess/results/processed/nasc.h5ad
Cells      : all 8,789
Statistic  : arithmetic mean over cells of the per-cell effective
             coordinates F_eff = (sqrt(1+r)-1)/sqrt(1+r),
             B_eff = b*sqrt(1+r), mu = r*b.
Reference  : authors' pooled 4sU ML table
             (ML_derived_burst_frequency_per_hour,
              ML_derived_burst_size,
              ML_derived_expression_rate_per_hour).
Association: Spearman rho over genes, two-sided p, and a 5,000-draw
             gene bootstrap 95% percentile CI (seed 20261117).

The analysis is rank-level.  It does not treat the 4sU ML fit as
molecular ground truth, it does not retrain any model, and it writes only
under analysis/burst_agreement/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import m6_common as C  # noqa: E402

ROOT = THIS_DIR.parents[2]
TABLE_DIR = ROOT / "analysis/burst_agreement/tables"
NASC_DENOISE = (
    ROOT / "analysis/denoising_preprocess/results/processed/nasc.h5ad"
)
NASC_VELO = ROOT / "analysis/fig3/nasc/results/nasc_velo.h5ad"
ML_POOLED = ROOT / "analysis/fig1/results/work_ml_c4/pooled_estimable.csv"
ML_C4 = ROOT / "analysis/fig1/results/work_ml_c4/c4_ml.csv"
GTF = Path(os.environ.get(
    "GENCODE_GTF",
    ROOT / "database/gencode/gencode.vM38.basic.annotation.gtf.gz"))

# Fig. 1 grid filter (analysis/fig1/scripts/common.py).
KON_LO, KON_HI = 0.002, 50.0
KOFF_LO, KOFF_HI = 0.25, 500.0
KSYN_LO, KSYN_HI = 1.0, 200.0
BS_MIN = 0.04


def load_ml_pooled(
    full: dict[str, str],
    base: dict[str, str],
    symbol_universe: set[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read, map and de-duplicate the authors' pooled 4sU ML table."""
    ml = pd.read_csv(ML_POOLED)
    ml["symbol"], ml["map_method"] = C.map_gene_ids(
        ml["Gene_ID"], full, base, symbol_universe
    )
    counts = {
        "ml_rows": int(len(ml)),
        "mapped_versioned": int((ml["map_method"] == "versioned").sum()),
        "mapped_base_fallback": int((ml["map_method"] == "base").sum()),
        "mapped_symbol_fallback": int((ml["map_method"] == "symbol").sum()),
        "unmapped": int((ml["map_method"] == "unmapped").sum()),
    }
    mapped = ml.dropna(subset=["symbol"]).copy()
    counts["mapped_rows"] = int(len(mapped))
    counts["mapped_symbols_total"] = int(mapped["symbol"].nunique())

    in_nb2d = mapped[mapped["symbol"].isin(symbol_universe)].copy()
    counts["rows_in_nb2d"] = int(len(in_nb2d))
    counts["unique_symbols_in_nb2d"] = int(in_nb2d["symbol"].nunique())
    counts["duplicate_rows_in_nb2d"] = int(
        len(in_nb2d) - in_nb2d["symbol"].nunique()
    )

    in_nb2d = in_nb2d.sort_values(
        "Average_expression", ascending=False, kind="mergesort"
    )
    deduped = in_nb2d.drop_duplicates("symbol", keep="first").copy()
    counts["rows_after_dedupe"] = int(len(deduped))
    counts["dedupe_rule"] = "highest Average_expression"
    return deduped, counts


def load_ml_c4(
    full: dict[str, str],
    base: dict[str, str],
    symbol_universe: set[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read, filter and map the authors' C4 ML refit."""
    c4 = pd.read_csv(ML_C4)
    counts = {"c4_rows": int(len(c4))}
    success = c4["success"].astype(bool)
    counts["c4_success"] = int(success.sum())
    finite_positive = (
        np.isfinite(c4[["kon", "koff", "ksyn", "burst_size"]]).all(axis=1)
        & (c4[["kon", "koff", "ksyn", "burst_size"]] > 0).all(axis=1)
    )
    c4 = c4[success & finite_positive].copy()
    counts["c4_finite_positive"] = int(len(c4))
    c4["symbol"], c4["map_method"] = C.map_gene_ids(
        c4["gene"], full, base, symbol_universe
    )
    counts["c4_mapped_gtf"] = int(c4["symbol"].notna().sum())
    c4 = c4.dropna(subset=["symbol"])
    c4 = c4[c4["symbol"].isin(symbol_universe)].copy()
    counts["c4_in_nb2d_rows"] = int(len(c4))
    c4 = c4.drop_duplicates("symbol", keep="first").copy()
    counts["c4_unique_symbols"] = int(c4["symbol"].nunique())
    c4["F_C4ML"] = c4["kon"] * c4["koff"] / (c4["kon"] + c4["koff"])
    c4["B_C4ML"] = c4["burst_size"]
    c4["mu_C4ML"] = c4["F_C4ML"] * c4["B_C4ML"]
    return c4, counts


def add_prefix(
    frame: pd.DataFrame, suffix: str, prefix: str = ""
) -> pd.DataFrame:
    """Reset the gene index and suffix the parameter columns."""
    out = frame.reset_index()
    rename = {
        "F": f"{prefix}F_eff_{suffix}",
        "B": f"{prefix}B_eff_{suffix}",
        "B_SI": f"{prefix}B_eff_SI_{suffix}",
        "mu": f"{prefix}mu_{suffix}",
        "b": f"{prefix}b_{suffix}",
    }
    rename["n_cells"] = f"n_cells_{suffix}"
    return out.rename(columns=rename)


def main() -> None:
    start = time.perf_counter()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print("[m6] checking checkpoint alignment ...", flush=True)
    obs_denoise = C.h5ad_obs_names(NASC_DENOISE)
    obs_velocity = C.h5ad_obs_names(NASC_VELO)
    var_denoise = C.h5ad_var_names(NASC_DENOISE)
    var_velocity = C.h5ad_var_names(NASC_VELO)
    if obs_denoise != obs_velocity:
        raise RuntimeError("denoising and velocity obs indices differ")
    if var_denoise != var_velocity:
        raise RuntimeError("denoising and velocity var indices differ")
    symbol_universe = set(var_denoise)
    print(
        f"[m6] cells={len(obs_denoise)} genes={len(var_denoise)} "
        "(same order in both checkpoints)",
        flush=True,
    )

    c4_mask = C.cluster_mask(NASC_VELO, "C4")
    print(f"[m6] C4 cells={int(c4_mask.sum())}", flush=True)
    all_mask = np.ones(len(obs_denoise), dtype=bool)

    print("[m6] loading denoising checkpoint ...", flush=True)
    denoise = C.load_gene_means(
        NASC_DENOISE, {"all": all_mask, "C4": c4_mask}
    )
    print("[m6] loading velocity checkpoint ...", flush=True)
    velocity = C.load_gene_means(
        NASC_VELO, {"all": all_mask, "C4": c4_mask}
    )

    print("[m6] reading GTF mapping ...", flush=True)
    full, base = C.read_gtf_maps(GTF)

    ml, ml_counts = load_ml_pooled(full, base, symbol_universe)
    ml = ml.rename(columns={"symbol": "gene"})
    for key, value in ml_counts.items():
        print(f"[m6] mapping {key}: {value}", flush=True)

    # Sanity: the authors' derived quantities equal their definitions.
    ml_f_check = np.allclose(
        ml["ML_derived_burst_frequency_per_hour"],
        ml["Final_ML_kon"] * ml["Final_ML_koff"]
        / (ml["Final_ML_kon"] + ml["Final_ML_koff"]),
    )
    ml_b_check = np.allclose(
        ml["ML_derived_burst_size"],
        ml["Final_ML_ksyn"] / ml["Final_ML_koff"],
    )
    print(
        f"[m6] ML identity checks: F=kon*koff/(kon+koff) {ml_f_check}; "
        f"B=ksyn/koff {ml_b_check}",
        flush=True,
    )

    per_gene = ml.merge(
        add_prefix(denoise["all"], "denoise_all"),
        on="gene",
        how="inner",
    )
    per_gene = per_gene.merge(
        add_prefix(denoise["C4"], "denoise_C4"), on="gene", how="left"
    )
    per_gene = per_gene.merge(
        add_prefix(velocity["all"], "velocity_all"), on="gene", how="left"
    )
    per_gene = per_gene.merge(
        add_prefix(velocity["C4"], "velocity_C4"), on="gene", how="left"
    )

    c4ml, c4_counts = load_ml_c4(full, base, symbol_universe)
    for key, value in c4_counts.items():
        print(f"[m6] C4 mapping {key}: {value}", flush=True)
    c4_small = c4ml[
        ["symbol", "F_C4ML", "B_C4ML", "mu_C4ML", "kon", "koff", "ksyn"]
    ].rename(
        columns={
            "kon": "kon_C4ML",
            "koff": "koff_C4ML",
            "ksyn": "ksyn_C4ML",
        }
    )
    per_gene = per_gene.merge(
        c4_small, left_on="gene", right_on="symbol", how="left"
    )
    per_gene = per_gene.drop(columns=["symbol"])

    per_gene["F_ML"] = per_gene["ML_derived_burst_frequency_per_hour"]
    per_gene["B_ML"] = per_gene["ML_derived_burst_size"]
    per_gene["mu_ML"] = per_gene["ML_derived_expression_rate_per_hour"]

    # Pre-specified robustness filters.
    detect = per_gene["Fraction_expressing_cells"]
    per_gene["pass_detect_gt_0.01"] = (
        np.isfinite(detect) & (detect > 0.01) & (detect < 1.0)
    )
    kon = per_gene["Final_ML_kon"].to_numpy(dtype=float)
    koff = per_gene["Final_ML_koff"].to_numpy(dtype=float)
    ksyn = per_gene["Final_ML_ksyn"].to_numpy(dtype=float)
    per_gene["pass_fig1_grid"] = (
        np.isfinite(kon) & np.isfinite(koff) & np.isfinite(ksyn)
        & (kon > KON_LO) & (kon < KON_HI)
        & (koff > KOFF_LO) & (koff < KOFF_HI)
        & (ksyn > KSYN_LO) & (ksyn < KSYN_HI)
        & (ksyn / koff >= BS_MIN)
    )
    per_gene["in_C4ML"] = per_gene["F_C4ML"].notna()

    print(
        "[m6] genes in merged table: "
        f"{len(per_gene)}; detect filter {int(per_gene['pass_detect_gt_0.01'].sum())}; "
        f"Fig1 grid {int(per_gene['pass_fig1_grid'].sum())}; "
        f"C4ML {int(per_gene['in_C4ML'].sum())}",
        flush=True,
    )

    rows: list[dict[str, object]] = []
    primary = dict(
        checkpoint="nasc_denoise",
        cell_set="all",
        reference="pooled_4sU_ML",
    )

    # Primary estimands.
    rows.append(C.summary_row(
        per_gene, "F_eff_denoise_all", "F_ML",
        analysis_id="P1_primary_F", comparison="F_eff",
        notes="primary; all estimable mapped genes", **primary,
    ))
    rows.append(C.summary_row(
        per_gene, "B_eff_denoise_all", "B_ML",
        analysis_id="P2_primary_B", comparison="B_eff",
        notes="primary; B_eff=b*sqrt(1+r)", **primary,
    ))
    rows.append(C.summary_row(
        per_gene, "mu_denoise_all", "mu_ML",
        analysis_id="P3_primary_mu", comparison="mu",
        notes="primary; mu=r*b vs ML expression rate", **primary,
    ))
    rows.append(C.summary_row(
        per_gene, "b_denoise_all", "B_ML",
        analysis_id="P4_raw_b", comparison="raw_b",
        notes="labelled sensitivity; raw b is not the primary burst size",
        **primary,
    ))
    rows.append(C.summary_row(
        per_gene, "B_eff_SI_denoise_all", "B_ML",
        analysis_id="P5_B_eff_SI", comparison="B_eff_SI",
        notes="SI literal ksyn_eff/koff_eff=b*sqrt(1+r)*(sqrt(1+r)+1)",
        **primary,
    ))

    # Robustness filters.
    detect_mask = per_gene["pass_detect_gt_0.01"]
    grid_mask = per_gene["pass_fig1_grid"]
    rows.append(C.summary_row(
        per_gene, "F_eff_denoise_all", "F_ML",
        analysis_id="R1_F_detect_0.01", comparison="F_eff",
        gene_filter=detect_mask,
        notes="Fraction_expressing_cells in (0.01, 1.0)", **primary,
    ))
    rows.append(C.summary_row(
        per_gene, "B_eff_denoise_all", "B_ML",
        analysis_id="R2_B_detect_0.01", comparison="B_eff",
        gene_filter=detect_mask,
        notes="Fraction_expressing_cells in (0.01, 1.0)", **primary,
    ))
    rows.append(C.summary_row(
        per_gene, "mu_denoise_all", "mu_ML",
        analysis_id="R3_mu_detect_0.01", comparison="mu",
        gene_filter=detect_mask,
        notes="Fraction_expressing_cells in (0.01, 1.0)", **primary,
    ))
    rows.append(C.summary_row(
        per_gene, "F_eff_denoise_all", "F_ML",
        analysis_id="R4_F_fig1_grid", comparison="F_eff",
        gene_filter=grid_mask,
        notes="Fig.1 grid filter from analysis/fig1/scripts/common.py",
        **primary,
    ))
    rows.append(C.summary_row(
        per_gene, "B_eff_denoise_all", "B_ML",
        analysis_id="R5_B_fig1_grid", comparison="B_eff",
        gene_filter=grid_mask,
        notes="Fig.1 grid filter from analysis/fig1/scripts/common.py",
        **primary,
    ))

    # C4 sensitivity: denoising checkpoint, C4 cells, C4 ML refit.
    c4_meta = dict(
        checkpoint="nasc_denoise",
        cell_set="C4",
        reference="C4_4sU_ML",
    )
    rows.append(C.summary_row(
        per_gene, "F_eff_denoise_C4", "F_C4ML",
        analysis_id="C1_C4_F", comparison="F_eff",
        notes="C4 cells (n=1,336) vs C4 ML refit", **c4_meta,
    ))
    rows.append(C.summary_row(
        per_gene, "B_eff_denoise_C4", "B_C4ML",
        analysis_id="C2_C4_B", comparison="B_eff",
        notes="C4 cells (n=1,336) vs C4 ML refit", **c4_meta,
    ))
    rows.append(C.summary_row(
        per_gene, "mu_denoise_C4", "mu_C4ML",
        analysis_id="C3_C4_mu", comparison="mu",
        notes="C4 cells (n=1,336) vs C4 ML refit", **c4_meta,
    ))
    rows.append(C.summary_row(
        per_gene, "b_denoise_C4", "B_C4ML",
        analysis_id="C4_C4_raw_b", comparison="raw_b",
        notes="C4 cells; raw b sensitivity", **c4_meta,
    ))
    rows.append(C.summary_row(
        per_gene, "B_eff_SI_denoise_C4", "B_C4ML",
        analysis_id="C5_C4_B_SI", comparison="B_eff_SI",
        notes="C4 cells; SI literal B sensitivity", **c4_meta,
    ))

    # Velocity checkpoint sensitivity.
    vel_meta = dict(
        checkpoint="nasc_velocity",
        cell_set="all",
        reference="pooled_4sU_ML",
    )
    rows.append(C.summary_row(
        per_gene, "F_eff_velocity_all", "F_ML",
        analysis_id="velocity_F", comparison="F_eff",
        notes="velocity checkpoint, own r/b, all cells", **vel_meta,
    ))
    rows.append(C.summary_row(
        per_gene, "B_eff_velocity_all", "B_ML",
        analysis_id="velocity_B", comparison="B_eff",
        notes="velocity checkpoint, own r/b, all cells", **vel_meta,
    ))
    rows.append(C.summary_row(
        per_gene, "mu_velocity_all", "mu_ML",
        analysis_id="velocity_mu", comparison="mu",
        notes="velocity checkpoint, own r/b, all cells", **vel_meta,
    ))
    rows.append(C.summary_row(
        per_gene, "F_eff_velocity_C4", "F_C4ML",
        analysis_id="velocity_C4_F", comparison="F_eff",
        checkpoint="nasc_velocity", cell_set="C4",
        reference="C4_4sU_ML",
        notes="velocity checkpoint, own r/b, C4 cells",
    ))
    rows.append(C.summary_row(
        per_gene, "B_eff_velocity_C4", "B_C4ML",
        analysis_id="velocity_C4_B", comparison="B_eff",
        checkpoint="nasc_velocity", cell_set="C4",
        reference="C4_4sU_ML",
        notes="velocity checkpoint, own r/b, C4 cells",
    ))
    rows.append(C.summary_row(
        per_gene, "B_eff_SI_velocity_all", "B_ML",
        analysis_id="velocity_B_SI", comparison="B_eff_SI",
        checkpoint="nasc_velocity", cell_set="all",
        reference="pooled_4sU_ML",
        notes="velocity checkpoint; SI literal B sensitivity",
    ))
    rows.append(C.summary_row(
        per_gene, "B_eff_SI_velocity_C4", "B_C4ML",
        analysis_id="V7_velocity_C4_B_SI", comparison="B_eff_SI",
        checkpoint="nasc_velocity", cell_set="C4",
        reference="C4_4sU_ML",
        notes="velocity checkpoint, C4 cells; SI literal B sensitivity",
    ))

    # Mean-axis sanity row.
    rows.append(C.summary_row(
        per_gene, "mu_denoise_all", "Average_expression",
        analysis_id="S1_mu_vs_observed_mean", comparison="mu_sanity",
        checkpoint="nasc_denoise", cell_set="all",
        reference="observed_mean_expression",
        notes="sanity only; not a burst-parameter validation",
    ))

    # Expression-confound checks (primary checkpoint, all cells).
    rows.append(C.partial_summary_row(
        per_gene, "F_eff_denoise_all", "F_ML", "Average_expression",
        analysis_id="PC1_partial_F_avg_expr", comparison="F_eff",
        checkpoint="nasc_denoise", cell_set="all",
        reference="pooled_4sU_ML",
        notes="partial Spearman controlling log1p(Average_expression)",
    ))
    rows.append(C.partial_summary_row(
        per_gene, "B_eff_denoise_all", "B_ML", "Average_expression",
        analysis_id="PC2_partial_B_avg_expr", comparison="B_eff",
        checkpoint="nasc_denoise", cell_set="all",
        reference="pooled_4sU_ML",
        notes="partial Spearman controlling log1p(Average_expression)",
    ))
    rows.append(C.partial_summary_row(
        per_gene, "F_eff_denoise_all", "F_ML", "mu_denoise_all",
        analysis_id="PC3_partial_F_nb2d_mu", comparison="F_eff",
        checkpoint="nasc_denoise", cell_set="all",
        reference="pooled_4sU_ML",
        notes="partial Spearman controlling log1p(NB2D mu)",
    ))
    rows.append(C.partial_summary_row(
        per_gene, "B_eff_denoise_all", "B_ML", "mu_denoise_all",
        analysis_id="PC4_partial_B_nb2d_mu", comparison="B_eff",
        checkpoint="nasc_denoise", cell_set="all",
        reference="pooled_4sU_ML",
        notes="partial Spearman controlling log1p(NB2D mu)",
    ))
    rows.append(C.partial_summary_row(
        per_gene, "B_eff_SI_denoise_all", "B_ML", "Average_expression",
        analysis_id="PC5_partial_B_SI_avg_expr", comparison="B_eff_SI",
        checkpoint="nasc_denoise", cell_set="all",
        reference="pooled_4sU_ML",
        notes="B-definition robustness; controlling log1p(Average_expression)",
    ))
    rows.append(C.partial_summary_row(
        per_gene, "b_denoise_all", "B_ML", "Average_expression",
        analysis_id="PC6_partial_raw_b_avg_expr", comparison="raw_b",
        checkpoint="nasc_denoise", cell_set="all",
        reference="pooled_4sU_ML",
        notes="B-definition robustness; controlling log1p(Average_expression)",
    ))
    rows.append(C.partial_summary_row(
        per_gene, "B_eff_velocity_all", "B_ML", "Average_expression",
        analysis_id="PC7_partial_velocity_B_avg_expr", comparison="B_eff",
        checkpoint="nasc_velocity", cell_set="all",
        reference="pooled_4sU_ML",
        notes="velocity checkpoint; controlling log1p(Average_expression)",
    ))
    rows.append(C.partial_summary_row(
        per_gene, "b_velocity_all", "B_ML", "Average_expression",
        analysis_id="PC8_partial_velocity_raw_b_avg_expr", comparison="raw_b",
        checkpoint="nasc_velocity", cell_set="all",
        reference="pooled_4sU_ML",
        notes="velocity checkpoint; controlling log1p(Average_expression)",
    ))

    summary = pd.DataFrame(rows)

    bins = pd.concat(
        [
            C.expression_bins(
                per_gene, "F_eff_denoise_all", "F_ML",
                "Average_expression", "F_eff_primary",
            ),
            C.expression_bins(
                per_gene, "B_eff_denoise_all", "B_ML",
                "Average_expression", "B_eff_primary",
            ),
        ],
        ignore_index=True,
    )

    per_gene_columns = [
        "gene", "Gene_ID", "map_method",
        "F_ML", "B_ML", "mu_ML", "Average_expression",
        "Fraction_expressing_cells",
        "Final_ML_kon", "Final_ML_koff", "Final_ML_ksyn",
        "F_eff_denoise_all", "B_eff_denoise_all",
        "B_eff_SI_denoise_all", "b_denoise_all", "mu_denoise_all",
        "n_cells_denoise_all",
        "F_eff_denoise_C4", "B_eff_denoise_C4",
        "B_eff_SI_denoise_C4", "b_denoise_C4", "mu_denoise_C4",
        "n_cells_denoise_C4",
        "F_eff_velocity_all", "B_eff_velocity_all",
        "B_eff_SI_velocity_all", "b_velocity_all", "mu_velocity_all",
        "n_cells_velocity_all",
        "F_eff_velocity_C4", "B_eff_velocity_C4",
        "B_eff_SI_velocity_C4", "b_velocity_C4", "mu_velocity_C4",
        "n_cells_velocity_C4",
        "F_C4ML", "B_C4ML", "mu_C4ML",
        "pass_detect_gt_0.01", "pass_fig1_grid", "in_C4ML",
    ]
    per_gene = per_gene.rename(columns={"Gene_ID": "ml_gene_id"})
    per_gene_columns[1] = "ml_gene_id"
    missing = [column for column in per_gene_columns
               if column not in per_gene.columns]
    if missing:
        raise RuntimeError(f"missing per-gene columns: {missing}")
    per_gene[per_gene_columns].sort_values("gene").to_csv(
        TABLE_DIR / "burst_agreement_4su.csv",
        index=False,
        float_format="%.10g",
    )
    summary.to_csv(
        TABLE_DIR / "burst_agreement_summary.csv",
        index=False,
        float_format="%.12g",
    )
    bins.to_csv(
        TABLE_DIR / "burst_agreement_expression_bins.csv",
        index=False,
        float_format="%.10g",
    )

    display = summary[
        ["analysis_id", "n_genes", "spearman_rho", "ci_lo", "ci_hi",
         "p_value_text"]
    ]
    with pd.option_context(
        "display.width", 220, "display.max_rows", 100,
        "display.float_format", lambda value: f"{value:.5g}",
    ):
        print(display.to_string(index=False), flush=True)

    elapsed = time.perf_counter() - start
    print(f"\n[m6] wrote tables to {TABLE_DIR}", flush=True)
    print(f"[m6] runtime {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    main()
