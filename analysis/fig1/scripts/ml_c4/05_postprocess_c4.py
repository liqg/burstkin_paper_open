"""Prepare inputs for, and post-process, the authors' C4 ML rerun.

C4 is the canonical Fig. 3 cluster (``obs['cluster8'] == 'C4'``, 1,336 cells)
that replaces the reference cycling C3 in the Fig. 1 f/g comparison.  Outputs are
written to ``results/work_ml_c4``; the frozen C3 tables in ``results/tables``
are not touched.

Usage
-----
python 05_postprocess_c4.py prepare   # after the lookup finishes
python 05_postprocess_c4.py merge     # after run_ml_incremental.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FIG1 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FIG1 / "scripts"))
import common as C  # noqa: E402

WORK_ML = FIG1 / "results/work_ml_c4"
LOOKUP_OK = ("Lookup_successful__if_false_then_ML_is_likely_to_produce_"
             "nonsense_output")
ML_COLS = ["kon", "koff", "ksyn"]


def prepare():
    lk = pd.read_csv(WORK_ML / "c4_lookup.tsv", sep="\t", index_col=0)
    C.log(f"Lookup rows: {len(lk)}")
    finite = (
        np.isfinite(lk[ML_COLS]).all(axis=1) & (lk[ML_COLS] > 0).all(axis=1)
        & np.isfinite(lk["burstsize"]) & (lk["burstsize"] > 0)
    )
    sel = lk.loc[finite, ML_COLS].copy()
    C.log(f"Finite lookup estimates: {len(sel)}")
    sel.to_csv(WORK_ML / "c4_ml_guesses.tsv", sep="\t")

    inp = pd.read_csv(WORK_ML / "c4_ml_input.csv", index_col=0)
    sub = inp.loc[sel.index]
    C.log(f"ML input shape: {sub.shape}")
    sub.to_csv(WORK_ML / "c4_ml_input_final.csv")
    (WORK_ML / "c4_ml_genes.txt").write_text("\n".join(sel.index) + "\n")


def pooled_estimable():
    x = pd.read_excel(C.POOLED_XLSX).set_index("Gene_ID")
    ok = (
        x["ML_no_error"].astype(bool)
        & x[LOOKUP_OK].astype(bool)
        & np.isfinite(x[["Final_ML_kon", "Final_ML_koff", "Final_ML_ksyn"]]).all(1)
        & (x[["Final_ML_kon", "Final_ML_koff", "Final_ML_ksyn"]] > 0).all(1)
        & np.isfinite(x["ML_derived_burst_frequency_per_hour"])
        & (x["ML_derived_burst_frequency_per_hour"] > 0)
        & np.isfinite(x["ML_derived_burst_size"])
        & (x["ML_derived_burst_size"] > 0)
    )
    x = x.loc[ok].copy()
    # same degenerate-point cleaning as the old figure
    x = x[(x["Final_ML_kon"] != 0.2) & (x["Final_ML_ksyn"] > 1.01)]
    x["bf_fu"] = (x["Final_ML_kon"] * x["Final_ML_koff"]
                  / (x["Final_ML_kon"] + x["Final_ML_koff"]))
    x["bs_fu"] = x["Final_ML_ksyn"] / x["Final_ML_koff"]
    return x


def merge():
    pooled = pooled_estimable()
    ml = pd.read_csv(WORK_ML / "c4_ml.csv", index_col=0)
    n_out = len(ml)
    success = ml["success"].astype(bool)
    finite_pos = (
        np.isfinite(ml[ML_COLS]).all(axis=1) & (ml[ML_COLS] > 0).all(axis=1)
    )
    n_success = int(success.sum())
    n_timeout = int((ml["message"].astype(str).str.contains("timeout")).sum())
    n_bad = int((~success | ~finite_pos).sum())
    ml = ml.loc[success & finite_pos].copy()

    guesses = pd.read_csv(WORK_ML / "c4_ml_guesses.tsv", sep="\t")
    guesses = guesses.reindex(ml.index)
    pinned = np.zeros(len(ml), dtype=bool)
    for p in ML_COLS:
        g = guesses[p].to_numpy()
        v = ml[p].to_numpy()
        pinned |= (v <= g / 100.0 * 1.01) | (v >= g * 100.0 / 1.01)
    ml["pinned_bound"] = pinned
    ml["bf_c4"] = ml["kon"] * ml["koff"] / (ml["kon"] + ml["koff"])
    ml["bs_c4"] = ml["ksyn"] / ml["koff"]
    ml = ml[np.isfinite(ml["bf_c4"]) & (ml["bf_c4"] > 0)
            & np.isfinite(ml["bs_c4"]) & (ml["bs_c4"] > 0)]

    full, base = C.read_gencode_symbols()

    def sym(gid):
        return full.get(str(gid)) or base.get(str(gid).split(".")[0])

    # ---- accept rule identical to the Fig. 1 e/f panel ----
    ok_fu = C.est_ok(pooled["Final_ML_kon"], pooled["Final_ML_koff"],
                     pooled["Final_ML_ksyn"])
    ok_c4 = C.est_ok(ml["kon"], ml["koff"], ml["ksyn"])
    pooled = pooled.loc[ok_fu].copy()
    ml = ml.loc[ok_c4].copy()

    pooled["gene"] = [sym(g) for g in pooled.index]
    ml["gene"] = [sym(g) for g in ml.index]
    pooled = pooled[pooled["gene"].notna()]
    ml = ml[ml["gene"].notna()]

    am = pooled[["gene", "Final_ML_kon", "Final_ML_koff", "Final_ML_ksyn",
                 "bf_fu", "bs_fu"]].join(
        ml[["kon", "koff", "ksyn", "bf_c4", "bs_c4", "pinned_bound"]],
        how="inner")
    am = am.reset_index().rename(columns={"index": "gene_id"})

    de = pd.read_csv(WORK_ML / "c4_de.csv", usecols=["gene", "de"])
    am = am.merge(de, on="gene", how="left")
    am["de"] = am["de"].fillna(False).astype(bool)
    am = am[np.isfinite(am["bf_fu"]) & (am["bf_fu"] > 0)
            & np.isfinite(am["bf_c4"]) & (am["bf_c4"] > 0)
            & np.isfinite(am["bs_fu"]) & (am["bs_fu"] > 0)
            & np.isfinite(am["bs_c4"]) & (am["bs_c4"] > 0)]
    am = am.drop_duplicates("gene")
    am["hl"] = am["gene"].isin(["Mki67", "Snapc3"])
    am["c4red"] = am["de"]
    am.to_csv(WORK_ML / "ml_comparison.csv", index=False)

    def summary(xcol, ycol, label):
        d = am[[xcol, ycol]].dropna()
        d = d[(d[xcol] > 0) & (d[ycol] > 0)]
        p_g = stats.wilcoxon(d[ycol], d[xcol], alternative="greater").pvalue
        return {
            "comparison": label,
            "n": int(len(d)),
            "median_pooled": float(d[xcol].median()),
            "median_cluster": float(d[ycol].median()),
            "median_ratio_cluster_over_pooled": float((d[ycol] / d[xcol]).median()),
            "fraction_above_diagonal": float((d[ycol] > d[xcol]).mean()),
            "wilcoxon_one_sided_greater_p": float(p_g),
            "spearman_rho": float(stats.spearmanr(d[xcol], d[ycol])[0]),
        }

    rows = [summary("bf_fu", "bf_c4", "burst frequency"),
            summary("bs_fu", "bs_c4", "burst size")]
    summ = pd.DataFrame(rows)
    summ.to_csv(WORK_ML / "ml_comparison_summary.csv", index=False)

    stats_rows = [
        {"metric": "ml_entered", "value": int(len(
            (WORK_ML / "c4_ml_genes.txt").read_text().split()))},
        {"metric": "ml_output_rows", "value": n_out},
        {"metric": "ml_success", "value": n_success},
        {"metric": "ml_timeout", "value": n_timeout},
        {"metric": "ml_failed_or_nonfinite", "value": n_bad},
        {"metric": "ml_accepted_finite_positive", "value": int(len(ml))},
        {"metric": "ml_accepted_pinned_bound", "value": int(ml["pinned_bound"].sum())},
        {"metric": "comparison_genes", "value": int(len(am))},
        {"metric": "comparison_c4_enriched", "value": int(am["c4red"].sum())},
        {"metric": "comparison_hl", "value": int(am["hl"].sum())},
    ]
    pd.DataFrame(stats_rows).to_csv(WORK_ML / "ml_run_stats.csv", index=False)
    C.log(pd.DataFrame(stats_rows).to_string(index=False))
    C.log(summ.to_string(index=False))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "merge"
    if mode == "prepare":
        prepare()
    elif mode == "merge":
        merge()
    else:
        raise SystemExit(f"unknown mode {mode}")
