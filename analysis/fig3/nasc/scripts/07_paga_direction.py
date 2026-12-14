#!/usr/bin/env python3
"""PAGA-edge x velocity-direction analysis for the NASC-seq2 Fig. 3 object.

Reads the canonical ``results/nasc_velo.h5ad`` (read-only, backed) and runs
``scanpy.tl.paga`` on ``cluster8``.  The existing exact30 neighbourhood stored
in ``uns['neighbors']`` / ``obsp['connectivities']`` / ``obsp['distances']`` is
used as-is; no graph is rebuilt and no velocity is retrained.  Note that
scanpy's PAGA v1.2 consumes ``obsp['distances']`` (the unweighted exact30 KNN
edge set) by design, not the weighted connectivities values.

Each PAGA edge is then oriented with the BurstKin velocity enrichment matrix
E (rows = source cluster, columns = target cluster):

    E_ab = E[a, b], E_ba = E[b, a]
    diff  = |E_ab - E_ba|
    directed (primary ΔE rule) iff diff > 0.1

    Ratio and D = log2(E_ab / E_ba) are retained as diagnostics and as the
    previous D-rule sensitivity, but they are not used for the primary call:
    a ratio can be inflated by a small denominator even when the absolute
    enrichment gap is negligible.

C6 (59 cells) and C7 (41 cells) are excluded from edge enumeration: they are
too small for edge-level statistics.  PAGA is still computed on all eight
groups so that the pairwise connectivity of the remaining clusters keeps its
original normalisation; only pairs involving C6/C7 are dropped.

The current A rule (ratio >= 1.3, max(E) >= 1.0, min(E) > 0) is recorded as a
sensitivity column.  There is no curated edge truth in this analysis; we only
record directedness, the velocity-preferred orientation, and agreement with
the current Fig. 3 KEY_EDGES.

Outputs (all new files; existing Fig. 3 results are not modified):
    tables/paga_connectivity_cluster8.csv   (full 8x8, provenance)
    tables/paga_connectivity_c0c5.csv       (C0-C5 square, delivered)
    tables/paga_edges_direction_t0.05.csv
    tables/paga_edges_direction_t0.1.csv
    tables/paga_direction_summary.csv
    logs/paga_direction.log
"""
from __future__ import annotations

import ast
import time
import traceback
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
TABLES_IN = RESULTS / "tables"
TABLES_OUT = PROJECT / "tables"
LOGS = PROJECT / "logs"
OBJECT = RESULTS / "nasc_velo.h5ad"
FIG_SCRIPT = PROJECT / "scripts/05_figures.py"
ENRICH_CSV = TABLES_IN / "enrichment_burstkin.csv"
MATRIX_CSV = TABLES_IN / "transition_matrix_burstkin.csv"
KEY_CSV = TABLES_IN / "key_edges_burstkin.csv"
LOG_PATH = LOGS / "paga_direction.log"

CLUSTERS = [f"C{i}" for i in range(8)]
# C6 / C7 hold only 59 / 41 cells; edge-level statistics are not meaningful.
EXCLUDED_CLUSTERS = ["C6", "C7"]
EDGE_CLUSTERS = [c for c in CLUSTERS if c not in EXCLUDED_CLUSTERS]
THRESHOLDS = [0.05, 0.10]
DIRECTED_RATIO = 1.1
DIRECTED_DIFF = 0.1
A_RATIO = 1.3
A_MAX_E = 1.0

_LOGFH = None


def log(msg: str = "") -> None:
    """Print to stdout and append to the run log."""
    print(msg, flush=True)
    if _LOGFH is not None:
        _LOGFH.write(msg + "\n")
        _LOGFH.flush()


def open_log() -> None:
    global _LOGFH
    LOGS.mkdir(parents=True, exist_ok=True)
    _LOGFH = open(LOG_PATH, "w", encoding="utf-8")


def close_log() -> None:
    global _LOGFH
    if _LOGFH is not None:
        _LOGFH.close()
        _LOGFH = None


def load_key_edges():
    """Parse the KEY_EDGES literal from the current figure script."""
    tree = ast.parse(FIG_SCRIPT.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "KEY_EDGES":
                edges = [tuple(x) for x in ast.literal_eval(node.value)]
                return [(str(a), str(b), str(role)) for a, b, role in edges]
    raise RuntimeError(f"KEY_EDGES not found in {FIG_SCRIPT}")


def unordered_pair(a: str, b: str) -> tuple[str, str]:
    """Canonical unordered pair in CLUSTERS order (a < b)."""
    ia, ib = CLUSTERS.index(a), CLUSTERS.index(b)
    return (a, b) if ia < ib else (b, a)


def direction_clusters(direction: str, a: str, b: str) -> str:
    """Convert a->b / b->a / undirected into cluster names."""
    if direction == "a->b":
        return f"{a}->{b}"
    if direction == "b->a":
        return f"{b}->{a}"
    return "undirected"


def main() -> None:
    t0 = time.time()
    open_log()
    log("=" * 78)
    log("PAGA-edge x velocity-direction analysis (NASC-seq2 Fig. 3)")
    log("=" * 78)
    log(f"scanpy {version('scanpy')}, anndata {version('anndata')}")
    log(f"object: {OBJECT}")
    log(f"E matrix: {ENRICH_CSV}")
    log(f"transition matrix: {MATRIX_CSV}")
    log(f"KEY_EDGES source: {FIG_SCRIPT}")
    log(f"Primary ΔE rule: diff = |E_ab - E_ba| > {DIRECTED_DIFF}")
    log(f"D rule (sensitivity): ratio > {DIRECTED_RATIO}, "
        f"diff > {DIRECTED_DIFF}, min(E) > 0")
    log(f"A rule (sensitivity): ratio >= {A_RATIO}, max(E) >= {A_MAX_E}, "
        "min(E) > 0")
    log("")

    # ---- Canonical object and existing graph -----------------------------
    adata = ad.read_h5ad(OBJECT, backed="r")
    log(f"object shape: {adata.n_obs} cells x {adata.n_vars} genes")
    if "cluster8" not in adata.obs:
        raise RuntimeError("cluster8 not found in obs")
    categories = [str(c) for c in adata.obs["cluster8"].cat.categories]
    if categories != CLUSTERS:
        raise RuntimeError(f"unexpected cluster8 categories: {categories}")
    sizes = (
        adata.obs["cluster8"].value_counts()
        .reindex(CLUSTERS)
        .astype(np.int64)
        .to_numpy()
    )
    log(f"cluster8 categories: {categories}")
    log(f"cluster sizes: {dict(zip(CLUSTERS, sizes.tolist()))} "
        f"(total {int(sizes.sum())})")

    nb = adata.uns["neighbors"]
    conn_key = nb.get("connectivities_key", "connectivities")
    dist_key = nb.get("distances_key", "distances")
    log(f"neighbors params: {nb.get('params')}")
    log(f"graph keys: connectivities={conn_key!r} "
        f"({adata.obsp[conn_key].shape}, nnz={adata.obsp[conn_key].nnz}), "
        f"distances={dist_key!r} "
        f"({adata.obsp[dist_key].shape}, nnz={adata.obsp[dist_key].nnz})")
    log("PAGA v1.2 uses obsp['distances'] (the unweighted exact30 KNN edge "
        "set) from the stored graph; no graph is rebuilt.")

    # ---- PAGA ------------------------------------------------------------
    sc.tl.paga(adata, groups="cluster8", model="v1.2")
    paga_sparse = adata.uns["paga"]["connectivities"]
    conn = np.asarray(
        paga_sparse.toarray() if hasattr(paga_sparse, "toarray")
        else paga_sparse,
        dtype=np.float64,
    )
    if conn.shape != (len(CLUSTERS), len(CLUSTERS)):
        raise RuntimeError(f"unexpected PAGA matrix shape: {conn.shape}")
    asym = float(np.abs(conn - conn.T).max())
    log(f"PAGA connectivity: {conn.shape}, symmetric max|diff|={asym:.3e}")
    if asym > 1e-12:
        raise RuntimeError("PAGA connectivity matrix is not symmetric")
    if list(adata.uns["cluster8_sizes"]) != sizes.tolist():
        raise RuntimeError("PAGA cluster sizes disagree with obs['cluster8']")
    log("PAGA connectivity matrix (rows/cols = cluster8, C0..C7):")
    conn_df = pd.DataFrame(conn, index=CLUSTERS, columns=CLUSTERS)
    log(conn_df.round(6).to_string())
    TABLES_OUT.mkdir(parents=True, exist_ok=True)
    conn_df.to_csv(TABLES_OUT / "paga_connectivity_cluster8.csv",
                   float_format="%.10g")
    conn_df.loc[EDGE_CLUSTERS, EDGE_CLUSTERS].to_csv(
        TABLES_OUT / "paga_connectivity_c0c5.csv", float_format="%.10g")
    log(f"edge enumeration restricted to {EDGE_CLUSTERS} "
        f"(excluded: {EXCLUDED_CLUSTERS})")

    # ---- Velocity enrichment matrix -------------------------------------
    M = pd.read_csv(MATRIX_CSV, index_col=0).reindex(
        index=CLUSTERS, columns=CLUSTERS)
    M_values = M.to_numpy(dtype=np.float64)
    frac = sizes.astype(np.float64) / sizes.sum()
    E_recalc = np.divide(M_values, frac[None, :],
                         out=np.zeros_like(M_values),
                         where=frac[None, :] > 0)
    if ENRICH_CSV.exists():
        E_df = pd.read_csv(ENRICH_CSV, index_col=0).reindex(
            index=CLUSTERS, columns=CLUSTERS)
        E = E_df.to_numpy(dtype=np.float64)
        log(f"loaded enrichment table: {ENRICH_CSV}")
        log(f"E vs M/cluster_fraction max|diff| = "
            f"{np.abs(E - E_recalc).max():.3e}")
        if not np.allclose(E, E_recalc, atol=1e-10, rtol=0):
            raise RuntimeError("enrichment table disagrees with M/fraction")
    else:
        E = E_recalc
        log("enrichment table absent; recomputed E = M / cluster_fraction")
        pd.DataFrame(E, index=CLUSTERS, columns=CLUSTERS).to_csv(
            TABLES_OUT / "enrichment_recomputed_from_matrix.csv",
            float_format="%.10g")
    if not np.isfinite(E).all():
        raise RuntimeError("non-finite values in the enrichment matrix")

    # ---- Current KEY_EDGES ----------------------------------------------
    key_edges = load_key_edges()
    key_non_self = [(a, b, r) for a, b, r in key_edges if a != b]
    key_orientation: dict[tuple[str, str], str] = {}
    key_roles: dict[tuple[str, str], list[str]] = {}
    for a, b, role in key_non_self:
        pair = unordered_pair(a, b)
        key_roles.setdefault(pair, []).append(role)
        if role == "key":
            key_orientation[pair] = f"{a}->{b}"
    log("")
    log(f"KEY_EDGES from 05_figures.py: {len(key_edges)} total, "
        f"{len(key_non_self)} non-self")
    for a, b, role in key_edges:
        if a != b:
            log(f"  {a}->{b:2s} role={role}")
    expected_key_pairs = {unordered_pair("C0", "C3"), unordered_pair("C0", "C1"),
                          unordered_pair("C3", "C1"), unordered_pair("C5", "C2")}
    if set(key_orientation) != expected_key_pairs:
        raise RuntimeError(
            f"unexpected key-role pairs: {sorted(key_orientation)}")

    # Cross-check the A rule against the frozen key-edge table.
    key_df = pd.read_csv(KEY_CSV)
    key_df = key_df.set_index("edge")
    current_A = {}
    for pair, orientation in key_orientation.items():
        if orientation not in key_df.index:
            raise RuntimeError(f"{orientation} missing from {KEY_CSV}")
        row = key_df.loc[orientation]
        current_A[pair] = bool(row["directed"])
        src, dst = orientation.split("->")
        i, j = CLUSTERS.index(src), CLUSTERS.index(dst)
        if not np.isclose(float(row["E_ab"]), E[i, j], atol=1e-10, rtol=0):
            raise RuntimeError(f"E_ab mismatch for {orientation}")
        if not np.isclose(float(row["E_ba"]), E[j, i], atol=1e-10, rtol=0):
            raise RuntimeError(f"E_ba mismatch for {orientation}")
    log("key-edge E values match results/tables/enrichment_burstkin.csv")

    # ---- Per-edge orientation -------------------------------------------
    def orient_pair(i: int, j: int) -> dict:
        a, b = CLUSTERS[i], CLUSTERS[j]
        e_ab, e_ba = float(E[i, j]), float(E[j, i])
        hi, lo = max(e_ab, e_ba), min(e_ab, e_ba)
        ratio = float(hi / lo) if lo > 0 else float("inf")
        diff = abs(e_ab - e_ba)
        if e_ba > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                d_value = float(np.log2(e_ab / e_ba))
        elif e_ab > 0:
            d_value = float("inf")
        else:
            d_value = float("nan")
        if e_ab > e_ba:
            preferred = "a->b"
        elif e_ba > e_ab:
            preferred = "b->a"
        else:
            preferred = "undirected"
        pass_ratio = bool(lo > 0 and ratio > DIRECTED_RATIO)
        pass_diff = bool(diff > DIRECTED_DIFF)
        pass_min = bool(lo > 0)
        directed_d = bool(pass_ratio and pass_diff and pass_min)
        direction_d = preferred if directed_d else "undirected"
        # Primary call: absolute enrichment gap only.  No ratio threshold,
        # so a tiny denominator cannot create a call on its own.
        directed_diff = pass_diff
        direction_diff = preferred if directed_diff else "undirected"
        directed_a = bool(lo > 0 and ratio >= A_RATIO and hi >= A_MAX_E)
        direction_a = preferred if directed_a else "undirected"

        pair = (a, b)
        in_key = pair in key_orientation
        key_or = key_orientation.get(pair, "")
        if not in_key:
            key_match = ""
        elif not directed_d:
            key_match = "undirected"
        elif direction_clusters(direction_d, a, b) == key_or:
            key_match = "match"
        else:
            key_match = "reverse"
        if not in_key:
            key_match_diff = ""
        elif not directed_diff:
            key_match_diff = "undirected"
        elif direction_clusters(direction_diff, a, b) == key_or:
            key_match_diff = "match"
        else:
            key_match_diff = "reverse"

        return {
            "cluster_a": a,
            "cluster_b": b,
            "pair": f"{a}-{b}",
            "E_ab": e_ab,
            "E_ba": e_ba,
            "ratio": ratio,
            "diff": diff,
            "D": d_value,
            "min_E": lo,
            "max_E": hi,
            "preferred_direction": preferred,
            "preferred_direction_clusters": direction_clusters(
                preferred, a, b),
            "pass_ratio_D": pass_ratio,
            "pass_diff_D": pass_diff,
            "pass_min_D": pass_min,
            "directed_diff": directed_diff,
            "direction_diff": direction_diff,
            "direction_diff_clusters": direction_clusters(
                direction_diff, a, b),
            "direction_matches_key_diff": key_match_diff,
            "new_directed_diff": bool(directed_diff and not in_key),
            # Previous ratio/D rule, kept as a sensitivity analysis.
            "directed_D": directed_d,
            "direction": direction_d,
            "direction_clusters": direction_clusters(direction_d, a, b),
            "directed_A": directed_a,
            "direction_A": direction_a,
            "direction_A_clusters": direction_clusters(direction_a, a, b),
            "in_key_edges": in_key,
            "key_roles": ";".join(key_roles.get(pair, [])),
            "key_orientation": key_or,
            "direction_matches_key": key_match,
            "new_directed_D": bool(directed_d and not in_key),
        }

    pair_store: dict[float, pd.DataFrame] = {}
    edge_idx = [(CLUSTERS.index(a), CLUSTERS.index(b))
                for a, b in combinations(EDGE_CLUSTERS, 2)]
    for threshold in THRESHOLDS:
        rows = []
        for i, j in edge_idx:
            w = float(conn[i, j])
            if w >= threshold:
                rec = orient_pair(i, j)
                rec["paga_connectivity"] = w
                rec["threshold"] = threshold
                rows.append(rec)
        df = pd.DataFrame(rows)
        first_cols = ["threshold", "pair", "cluster_a", "cluster_b",
                      "paga_connectivity"]
        df = df[first_cols + [c for c in df.columns if c not in first_cols]]
        df = df.sort_values(["paga_connectivity", "cluster_a", "cluster_b"],
                            ascending=[False, True, True]).reset_index(drop=True)
        pair_store[threshold] = df
        name = f"paga_edges_direction_t{threshold:g}.csv"
        df.to_csv(TABLES_OUT / name, index=False, float_format="%.10g",
                  na_rep="nan")
        log("")
        log(f"--- threshold {threshold:g}: {len(df)} PAGA edges "
            f"({name}) ---")
        cols = ["pair", "paga_connectivity", "E_ab", "E_ba", "diff",
                "direction_diff_clusters", "directed_diff",
                "ratio", "D", "direction_clusters", "directed_D",
                "directed_A", "in_key_edges", "direction_matches_key"]
        log(df[cols].to_string(
            index=False,
            formatters={
                "paga_connectivity": lambda v: f"{v:.4f}",
                "E_ab": lambda v: f"{v:.4f}",
                "E_ba": lambda v: f"{v:.4f}",
                "ratio": lambda v: f"{v:.3f}",
                "diff": lambda v: f"{v:.4f}",
                "D": lambda v: f"{v:.3f}",
            },
        ))

    # ---- Summary ---------------------------------------------------------
    summary_rows = []
    for threshold in THRESHOLDS:
        df = pair_store[threshold]
        directed = df[df["directed_diff"]]
        undirected = df[~df["directed_diff"]]
        directed_D = df[df["directed_D"]]
        undirected_D = df[~df["directed_D"]]
        recovered = df[df["in_key_edges"]]
        recovered_pairs = set(recovered["pair"])
        missing = [p for p in sorted(expected_key_pairs)
                   if f"{p[0]}-{p[1]}" not in recovered_pairs]
        matched = int((recovered["direction_matches_key_diff"] == "match").sum())
        reversed_ = int(
            (recovered["direction_matches_key_diff"] == "reverse").sum())
        undir_key = int(
            (recovered["direction_matches_key_diff"] == "undirected").sum())
        matched_D = int(
            (recovered["direction_matches_key"] == "match").sum())
        reversed_D = int(
            (recovered["direction_matches_key"] == "reverse").sum())
        undir_key_D = int(
            (recovered["direction_matches_key"] == "undirected").sum())
        key_detail = []
        for _, row in recovered.sort_values("pair").iterrows():
            key_detail.append(
                f"{row['key_orientation']}:{row['direction_matches_key_diff']}")
        out_degree = {
            c: int((directed["direction_diff_clusters"].str.startswith(
                f"{c}->")).sum()) for c in EDGE_CLUSTERS
        }
        out_degree_D = {
            c: int((directed_D["direction_clusters"].str.startswith(
                f"{c}->")).sum()) for c in EDGE_CLUSTERS
        }
        new_dir = directed[directed["new_directed_diff"]]
        new_dir_D = directed_D[directed_D["new_directed_D"]]
        summary_rows.append({
            "threshold": threshold,
            "n_paga_edges": int(len(df)),
            "n_directed_diff": int(len(directed)),
            "n_undirected_diff": int(len(undirected)),
            "n_directed_forward_diff": int(
                (directed["direction_diff"] == "a->b").sum()),
            "n_directed_reverse_diff": int(
                (directed["direction_diff"] == "b->a").sum()),
            "directed_edges_diff": ";".join(
                directed["direction_diff_clusters"]),
            "directed_out_by_cluster_diff": ";".join(
                f"{c}:{out_degree[c]}" for c in EDGE_CLUSTERS),
            "n_directed_D": int(len(directed_D)),
            "n_undirected_D": int(len(undirected_D)),
            "n_directed_forward_D": int(
                (directed_D["direction"] == "a->b").sum()),
            "n_directed_reverse_D": int(
                (directed_D["direction"] == "b->a").sum()),
            "directed_edges": ";".join(directed_D["direction_clusters"]),
            "directed_out_by_cluster": ";".join(
                f"{c}:{out_degree_D[c]}" for c in EDGE_CLUSTERS),
            "n_directed_A": int(df["directed_A"].sum()),
            "n_undirected_A": int((~df["directed_A"]).sum()),
            "n_key_edges_non_self": len(expected_key_pairs),
            "n_key_edges_recovered": int(len(recovered)),
            "n_key_edges_recovered_directed_diff": int(
                recovered["directed_diff"].sum()),
            "n_key_edges_recovered_undirected_diff": undir_key,
            "n_key_edges_recovered_match_diff": matched,
            "n_key_edges_recovered_reverse_diff": reversed_,
            "n_key_edges_recovered_directed_D": int(
                recovered["directed_D"].sum()),
            "n_key_edges_recovered_undirected_D": undir_key_D,
            "n_key_edges_recovered_match_D": matched_D,
            "n_key_edges_recovered_reverse_D": reversed_D,
            "n_key_edges_recovered_directed_A": int(
                recovered["directed_A"].sum()),
            "key_edges_recovered": ";".join(sorted(recovered["pair"])),
            "key_edges_recovered_detail": ";".join(key_detail),
            "key_edges_missing": ";".join(f"{a}-{b}" for a, b in missing),
            "n_new_directed_diff": int(len(new_dir)),
            "new_directed_edges_diff": ";".join(
                new_dir["direction_diff_clusters"]),
            "n_new_directed_D": int(len(new_dir_D)),
            "new_directed_edges": ";".join(new_dir_D["direction_clusters"]),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TABLES_OUT / "paga_direction_summary.csv", index=False,
                   float_format="%.10g", na_rep="nan")
    log("")
    log("=" * 78)
    log("SUMMARY")
    log("=" * 78)
    for row in summary_rows:
        log(f"threshold {row['threshold']:g}: "
            f"{row['n_paga_edges']} PAGA edges, "
            f"{row['n_directed_diff']} directed (ΔE), "
            f"{row['n_undirected_diff']} undirected (ΔE); "
            f"forward={row['n_directed_forward_diff']}, "
            f"reverse={row['n_directed_reverse_diff']}; "
            f"D-rule sensitivity: {row['n_directed_D']} directed; "
            f"A-directed={row['n_directed_A']}")
        log(f"  directed edges (ΔE): "
            f"{row['directed_edges_diff'] or '(none)'}")
        log(f"  key edges recovered: {row['n_key_edges_recovered']}/"
            f"{row['n_key_edges_non_self']} "
            f"[{row['key_edges_recovered'] or '(none)'}]")
        log(f"  recovered key detail (ΔE): "
            f"{row['key_edges_recovered_detail'] or '(none)'} "
            f"(match={row['n_key_edges_recovered_match_diff']}, "
            f"reverse={row['n_key_edges_recovered_reverse_diff']}, "
            f"undirected={row['n_key_edges_recovered_undirected_diff']})")
        log(f"  key edges missing: {row['key_edges_missing'] or '(none)'}")
        log(f"  new directed PAGA edges (not in KEY_EDGES): "
            f"{row['new_directed_edges_diff'] or '(none)'}")

    # Explicit check that the frozen A rule gives the same calls on this set.
    for threshold in THRESHOLDS:
        df = pair_store[threshold]
        # The current code uses ratio >= 1.3 and max(E) >= 1.0; with a zero
        # minimum it sets ratio = inf.  Compare that variant to the min>0
        # version requested here.
        current_rule = (
            (df["ratio"] >= A_RATIO) & (df["max_E"] >= A_MAX_E)
        )
        mismatch = int((current_rule.astype(bool) != df["directed_A"]).sum())
        log(f"A-rule cross-check at t={threshold:g}: "
            f"{mismatch} edge(s) differ between the min(E)>0 variant and the "
            "frozen key-edge definition")
        if mismatch:
            raise RuntimeError("A-rule min(E)>0 variant differs on PAGA edges")

    # Frozen key-edge `directed` flags are reproduced by the A rule.
    for pair, orientation in key_orientation.items():
        i, j = CLUSTERS.index(pair[0]), CLUSTERS.index(pair[1])
        hi, lo = max(E[i, j], E[j, i]), min(E[i, j], E[j, i])
        ratio = hi / lo if lo > 0 else np.inf
        a_directed = bool(lo > 0 and ratio >= A_RATIO and hi >= A_MAX_E)
        if a_directed != current_A[pair]:
            raise RuntimeError(
                f"A rule disagrees with key_edges_burstkin.csv for {pair}")

    log("")
    log(f"wrote {TABLES_OUT / 'paga_connectivity_cluster8.csv'}")
    for threshold in THRESHOLDS:
        log(f"wrote {TABLES_OUT / f'paga_edges_direction_t{threshold:g}.csv'}")
    log(f"wrote {TABLES_OUT / 'paga_direction_summary.csv'}")
    log(f"elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if _LOGFH is not None:
            _LOGFH.write(traceback.format_exc())
        raise
    finally:
        close_log()
