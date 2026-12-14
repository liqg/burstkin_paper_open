"""STEP 3: transition matrix, marker modules, cell cycle, null and scVelo.

All statistics are computed from the regenerated burst field
(``results/nasc_velo_field.npz``) and the canonical raw counts.  The null
permutes velocity vectors across cells 100 times (seed 0) and rebuilds the
cluster transition matrix exactly as for the observed field.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nasc_common as C

KEY_EDGES = [
    ("C4", "C4", "cycling_self"),
    ("C5", "C5", "cycling_self"),
    ("C5", "C2", "key"),
    ("C0", "C3", "key"),
    ("C0", "C1", "key"),
    ("C3", "C1", "key"),
    ("C2", "C2", "self_other"),
    ("C2", "C5", "reverse_control"),
    ("C3", "C0", "reverse_control"),
    ("C1", "C0", "reverse_control"),
    ("C1", "C3", "reverse_control"),
]
MODULE_NAMES = list(C.MODULES.keys()) + ["S_score", "G2M_score"]
MARKER_MODULES = list(C.MODULES.keys())


def cluster_counts(clusters, names=C.CLUSTERS):
    return np.array([int((clusters == c).sum()) for c in names], dtype=np.int64)


def cluster_indices(clusters, names=C.CLUSTERS):
    pos = {c: i for i, c in enumerate(names)}
    return np.array([pos[c] for c in clusters], dtype=np.int64)


def tally_targets(targets, cell_clu, n_clusters=8):
    valid = targets >= 0
    src = cell_clu[valid]
    dst = cell_clu[targets[valid]]
    tally = np.bincount(src * n_clusters + dst,
                        minlength=n_clusters * n_clusters).reshape(
                            n_clusters, n_clusters).astype(np.float64)
    row = tally.sum(axis=1, keepdims=True)
    M = np.divide(tally, row, out=np.zeros_like(tally), where=row > 0)
    return tally, M, row.ravel()


def targets_from_cos(cos, neighbors):
    n = cos.shape[0]
    best = np.argmax(cos, axis=1)
    best_cos = cos[np.arange(n), best]
    valid = best_cos > 0
    target = np.full(n, -1, dtype=np.int64)
    target[valid] = neighbors[np.arange(n)[valid], best[valid]]
    return target, best_cos, valid


def precompute_velocity_dots(velocity, ms, chunk=1000):
    n = velocity.shape[0]
    v_norm = np.linalg.norm(velocity, axis=1)
    safe = np.where(v_norm > 0, v_norm, 1.0).astype(np.float32)
    v_unit = (velocity / safe[:, None]).astype(np.float32)
    dots = np.empty((n, n), dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        dots[start:stop] = v_unit[start:stop] @ ms.T
    return dots, v_norm


def neighbor_distances(ms, neighbors, chunk=1000):
    n, k = neighbors.shape
    dist = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        delta = ms[neighbors[start:stop]] - ms[start:stop, None, :]
        dist[start:stop] = np.linalg.norm(delta, axis=2)
    return dist


def cos_from_dots(dots, dist, neighbors, src, v_norm, n):
    rows = np.arange(n)
    num = dots[src[:, None], neighbors] - dots[src, rows][:, None]
    denom = np.where(dist > 0, dist, np.float32(1.0))
    cos = num / denom
    cos[v_norm[src] <= 0] = 0.0
    cos[~np.isfinite(cos)] = 0.0
    return cos


def edge_record(E, M, tally, row, counts, a, b, role, names=C.CLUSTERS):
    i, j = names.index(a), names.index(b)
    status = C.edge_status(E, a, b, names)
    total_a = float(counts[i])
    rec = {
        "edge": f"{a}->{b}",
        "source": a,
        "target": b,
        "role": role,
        "n_source_cells": int(counts[i]),
        "n_target_cells": int(counts[j]),
        "source_fraction": float(counts[i] / counts.sum()),
        "target_fraction": float(counts[j] / counts.sum()),
        "n_source_with_velocity_target": int(row[i]),
        "n_transitions_ab": int(tally[i, j]),
        "M_ab": float(M[i, j]),
        "M_ba": float(M[j, i]),
        "E_ab": float(E[i, j]),
        "E_ba": float(E[j, i]),
        "E_ratio": status["ratio"],
        "max_E": status["max_E"],
        "directed": status["directed"],
        "preferred_direction": status["preferred_direction"],
        "is_preferred_direction": bool(
            status["preferred_direction"] == f"{a}->{b}"),
        "reverse_is_directed": bool(C.edge_status(E, b, a, names)["directed"]),
        "source_target_fraction": (
            float(tally[i, j] / total_a) if total_a > 0 else float("nan")),
    }
    return rec


def p_values(observed, null):
    null = np.asarray(null, dtype=np.float64)
    return {
        "p_enrich": float((1 + np.sum(null >= observed - 1e-12)) /
                         (null.size + 1)),
        "p_deplete": float((1 + np.sum(null <= observed + 1e-12)) /
                           (null.size + 1)),
    }


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(ranked, 1.0)
    return q


def main():
    t0 = time.time()
    field = np.load(C.RESULTS / "nasc_velo_field.npz", allow_pickle=True)
    velocity = np.asarray(field["velocity"], dtype=np.float32)
    ms = np.asarray(field["Ms"], dtype=np.float32)
    genes = np.asarray(field["genes"], dtype=str)
    cells = np.asarray(field["cells"], dtype=str)
    clusters = np.asarray(field["cluster8"], dtype=str)
    neighbors = np.asarray(field["neighbor_indices"], dtype=np.int64)
    library_size = np.asarray(field["library_size"], dtype=np.float64)
    target_sum = float(field["target_sum"])
    C.log(f"Field: velocity {velocity.shape}, Ms {ms.shape}, "
          f"neighbors {neighbors.shape}, cells {len(cells)}")

    # ---- Field consistency checks ---------------------------------------
    if velocity.shape != ms.shape:
        raise AssertionError(
            f"velocity {velocity.shape} and Ms {ms.shape} are not aligned")
    if velocity.shape[1] != genes.size:
        raise AssertionError(
            f"velocity has {velocity.shape[1]} columns but {genes.size} "
            "velocity gene names")
    if len(cells) != len(clusters) or library_size.size != len(cells):
        raise AssertionError("cells/clusters/library_size length mismatch")
    if np.unique(cells).size != cells.size:
        raise AssertionError("duplicated cell names in the field")
    if not np.isin(clusters, C.CLUSTERS).all():
        raise AssertionError("unknown cluster8 labels in the field")
    if not np.isfinite(velocity).all() or not np.isfinite(ms).all():
        raise AssertionError("non-finite velocity/Ms values")
    if not np.isclose(target_sum, np.median(library_size),
                      rtol=1e-6, atol=1e-6):
        raise AssertionError(
            "target_sum does not equal median(full-gene library_size)")
    C.log("Field checks passed: shapes aligned, cells unique, clusters valid, "
          f"target_sum={target_sum:.0f} equals median full-gene library size")

    counts = cluster_counts(clusters)
    cell_clu = cluster_indices(clusters)
    E_counts = counts / counts.sum()
    C.log(f"Cluster sizes: {dict(zip(C.CLUSTERS, counts.tolist()))}")

    # ---- Observed transition matrix (reference implementation) ----
    M, targets, tstats = C.transition_matrix(
        velocity, ms, neighbors, clusters, return_targets=True,
        return_stats=True)
    tally = np.asarray(tstats["tally_counts"], dtype=np.float64)
    row = np.asarray(tstats["row_totals"], dtype=np.float64)
    E = C.enrichment(M, counts)
    C.log(f"Observed transitions: {int(tstats['n_valid_targets'])}/"
          f"{tstats['n_cells']} cells have a positive-cosine target "
          f"({tstats['valid_fraction']:.3f})")

    # Efficient cosine path used for the 100 null permutations, validated
    # against the reference implementation above.
    dots, v_norm = precompute_velocity_dots(velocity, ms)
    dist_nb = neighbor_distances(ms, neighbors)
    cos_obs = cos_from_dots(dots, dist_nb, neighbors, np.arange(len(cells)),
                            v_norm, len(cells))
    target_fast, best_cos_fast, valid_fast = targets_from_cos(cos_obs, neighbors)
    if not np.array_equal(target_fast, targets):
        n_diff = int((target_fast != targets).sum())
        raise AssertionError(
            f"fast cosine path disagrees with reference for {n_diff} cells")
    tally_fast, M_fast, row_fast = tally_targets(target_fast, cell_clu)
    if not np.allclose(M_fast, M, atol=1e-10):
        raise AssertionError("fast tally disagrees with reference M matrix")
    C.log("Fast cosine path validated against the reference transition code")

    pd.DataFrame(M, index=C.CLUSTERS, columns=C.CLUSTERS).to_csv(
        C.TABLES / "transition_matrix_burstkin.csv")
    pd.DataFrame(E, index=C.CLUSTERS, columns=C.CLUSTERS).to_csv(
        C.TABLES / "enrichment_burstkin.csv")
    pd.DataFrame(tally.astype(int), index=C.CLUSTERS,
                 columns=C.CLUSTERS).to_csv(
                     C.TABLES / "transition_counts_burstkin.csv")

    # ---- Key edges ----
    key_rows = [edge_record(E, M, tally, row, counts, a, b, role)
                for a, b, role in KEY_EDGES]
    C.log("Key edges (E, directed):")
    for rec in key_rows:
        C.log(f"  {rec['edge']:8s} role={rec['role']:15s} "
              f"M={rec['M_ab']:.3f} E={rec['E_ab']:.3f} "
              f"ratio={rec['E_ratio']:.2f} directed={rec['directed']}")

    # ---- Marker modules and cell-cycle scores on canonical counts ----
    import anndata as ad
    C.log(f"Reading canonical counts for module scores: {C.CANONICAL_H5AD}")
    canon = ad.read_h5ad(C.CANONICAL_H5AD)
    if not np.array_equal(np.asarray(canon.obs_names, dtype=str), cells):
        raise AssertionError("canonical cells differ from field cells")
    canon_counts = canon.layers["counts"]
    canon_lib = np.asarray(canon.obs["library_size"], dtype=np.float64)
    var_names = np.asarray(canon.var_names, dtype=str)
    del canon

    s_genes, g2m_genes = C.mouse_cc_genes(var_names)
    C.log(f"Mouse cell-cycle genes: S={len(s_genes)}, G2M={len(g2m_genes)}")
    all_modules = dict(C.MODULES)
    all_modules["S_score"] = s_genes
    all_modules["G2M_score"] = g2m_genes
    scores, used = C.module_scores(canon_counts, canon_lib, var_names,
                                   all_modules)
    del canon_counts

    np.savez_compressed(
        C.RESULTS / "nasc_module_scores.npz",
        cells=cells,
        cluster8=clusters,
        library_size=library_size,
        **{f"score_{k}": scores[k].astype(np.float32) for k in scores},
        s_genes=np.asarray(s_genes, dtype=str),
        g2m_genes=np.asarray(g2m_genes, dtype=str),
        used_genes=json.dumps(used),
    )

    clu_rows = []
    for ci, c in enumerate(C.CLUSTERS):
        mask = clusters == c
        rec = {"cluster8": c, "n_cells": int(mask.sum())}
        for m in MODULE_NAMES:
            rec[f"{m}_mean"] = float(scores[m][mask].mean())
            rec[f"{m}_sd"] = float(scores[m][mask].std(ddof=1))
        rec["library_size_median"] = float(np.median(library_size[mask]))
        clu_rows.append(rec)
    module_df = pd.DataFrame(clu_rows)
    module_df.to_csv(C.TABLES / "module_scores_by_cluster.csv", index=False)
    C.log("Per-cluster module means:")
    for rec in clu_rows:
        C.log(f"  {rec['cluster8']}: cycling={rec['cycling_mean']:.3f} "
              f"S={rec['S_score_mean']:.3f} "
              f"G2M={rec['G2M_score_mean']:.3f} "
              f"myo={rec['myo_mean']:.3f} "
              f"tendon={rec['tendon_mean']:.3f} "
              f"secretory={rec['secretory_mean']:.3f}")

    # ---- Edge module deltas (source -> velocity target) ----
    delta_rows = []
    for a, b, role in KEY_EDGES:
        # Edge-specific: source cells in cluster a whose velocity target is
        # actually in cluster b.  Without this condition, every edge sharing
        # a source cluster would report the same (all-target) delta.
        src_all = np.flatnonzero((clusters == a) & (targets >= 0))
        tgt_all = targets[src_all]
        keep = clusters[tgt_all] == b
        src = src_all[keep]
        tgt = tgt_all[keep]
        for module in MODULE_NAMES:
            vals = scores[module][tgt] - scores[module][src]
            stat = C.bootstrap_mean_ci(vals, n_boot=C.N_BOOT, seed=C.SEED)
            delta_rows.append({
                "edge": f"{a}->{b}",
                "source": a,
                "target": b,
                "role": role,
                "module": module,
                "module_class": ("cell_cycle" if module in ("S_score", "G2M_score")
                                 else "marker"),
                "n": stat["n"],
                "mean_delta": stat["mean"],
                "ci_low": stat["ci_low"],
                "ci_high": stat["ci_high"],
                "frac_positive": stat["frac_positive"],
                "ci_excludes_zero": bool(
                    stat["ci_low"] > 0 or stat["ci_high"] < 0),
            })
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(C.TABLES / "edge_module_deltas.csv", index=False)
    c54 = delta_df[delta_df["edge"] == "C5->C2"].set_index("module")
    C.log("C5->C2 marker deltas:")
    for module in MARKER_MODULES + ["S_score", "G2M_score"]:
        r = c54.loc[module]
        C.log(f"  {module:10s} delta={r['mean_delta']:+.3f} "
              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
              f"frac+={r['frac_positive']:.3f}")

    # ---- Null: permute velocity vectors across cells 100 times ----
    C.log(f"Null: {C.N_NULL} velocity permutations (seed {C.SEED})")
    rng = np.random.default_rng(C.SEED)
    n = len(cells)
    M_null = np.empty((C.N_NULL, 8, 8), dtype=np.float32)
    E_null = np.empty((C.N_NULL, 8, 8), dtype=np.float32)
    tally_null = np.empty((C.N_NULL, 8, 8), dtype=np.int32)
    targets_null = np.empty((C.N_NULL, n), dtype=np.int32)
    valid_null = np.empty(C.N_NULL, dtype=np.float32)
    for p in range(C.N_NULL):
        perm = rng.permutation(n)
        cos_p = cos_from_dots(dots, dist_nb, neighbors, perm, v_norm, n)
        target_p, _, valid_p = targets_from_cos(cos_p, neighbors)
        tally_p, M_p, _ = tally_targets(target_p, cell_clu)
        E_p = C.enrichment(M_p, counts)
        M_null[p] = M_p.astype(np.float32)
        E_null[p] = E_p.astype(np.float32)
        tally_null[p] = tally_p.astype(np.int32)
        targets_null[p] = target_p.astype(np.int32)
        valid_null[p] = float(valid_p.mean())
        if (p + 1) % 20 == 0:
            C.log(f"  null {p + 1}/{C.N_NULL} done")
    np.savez_compressed(
        C.RESULTS / "null_transition_matrices.npz",
        M_null=M_null, E_null=E_null, tally_null=tally_null,
        targets_null=targets_null, valid_fraction=valid_null)

    null_rows = []
    for rec in key_rows:
        a, b = rec["source"], rec["target"]
        i, j = C.CLUSTERS.index(a), C.CLUSTERS.index(b)
        obs_m, obs_e = float(M[i, j]), float(E[i, j])
        null_e = E_null[:, i, j].astype(np.float64)
        null_m = M_null[:, i, j].astype(np.float64)
        p_e = p_values(obs_e, null_e)
        p_m = p_values(obs_m, null_m)
        # Null directional consistency for the observed preferred direction.
        e_ab = E_null[:, i, j].astype(np.float64)
        e_ba = E_null[:, j, i].astype(np.float64)
        lo = np.minimum(e_ab, e_ba)
        hi = np.maximum(e_ab, e_ba)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(lo > 0, hi / lo, np.inf)
        directed = (ratio >= 1.3) & (hi >= 1.0)
        pref = rec["preferred_direction"]
        if pref == f"{a}->{b}":
            pref_match = (e_ab >= e_ba)
        elif pref == f"{b}->{a}":
            pref_match = (e_ba >= e_ab)
        else:
            pref_match = np.ones(C.N_NULL, dtype=bool)
        # Direction score: antisymmetric log enrichment ratio vs null.
        e_ab_obs, e_ba_obs = float(rec["E_ab"]), float(rec["E_ba"])
        d_obs = (float(np.log2(e_ab_obs / e_ba_obs))
                 if e_ab_obs > 0 and e_ba_obs > 0 else np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            d_null = np.log2(e_ab / e_ba)
        d_null = d_null[np.isfinite(d_null)]
        d_mu = float(d_null.mean()) if d_null.size else np.nan
        d_sd = (float(d_null.std(ddof=1))
                if d_null.size >= 2 else np.nan)
        if np.isfinite(d_obs) and np.isfinite(d_sd) and d_sd > 0:
            # Standard z: how far the observed log-ratio sits from the
            # permutation-null distribution. Shown only for the preferred
            # direction (D > 0); reverse rows are controls.
            z_dir = float((d_obs - d_mu) / d_sd)
            p_dir = min(1.0, 2.0 * min(
                p_values(d_obs, d_null).values()))
        else:
            z_dir, p_dir = np.nan, 1.0
        rec["D_log2"] = d_obs
        rec["D_null_mean"] = d_mu
        rec["D_null_sd"] = d_sd
        rec["z_direction"] = z_dir
        rec["p_direction"] = p_dir

        null_rows.append({
            "edge": rec["edge"],
            "role": rec["role"],
            "observed_M_ab": obs_m,
            "null_M_mean": float(null_m.mean()),
            "null_M_q95": float(np.quantile(null_m, 0.95)),
            "p_M_enrich": p_m["p_enrich"],
            "p_M_deplete": p_m["p_deplete"],
            "observed_E_ab": obs_e,
            "null_E_mean": float(null_e.mean()),
            "null_E_q95": float(np.quantile(null_e, 0.95)),
            "null_E_q05": float(np.quantile(null_e, 0.05)),
            "p_E_enrich": p_e["p_enrich"],
            "p_E_deplete": p_e["p_deplete"],
            "null_directed_fraction": float(
                (directed & pref_match).mean()),
            "n_null": int(C.N_NULL),
        })
    null_df = pd.DataFrame(null_rows)
    null_df["q_E_enrich"] = bh_fdr(null_df["p_E_enrich"].values)
    null_df["q_M_enrich"] = bh_fdr(null_df["p_M_enrich"].values)
    null_df.to_csv(C.TABLES / "null_key_edges.csv", index=False)
    C.log("Null comparison for key edges:")
    for r in null_rows:
        C.log(f"  {r['edge']:8s} E={r['observed_E_ab']:.3f} vs null "
              f"{r['null_E_mean']:.3f} (q95 {r['null_E_q95']:.3f}), "
              f"p={r['p_E_enrich']:.3f}; M={r['observed_M_ab']:.3f} vs "
              f"{r['null_M_mean']:.3f}, p={r['p_M_enrich']:.3f}")

    key_df = pd.DataFrame(key_rows)
    key_df.to_csv(C.TABLES / "key_edges_burstkin.csv", index=False)
    C.log("Direction scores (D = log2(E_ab / E_ba), z vs null):")
    for rec in key_rows:
        C.log(f"  {rec['edge']:8s} D={rec['D_log2']:+.2f} "
              f"null={rec['D_null_mean']:+.2f}+-{rec['D_null_sd']:.2f} "
              f"z={rec['z_direction']:+.2f} p={rec['p_direction']:.3f}")

    # ---- Cycling summary ----
    cyc_rows = []
    for ci, c in enumerate(C.CLUSTERS):
        mask = clusters == c
        stays = np.zeros(int(mask.sum()), dtype=np.float64)
        tgt = targets[mask]
        valid = tgt >= 0
        stays[valid] = (clusters[tgt[valid]] == c).astype(np.float64)
        stat = C.bootstrap_mean_ci(stays[valid], n_boot=C.N_BOOT, seed=C.SEED)
        rec = {
            "cluster8": c,
            "n_cells": int(mask.sum()),
            "cycling_mean": float(scores["cycling"][mask].mean()),
            "S_score_mean": float(scores["S_score"][mask].mean()),
            "G2M_score_mean": float(scores["G2M_score"][mask].mean()),
            "n_with_target": int(valid.sum()),
            "M_self": float(M[ci, ci]),
            "target_stays_fraction": float(stays[valid].mean()),
            "target_stays_ci_low": stat["ci_low"],
            "target_stays_ci_high": stat["ci_high"],
            "null_M_self_mean": float(M_null[:, ci, ci].mean()),
            "null_M_self_q95": float(np.quantile(M_null[:, ci, ci], 0.95)),
            "p_M_self_enrich": p_values(
                float(M[ci, ci]), M_null[:, ci, ci])["p_enrich"],
        }
        cyc_rows.append(rec)
    cyc_df = pd.DataFrame(cyc_rows)
    cyc_df.to_csv(C.TABLES / "cycling_summary.csv", index=False)
    C.log("Cycling summary:")
    for r in cyc_rows:
        C.log(f"  {r['cluster8']}: cycling={r['cycling_mean']:.3f} "
              f"S={r['S_score_mean']:.3f} G2M={r['G2M_score_mean']:.3f} "
              f"M_self={r['M_self']:.3f} stays={r['target_stays_fraction']:.3f} "
              f"p_self={r['p_M_self_enrich']:.3f}")

    # ---- Exploratory 2D cell-cycle angular displacement ----
    angular = {"note": ("Exploratory: angle = atan2(G2M score, S score); "
                        "delta = wrapped angle(target) - angle(source). "
                        "Positive = S -> G2M direction."),
               "groups": {}}
    for group, members in (("C4", ["C4"]), ("C5", ["C5"]),
                           ("C4+C5", ["C4", "C5"])):
        mask = np.isin(clusters, members) & (targets >= 0)
        if mask.sum() == 0:
            angular["groups"][group] = {"n": 0}
            continue
        src = np.flatnonzero(mask)
        tgt = targets[src]
        ang0 = np.arctan2(scores["G2M_score"][src], scores["S_score"][src])
        ang1 = np.arctan2(scores["G2M_score"][tgt], scores["S_score"][tgt])
        dlt = (ang1 - ang0 + np.pi) % (2 * np.pi) - np.pi
        stat = C.bootstrap_mean_ci(dlt, n_boot=C.N_BOOT, seed=C.SEED)
        null_means = []
        for p in range(C.N_NULL):
            tgt_p = targets_null[p][src]
            ok = tgt_p >= 0
            if ok.sum() == 0:
                null_means.append(np.nan)
                continue
            a1p = np.arctan2(scores["G2M_score"][tgt_p[ok]],
                             scores["S_score"][tgt_p[ok]])
            dp = (a1p - ang0[ok] + np.pi) % (2 * np.pi) - np.pi
            null_means.append(float(dp.mean()))
        null_means = np.asarray(null_means, dtype=np.float64)
        null_means = null_means[np.isfinite(null_means)]
        robust = bool(stat["ci_low"] > 0 or stat["ci_high"] < 0)
        angular["groups"][group] = {
            "n": int(src.size),
            "mean_delta_angle": stat["mean"],
            "ci_low": stat["ci_low"],
            "ci_high": stat["ci_high"],
            "frac_positive": stat["frac_positive"],
            "null_mean": float(null_means.mean()),
            "null_q95": float(np.quantile(null_means, 0.95)),
            "p_enrich": float((1 + np.sum(null_means >= stat["mean"] - 1e-12))
                              / (null_means.size + 1)),
            "ci_excludes_zero": robust,
        }
    angular["robust"] = bool(
        all(v.get("ci_excludes_zero", False) and v.get("p_enrich", 1) < 0.05
            for v in angular["groups"].values() if v.get("n", 0) > 0))
    angular["decision"] = (
        "included as exploratory" if angular["robust"]
        else "not robust; documented and skipped as a main claim")
    C.write_json(C.RESULTS / "cycling_angular.json", angular)
    C.log(f"Angular cell-cycle displacement robust: {angular['robust']} "
          f"({angular['decision']})")

    # ---- scVelo native comparison ----
    scvelo_summary = {"available": False}
    sc_path = C.RESULTS / "nasc_scvelo_field.npz"
    if sc_path.exists():
        sc = np.load(sc_path, allow_pickle=True)
        sc_cells = np.asarray(sc["cells"], dtype=str)
        if not np.array_equal(sc_cells, cells):
            raise AssertionError("scVelo cells differ from BurstKin cells")
        sc_velocity = np.asarray(sc["velocity"], dtype=np.float32)
        sc_ms = np.asarray(sc["Ms"], dtype=np.float32)
        sc_nb = np.asarray(sc["neighbor_indices"], dtype=np.int64)
        sc_clusters = np.asarray(sc["cluster8"], dtype=str)
        M_s, t_s, st_s = C.transition_matrix(
            sc_velocity, sc_ms, sc_nb, sc_clusters,
            return_targets=True, return_stats=True)
        E_s = C.enrichment(M_s, counts)
        pd.DataFrame(M_s, index=C.CLUSTERS, columns=C.CLUSTERS).to_csv(
            C.TABLES / "scvelo_transition_matrix.csv")
        pd.DataFrame(E_s, index=C.CLUSTERS, columns=C.CLUSTERS).to_csv(
            C.TABLES / "scvelo_enrichment.csv")
        sc_rows = [edge_record(E_s, M_s, np.asarray(st_s["tally_counts"]),
                              np.asarray(st_s["row_totals"]), counts, a, b, role)
                   for a, b, role in KEY_EDGES]
        pd.DataFrame(sc_rows).to_csv(C.TABLES / "scvelo_key_edges.csv",
                                     index=False)
        compare_rows = []
        for r, s in zip(key_rows, sc_rows):
            compare_rows.append({
                "edge": r["edge"],
                "role": r["role"],
                "E_burstkin": r["E_ab"],
                "E_scvelo": s["E_ab"],
                "diff_burstkin_minus_scvelo": r["E_ab"] - s["E_ab"],
                "M_burstkin": r["M_ab"],
                "M_scvelo": s["M_ab"],
                "directed_burstkin": r["directed"],
                "directed_scvelo": s["directed"],
                "preferred_burstkin": r["preferred_direction"],
                "preferred_scvelo": s["preferred_direction"],
            })
        cmp_df = pd.DataFrame(compare_rows)
        cmp_df.to_csv(C.TABLES / "burstkin_vs_scvelo.csv", index=False)
        e_flat = np.corrcoef(E.ravel(), E_s.ravel())[0, 1]
        m_flat = np.corrcoef(M.ravel(), M_s.ravel())[0, 1]
        from scipy.stats import spearmanr
        e_spear = spearmanr(E.ravel(), E_s.ravel()).statistic
        nonself = np.array([[i != j for j in range(8)] for i in range(8)])
        e_off = np.corrcoef(E[nonself], E_s[nonself])[0, 1]
        directed_agree = np.mean(
            [r["directed"] == s["directed"] for r, s in zip(key_rows, sc_rows)])
        preferred_agree = np.mean(
            [r["preferred_direction"] == s["preferred_direction"]
             for r, s in zip(key_rows, sc_rows)
             if r["preferred_direction"] != "tie"
             and s["preferred_direction"] != "tie"])
        nonself_cmp = cmp_df[~cmp_df["edge"].str.split("->").apply(
            lambda parts: parts[0] == parts[1])]
        scvelo_summary = {
            "available": True,
            "n_genes": int(sc_velocity.shape[1]),
            "n_cells": int(sc_velocity.shape[0]),
            "n_valid_targets": int(st_s["n_valid_targets"]),
            "valid_fraction": float(st_s["valid_fraction"]),
            "E_pearson_all": float(e_flat),
            "E_spearman_all": float(e_spear),
            "M_pearson_all": float(m_flat),
            "E_pearson_offdiagonal": float(e_off),
            "key_edge_E_pearson": float(np.corrcoef(
                cmp_df["E_burstkin"], cmp_df["E_scvelo"])[0, 1]),
            "key_edge_E_spearman": float(spearmanr(
                cmp_df["E_burstkin"], cmp_df["E_scvelo"]).statistic),
            "n_nonself_key_edges": int(len(nonself_cmp)),
            "nonself_key_edge_E_pearson": float(np.corrcoef(
                nonself_cmp["E_burstkin"], nonself_cmp["E_scvelo"])[0, 1]),
            "nonself_key_edge_E_spearman": float(spearmanr(
                nonself_cmp["E_burstkin"], nonself_cmp["E_scvelo"]).statistic),
            "directed_agreement_fraction": float(directed_agree),
            "preferred_direction_agreement_fraction": float(preferred_agree),
            "scvelo_stats": json.loads(
                (C.RESULTS / "scvelo_stats.json").read_text()),
        }
        C.log(f"scVelo comparison: E Pearson(all)={e_flat:.3f} "
              f"(Spearman {e_spear:.3f}), off-diagonal={e_off:.3f}, "
              f"key-edge Pearson={scvelo_summary['key_edge_E_pearson']:.3f} "
              f"(Spearman {scvelo_summary['key_edge_E_spearman']:.3f}), "
              f"non-self Pearson="
              f"{scvelo_summary['nonself_key_edge_E_pearson']:.3f} "
              f"(Spearman "
              f"{scvelo_summary['nonself_key_edge_E_spearman']:.3f}), "
              f"directed agreement={directed_agree:.3f}")
    else:
        C.log("scVelo field not found; comparison skipped")
        scvelo_summary = {"available": False,
                          "reason": "nasc_scvelo_field.npz missing"}

    # ---- Assemble eval_stats.json ----
    eval_stats = {
        "inputs": {
            "field_npz": str(C.RESULTS / "nasc_velo_field.npz"),
            "canonical_h5ad": str(C.CANONICAL_H5AD),
            "cluster_h5ad": str(C.CLUSTER_H5AD),
        },
        "protocol": {
            "field": "BurstKin modular pipeline (build_graph -> train -> "
                     "predict -> burst_velocity)",
            "model": "NB2D",
            "moment_norm": "per_layer",
            "libsize_correction": False,
            "max_genes": 4000,
            "n_hvg": 2000,
            "n_pcs": 50,
            "feature_n_neighbors": 200,
            "velocity_n_neighbors": 30,
            "library_size_scale": "full-gene S+U total",
        },
        "field": {
            "n_cells": int(len(cells)),
            "n_velocity_genes": int(velocity.shape[1]),
            "genes_first20": genes[:20].tolist(),
            "target_sum": target_sum,
            "library_size_median": float(np.median(library_size)),
            "library_size_scale": (
                "full-gene S+U total (all 14,642 genes; not selected-HVG)"),
        },
        "transition_burstkin": {
            "n_valid_targets": int(tstats["n_valid_targets"]),
            "valid_fraction": float(tstats["valid_fraction"]),
            "tally_counts": tally.astype(int).tolist(),
            "row_totals": row.astype(int).tolist(),
            "cluster_sizes": dict(zip(C.CLUSTERS, counts.astype(int).tolist())),
            "M": M.tolist(),
            "E": E.tolist(),
        },
        "key_edges": key_rows,
        "modules": {
            "module_genes": C.MODULES,
            "used_genes": used,
            "s_genes_mouse": s_genes,
            "g2m_genes_mouse": g2m_genes,
            "n_s_genes": len(s_genes),
            "n_g2m_genes": len(g2m_genes),
        },
        "module_scores_by_cluster": clu_rows,
        "c5_to_c4_deltas": {
            m: c54.loc[m][["mean_delta", "ci_low", "ci_high",
                           "frac_positive"]].to_dict()
            for m in MODULE_NAMES
        },
        "cycling": cyc_rows,
        "null": {
            "n_null": int(C.N_NULL),
            "seed": int(C.SEED),
            "valid_fraction_mean": float(valid_null.mean()),
            "key_edges": null_df.to_dict(orient="records"),
        },
        "angular": angular,
        "scvelo": scvelo_summary,
        "elapsed_seconds": float(time.time() - t0),
    }
    C.write_json(C.RESULTS / "eval_stats.json", eval_stats)
    C.log(f"Wrote {C.RESULTS / 'eval_stats.json'}")
    C.log(f"Evaluation finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
