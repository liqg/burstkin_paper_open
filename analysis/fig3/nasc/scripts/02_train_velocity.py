"""STEP 2: train the modular BurstKin velocity pipeline on the NASC input.

Protocol (BurstKin main defaults, 2026-11):

    build_graph(method="exact", n_top_genes=2000, n_pca=50,
                feature_n_neighbors=200, velocity_n_neighbors=30,
                compute_umap=True)
    train(model_name="NB2D", max_epochs=600, min_pcnt=0.02, seed=0)
    predict(all_genes=np.arange(n_vars))
    burst_velocity(model_family="NB2D", graph_key="connectivities",
                   moment_norm="per_layer", min_shared_counts=20,
                   min_r2=0.01, min_gamma=0.01, max_genes=4000,
                   libsize_correction=False)
    velocity_graph(graph_key="connectivities")
    velocity_embedding(basis="umap")

The pipeline UMAP produced by ``build_graph`` is the only UMAP used here.
The canonical denoising UMAP is neither attached nor compared.

NASC-seq2 convention: new RNA = ``unspliced``; old RNA = ``spliced``.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nasc_common as C

N_HVG = 2000
N_PCA = 50
FEATURE_N_NEIGHBORS = 200
VELOCITY_N_NEIGHBORS = 30
MAX_EPOCHS = 600
MIN_PCNT = 0.02
MAX_GENES = 4000
MIN_SHARED_COUNTS = 20
MIN_R2 = 0.01
MIN_GAMMA = 0.01
SEED = 0
N_THREADS = 16


def _dense_selected(layer, mask):
    """Dense (n_cells, n_selected) matrix from a sparse full-gene layer."""
    sub = layer[:, mask]
    if sp.issparse(sub):
        sub = sub.toarray()
    return np.asarray(sub, dtype=np.float32)


def main():
    t0 = time.time()
    import anndata as ad  # noqa: F401 - kept for parity / version logging
    import torch
    import burstkin
    from burstkin.utils import set_global_seed

    # ``train`` has no seed/deterministic arguments; apply the protocol-wide
    # seed here, exactly as run_velocity_pipeline does.
    set_global_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    C.log(f"BurstKin {burstkin.__version__} from {burstkin.__file__}")
    input_adata, _ = C.build_nasc_input(verbose=True)
    C.log("NASC convention: new RNA = unspliced, old RNA = spliced")

    # ---- 1. Graph -------------------------------------------------------
    C.log("build_graph(method='exact', n_top_genes=2000, n_pca=50, "
          "feature_n_neighbors=200, velocity_n_neighbors=30, "
          "compute_umap=True)")
    t_graph = time.time()
    a = burstkin.build_graph(
        input_adata,
        method="exact",
        n_top_genes=N_HVG,
        n_pca=N_PCA,
        feature_n_neighbors=FEATURE_N_NEIGHBORS,
        velocity_n_neighbors=VELOCITY_N_NEIGHBORS,
        compute_umap=True,
        random_state=SEED,
        verbose=True,
    )
    graph_seconds = time.time() - t_graph
    C.log(f"build_graph finished in {graph_seconds:.1f}s")

    if "X_umap" not in a.obsm:
        raise AssertionError("build_graph did not produce obsm['X_umap']")
    umap = np.asarray(a.obsm["X_umap"], dtype=np.float32)
    if umap.shape != (a.n_obs, 2) or not np.isfinite(umap).all():
        raise AssertionError(f"invalid build_graph UMAP shape {umap.shape}")
    if "cluster8" not in a.obs:
        raise AssertionError("cluster8 missing from the build_graph object")

    n_hvg_selected = int(np.asarray(a.var["highly_variable"]).sum())
    if n_hvg_selected != N_HVG:
        raise AssertionError(
            f"n_hvg_selected={n_hvg_selected}, expected {N_HVG}")

    # ---- 2. Train / predict --------------------------------------------
    C.log(f"train(model_name='NB2D', max_epochs={MAX_EPOCHS}, "
          f"min_pcnt={MIN_PCNT}, seed={SEED}, deterministic=True)")
    t_train = time.time()
    model = burstkin.train(
        a,
        model_name="NB2D",
        max_epochs=MAX_EPOCHS,
        min_pcnt=MIN_PCNT,
    )
    train_seconds = time.time() - t_train
    C.log(f"train finished in {train_seconds:.1f}s")

    C.log("predict(all_genes=np.arange(n_vars))")
    t_predict = time.time()
    a = burstkin.predict(
        a, model, all_genes=np.arange(a.n_vars), use_fast=True,
        fast_threads=N_THREADS)
    predict_seconds = time.time() - t_predict
    C.log(f"predict finished in {predict_seconds:.1f}s")

    # ---- 3. Velocity field and graph -----------------------------------
    C.log("burst_velocity(model_family='NB2D', graph_key='connectivities', "
          "moment_norm='per_layer', min_shared_counts=20, min_r2=0.01, "
          "min_gamma=0.01, max_genes=4000, libsize_correction=False)")
    t_velo = time.time()
    a = burstkin.burst_velocity(
        a,
        model_family="NB2D",
        graph_key="connectivities",
        moment_norm="per_layer",
        min_shared_counts=MIN_SHARED_COUNTS,
        min_r2=MIN_R2,
        min_gamma=MIN_GAMMA,
        max_genes=MAX_GENES,
        libsize_correction=False,
        verbose=True,
    )
    velocity_seconds = time.time() - t_velo
    C.log(f"burst_velocity finished in {velocity_seconds:.1f}s")

    meta = dict(a.uns["burstkin_velocity"])
    n_velocity_genes = int(meta["n_velocity_genes"])
    if n_velocity_genes <= 0:
        raise AssertionError("burst_velocity selected no genes")
    if n_velocity_genes > MAX_GENES:
        raise AssertionError(
            f"{n_velocity_genes} velocity genes exceeds cap {MAX_GENES}")

    # Project the velocity graph on the build_graph UMAP.
    C.log("velocity_graph + velocity_embedding(basis='umap')")
    t_emb = time.time()
    G = burstkin.velocity_graph(a, graph_key="connectivities")
    v_emb = burstkin.velocity_embedding(a, basis="umap")
    embedding_seconds = time.time() - t_emb
    velocity_umap = np.asarray(a.obsm["velocity_umap"], dtype=np.float32)
    if velocity_umap.shape != umap.shape or not np.isfinite(velocity_umap).all():
        raise AssertionError(f"invalid velocity_umap shape {velocity_umap.shape}")
    C.log(f"velocity graph: {G.nnz} non-zero entries; embedding "
          f"finished in {embedding_seconds:.1f}s")

    # ---- 4. Extract the field ------------------------------------------
    vmask = np.asarray(a.var["velocity_genes"], dtype=bool)
    all_genes = np.asarray(a.var_names, dtype=str)
    vgenes = all_genes[vmask]
    velocity = _dense_selected(a.layers["velocity"], vmask)
    ms = _dense_selected(a.layers["Ms"], vmask)
    mu = _dense_selected(a.layers["Mu"], vmask)
    finite = bool(np.isfinite(velocity).all() and np.isfinite(ms).all()
                  and np.isfinite(mu).all())
    nnz_velocity = int(np.count_nonzero(velocity))
    if not finite:
        raise AssertionError("velocity/Ms/Mu contain non-finite values")

    neighbors = np.asarray(
        a.uns["velocity_neighbor_indices"], dtype=np.int32)
    if neighbors.shape != (a.n_obs, VELOCITY_N_NEIGHBORS):
        raise AssertionError(
            f"velocity_neighbor_indices shape {neighbors.shape}, expected "
            f"({a.n_obs}, {VELOCITY_N_NEIGHBORS})")
    library_size = np.asarray(a.obs["library_size"], dtype=np.float64)
    target_sum = float(a.uns["burstkin_target_sum"])
    if not np.isclose(target_sum, np.median(library_size),
                      rtol=1e-6, atol=1e-6):
        raise AssertionError(
            "burstkin_target_sum does not equal median(full-gene library_size)")
    hvg_genes = all_genes[np.asarray(a.var["highly_variable"], dtype=bool)]
    clusters = np.asarray(a.obs["cluster8"].astype(str), dtype=str)
    cells = np.asarray(a.obs_names, dtype=str)

    C.log(f"Field: {a.n_obs} cells; {n_velocity_genes} velocity genes "
          f"(candidates {meta['n_candidates']}, gate-pass "
          f"{meta['n_gate_pass']}, cap_bound={meta['cap_bound']}); "
          f"{nnz_velocity} non-zero velocity entries; target_sum="
          f"{target_sum:.0f} (full-gene S+U median); "
          f"library_size median {np.median(library_size):.0f}")

    # ---- 5. Save --------------------------------------------------------
    # The fast-predict path writes ``r``/``b`` as numpy memmaps; anndata
    # cannot serialise memmap objects, so materialise them first.
    if isinstance(getattr(a, "X", None), np.memmap):
        a.X = np.array(a.X)
    for key in list(a.layers.keys()):
        if isinstance(a.layers[key], np.memmap):
            a.layers[key] = np.array(a.layers[key])
            C.log(f"Materialised memmap layer {key!r} for h5ad writing")

    h5_path = Path("/tmp/nasc_velo.h5ad")
    h5_path.unlink(missing_ok=True)
    a.write_h5ad(h5_path, compression="gzip")
    shutil.move(str(h5_path), str(C.RESULTS / "nasc_velo.h5ad"))
    C.log(f"Wrote {C.RESULTS / 'nasc_velo.h5ad'}")

    npz_path = Path("/tmp/nasc_velo_field.npz")
    np.savez_compressed(
        npz_path,
        velocity=velocity,
        velocity_genes=vmask,
        genes=vgenes,
        hvg_genes=hvg_genes,
        cells=cells,
        cluster8=clusters,
        neighbor_indices=neighbors,
        library_size=library_size,
        X_umap=umap,
        velocity_umap=velocity_umap,
        Ms=ms,
        Mu=mu,
        target_sum=np.float64(target_sum),
    )
    shutil.move(str(npz_path), str(C.RESULTS / "nasc_velo_field.npz"))
    C.log(f"Wrote {C.RESULTS / 'nasc_velo_field.npz'}")

    # ---- 6. Merge diagnostics into build_stats.json --------------------
    stats_path = C.RESULTS / "build_stats.json"
    stats = json.loads(stats_path.read_text())
    stats["training"] = {
        "function": (
            "burstkin.build_graph -> burstkin.train -> burstkin.predict -> "
            "burstkin.burst_velocity -> burstkin.velocity_graph -> "
            "burstkin.velocity_embedding"),
        "protocol": "BurstKin main defaults (modular pipeline)",
        "n_hvg": N_HVG,
        "n_hvg_selected": n_hvg_selected,
        "n_candidates": int(meta["n_candidates"]),
        "n_gate_pass": int(meta["n_gate_pass"]),
        "n_velocity_genes": n_velocity_genes,
        "cap_bound": bool(meta["cap_bound"]),
        "model": meta["model_family"],
        "max_epochs": MAX_EPOCHS,
        "min_pcnt": MIN_PCNT,
        "max_genes": MAX_GENES,
        "min_shared_counts": MIN_SHARED_COUNTS,
        "min_r2": MIN_R2,
        "min_gamma": MIN_GAMMA,
        "moment_norm": meta["moment_norm"],
        "field_smooth_w": float(meta["field_smooth_w"]),
        "libsize_correction": bool(meta["libsize_correction"]),
        "n_pcs": N_PCA,
        "feature_n_neighbors": FEATURE_N_NEIGHBORS,
        "velocity_n_neighbors": VELOCITY_N_NEIGHBORS,
        "target_sum": target_sum,
        "seed": SEED,
        "deterministic": True,
        "finite_velocity": finite,
        "velocity_nonzero_entries": nnz_velocity,
        "velocity_graph_method": (
            "burstkin.velocity_graph (two-hop connectivities, cosine)"),
        "velocity_graph_nnz": int(G.nnz),
        "velocity_embedding_method": (
            "burstkin.velocity_embedding(basis='umap')"),
        "graph_source": (
            "build_graph(method='exact'); independent of the canonical "
            "denoising graph"),
        "umap_source": (
            "build_graph X_umap (new); canonical denoising UMAP not used "
            "or compared"),
        "library_size_scale": "full-gene S+U total (all 14,642 genes)",
        "elapsed_seconds": float(
            graph_seconds + train_seconds + predict_seconds
            + velocity_seconds + embedding_seconds),
        "graph_seconds": float(graph_seconds),
        "train_seconds": float(train_seconds),
        "predict_seconds": float(predict_seconds),
        "velocity_seconds": float(velocity_seconds),
        "embedding_seconds": float(embedding_seconds),
        "wall_seconds": float(time.time() - t0),
        "output_h5ad": str(C.RESULTS / "nasc_velo.h5ad"),
        "output_npz": str(C.RESULTS / "nasc_velo_field.npz"),
    }
    stats["umap_final"] = "build_graph UMAP (new; canonical UMAP not used)"
    C.write_json(stats_path, stats)
    C.log(f"Updated {stats_path}")
    C.log(f"Total step 2 time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
