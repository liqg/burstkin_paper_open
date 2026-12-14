#!/usr/bin/env python3
"""Freeze the runtime and memory table for Supplementary Fig. 8.

All values are read from existing frozen logs or tables.  No model is fitted
here.  The runs used 16 threads unless the source table says otherwise; the
full-atlas run used 192 prediction threads and is kept separate.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "analysis/identifiability/tables"
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = "train CUDA / predict CPU; 16 threads"
SOURCE_FULL = "analysis/full_atlas/inputs/full_run"


def denoising() -> list[dict]:
    qc = pd.read_csv(ROOT / "analysis/fig2/denoising/results/tables/qc.csv")
    rows = []
    for r in qc.itertuples():
        for stage, col in (("preprocess", "preprocess_seconds"),
                           ("train_600_steps", "train_seconds"),
                           ("predict", "predict_seconds")):
            rows.append(dict(
                dataset=r.dataset, n_cells=int(r.n_cells),
                n_genes=int(r.n_genes_filtered), stage=stage,
                seconds=float(getattr(r, col)), device=DEVICE,
                source="analysis/fig2/denoising/results/tables/qc.csv",
            ))
    return rows


def nasc() -> list[dict]:
    d = json.loads((ROOT / "analysis/fig3/nasc/results/build_stats.json")
                   .read_text(encoding="utf-8"))
    tr = d["training"]
    rows = []
    for stage, key in (("feature_graph", "graph_seconds"),
                       ("train_600_steps", "train_seconds"),
                       ("predict", "predict_seconds"),
                       ("velocity", "velocity_seconds"),
                       ("embedding", "embedding_seconds")):
        rows.append(dict(
            dataset="nasc_velocity", n_cells=int(d["n_cells_rebuilt"]),
            n_genes=int(d["n_genes_rebuilt"]), stage=stage,
            seconds=float(tr[key]), device=DEVICE,
            source="analysis/fig3/nasc/results/build_stats.json",
        ))
    return rows


def sub300() -> list[dict]:
    d = json.loads((ROOT / "analysis/edge_protocol/tables/"
                    "meta_sub300_burstkin_nb2d_exact30_seed0.json")
                   .read_text(encoding="utf-8"))
    return [dict(
        dataset="gastrulation_sub300", n_cells=int(d["n_cells"]),
        n_genes=int(d["n_genes"]), stage="pipeline_total",
        seconds=float(d["pipeline_runtime_s"]), device=DEVICE,
        source="analysis/edge_protocol/tables/"
               "meta_sub300_burstkin_nb2d_exact30_seed0.json",
    )]


def full_atlas() -> list[dict]:
    rt = pd.read_csv(ROOT / SOURCE_FULL / "tables/runtime_full.csv")
    keep = {
        "read_h5ad": "read_h5ad",
        "exact_feature_graph_100nn": "feature_graph",
        "training_600_epochs": "train_600_steps",
        "prediction_89267x3000": "predict",
        "velocity_graph_umap_embedding": "velocity",
        "burst_velo_total": "pipeline_total",
    }
    rows = []
    for r in rt.itertuples():
        if r.stage not in keep:
            continue
        rows.append(dict(
            dataset="gastrulation_full", n_cells=89267, n_genes=3000,
            stage=keep[r.stage], seconds=float(r.seconds),
            device="train CUDA / predict CPU; 192 threads",
            source=SOURCE_FULL + "/tables/runtime_full.csv",
        ))
    return rows


def peak() -> pd.DataFrame:
    mem = pd.read_csv(ROOT / SOURCE_FULL / "tables/runtime_memory.csv")
    values = dict(zip(mem["item"], mem["value"]))
    return pd.DataFrame([
        dict(dataset="gastrulation_full", n_cells=89267, n_genes=3000,
             item="peak_rss_gb", value=float(values["peak_rss_gb"]),
             source=SOURCE_FULL + "/tables/runtime_memory.csv"),
        dict(dataset="gastrulation_full", n_cells=89267, n_genes=3000,
             item="gpu_max_memory_allocated_gb",
             value=float(values["gpu_max_memory_allocated_bytes"]) / 1e9,
             source=SOURCE_FULL + "/tables/runtime_memory.csv"),
        dict(dataset="gastrulation_full", n_cells=89267, n_genes=3000,
             item="gpu_max_memory_reserved_gb",
             value=float(values["gpu_max_memory_reserved_bytes"]) / 1e9,
             source=SOURCE_FULL + "/tables/runtime_memory.csv"),
    ])


def summary(rows: list[dict]) -> pd.DataFrame:
    d = pd.DataFrame(rows)
    total = (d[d.stage != "pipeline_total"]
             .groupby(["dataset", "n_cells", "n_genes"], as_index=False)
             ["seconds"].sum())
    total["stage"] = "component_sum"
    total["device"] = DEVICE
    total["source"] = "sum of the stage rows in this table"
    pipe = d[d.stage == "pipeline_total"][
        ["dataset", "n_cells", "n_genes", "seconds", "device", "source"]]
    pipe = pipe.assign(stage="pipeline_total")
    return pd.concat([total, pipe], ignore_index=True)


def main() -> None:
    rows = denoising() + nasc() + sub300() + full_atlas()
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "runtime_stages.csv", index=False)
    summary(rows).to_csv(OUT / "runtime_summary.csv", index=False)
    peak().to_csv(OUT / "runtime_peak.csv", index=False)
    print(d.groupby("dataset")["seconds"].sum().to_string())
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
