#!/usr/bin/env python3
"""TopicVelo step 2: topic genes from FastTopics differential expression.

Uses the official TopicVelo helpers unchanged:
    TopicGeneFiltering(de_postmean, de_lfsr,
                       lfc_up_th=0.5, lfc_down_th=-0.5,
                       lfsr_up_th=0.001, lfsr_down_th=0.001)
    remove_U(ttgs, gene_names)

Outputs (``external/topicvelo/cache/<ds>/``):
    <ds>_topic_genes.npz   L, top_genes, n_up, n_down
    <ds>_topic_genes.csv   per-topic gene counts
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = Path(__file__).resolve().parents[3]
CACHE = ROOT / "external/topicvelo/cache"
LOG = ROOT / "logs"
REPO = ROOT / "external/topicvelo/repo"
sys.path.insert(0, str(REPO))
from topicvelo.tm_utils import TopicGeneFiltering, remove_U  # noqa: E402

DATASETS = ["pancreas", "dentategyrus", "erythroid", "gastrulation",
            "bonemarrow", "gastr_sub300", "arabidopsis_root"]
K = 8


class Tee:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "a", buffering=1)
        self.stdout = sys.stdout
        self.stderr = sys.stderr

    def __enter__(self):
        sys.stdout = self
        sys.stderr = self
        return self

    def __exit__(self, *exc):
        sys.stdout = self.stdout
        sys.stderr = self.stderr
        self.fh.close()

    def write(self, s):
        self.stdout.write(s)
        self.stdout.flush()
        self.fh.write(s)

    def flush(self):
        self.stdout.flush()
        self.fh.flush()

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build(ds, K=K):
    d = CACHE / ds
    out = d / f"{ds}_topic_genes.npz"
    if out.exists():
        log(f"[{ds}] topic genes cached -- skip")
        return None

    words = pd.read_csv(d / f"{ds}_model_words.csv")["word"].astype(str)
    postmean = pd.read_csv(d / f"{ds}_de_postmean.csv").to_numpy()
    lfsr = pd.read_csv(d / f"{ds}_de_lfsr.csv").to_numpy()
    L = pd.read_csv(d / f"{ds}_L.csv").to_numpy()
    cells = pd.read_csv(d / f"{ds}_cells.csv")["cell"].astype(str)
    if L.shape != (len(cells), K):
        raise ValueError(f"{ds}: L shape {L.shape} vs {len(cells)} cells")
    if postmean.shape[0] != len(words):
        raise ValueError(f"{ds}: DE rows {postmean.shape[0]} vs "
                         f"{len(words)} words")

    ttgs, ttg_up, ttg_down = TopicGeneFiltering(
        postmean, lfsr,
        lfc_up_th=0.5, lfc_down_th=-0.5,
        lfsr_up_th=0.001, lfsr_down_th=0.001)
    names = np.asarray(words)
    top_sorted = remove_U(ttgs, names)
    up_sorted = remove_U(ttg_up, names)
    down_sorted = remove_U(ttg_down, names)
    # remove_U returns sets (unordered in the official code); sort for a
    # deterministic gene order.
    top = [sorted(list(s)) for s in top_sorted]
    n_up = [len(s) for s in up_sorted]
    n_down = [len(s) for s in down_sorted]
    union = sorted({g for t in top for g in t})
    log(f"[{ds}] K={K}: DE genes/topic "
        f"{[len(t) for t in top]}; up {n_up}; down {n_down}; "
        f"union {len(union)}")

    np.savez_compressed(
        out, L=L.astype(np.float64),
        top_genes=np.array([np.array(t, dtype=object) for t in top],
                           dtype=object),
        n_up=np.asarray(n_up, dtype=np.int64),
        n_down=np.asarray(n_down, dtype=np.int64))
    pd.DataFrame(dict(topic=np.arange(K), n_up=n_up, n_down=n_down,
                      n_genes=[len(t) for t in top])).to_csv(
        d / f"{ds}_topic_genes.csv", index=False)
    with open(d / f"{ds}_topic_genes_meta.json", "w", encoding="utf-8") as fh:
        json.dump(dict(dataset=ds, K=K, n_words=int(len(words)),
                       union_topic_genes=int(len(union)),
                       per_topic=[len(t) for t in top],
                       filter="TopicGeneFiltering(0.5, -0.5, 1e-3, 1e-3) + "
                              "remove_U (official TopicVelo helpers)"),
                  fh, indent=2)
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", default=None,
                    choices=DATASETS)
    args = ap.parse_args()
    for ds in (args.dataset or DATASETS):
        with Tee(LOG / f"TopicVelo_topic_genes_{ds}.log"):
            log(f"command: topicvelo_02_topic_genes.py --dataset {ds}")
            build(ds)


if __name__ == "__main__":
    main()
