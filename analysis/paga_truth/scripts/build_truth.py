#!/usr/bin/env python3
"""Build the unified PAGA54 truth table for gastrulation.

The truth table is derived only from literature/marker/atlas curation and
full-atlas stage composition.  No velocity field, transition matrix,
CellRank output or method ranking is read or used.

Roles:
    primary   29 curated known edges (all literature-supported)
    excluded  25 edges without a truth direction
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PKG = HERE.parents[1]
INPUTS = HERE / "inputs"
TABLES = HERE / "tables"
LOGS = HERE / "logs"
SRC_CUR = INPUTS / "curated_edges.csv"
SRC_STAGE = INPUTS / "edge_table_54.csv"
for _d in (INPUTS, TABLES, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

STAGE_AGAINST = 0.65
DECISIVE = {"STRICT", "LOOSE_ONLY"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    # Keep a stable copy under analysis/ instead of reading tmp/ at run time.
    cur_copy = INPUTS / "curated_edges.csv"
    stage_copy = INPUTS / "edge_table_54.csv"
    if cur_copy.resolve() != SRC_CUR.resolve():
        shutil.copy2(SRC_CUR, cur_copy)
    if stage_copy.resolve() != SRC_STAGE.resolve():
        shutil.copy2(SRC_STAGE, stage_copy)

    cur = pd.read_csv(cur_copy)
    stage = pd.read_csv(stage_copy)

    if len(cur) != 54 or len(stage) != 54:
        raise RuntimeError("expected 54 curated and 54 stage rows")
    if not cur["edge_id"].tolist() == list(range(1, 55)):
        raise RuntimeError("curated edge_id is not 1..54")
    if not stage["edge_id"].tolist() == list(range(1, 55)):
        raise RuntimeError("stage edge_id is not 1..54")
    if not (cur[["a", "b"]].values == stage[["a", "b"]].values).all():
        raise RuntimeError("curated and stage edge order differ")

    tier = cur["tier"].astype(str)
    # All curated known edges are one primary set; edges without a truth
    # direction remain excluded.
    role = np.where(
        tier.eq("T1") | (tier.eq("T2") & cur["in_t2_known"].astype(bool)),
        "primary",
        "excluded",
    )

    truth = pd.DataFrame({
        "edge_id": cur["edge_id"],
        "a": cur["a"],
        "b": cur["b"],
        "tier": tier,
        "role": role,
        "truth_src": cur["curated_src"],
        "truth_dst": cur["curated_dst"],
        "citation": cur["citation"].fillna(""),
        "note": cur["notes"].fillna(""),
    })

    stage_by_edge = stage.set_index("edge_id")
    truth["stage_auc_ab"] = truth["edge_id"].map(stage_by_edge["auc_ab"])
    truth["stage_decisive"] = truth["edge_id"].map(
        stage_by_edge["set_category"]).isin(DECISIVE)

    is_truth = truth["role"].eq("primary")
    if truth.loc[is_truth, ["truth_src", "truth_dst"]].isna().any().any():
        raise RuntimeError("primary edge missing curated direction")
    if truth.loc[~is_truth, ["truth_src", "truth_dst"]].notna().any().any():
        raise RuntimeError("negative/excluded edge has a truth direction")

    truth["truth_direction"] = ""
    truth["truth_source"] = "none"
    truth["stage_auc_oriented"] = np.nan
    truth["stage_against"] = ""
    for i, row in truth.iterrows():
        if not is_truth.iloc[i]:
            continue
        src, dst = row["truth_src"], row["truth_dst"]
        auc = float(row["stage_auc_ab"])
        if (src, dst) == (row["a"], row["b"]):
            auc_oriented = auc
        elif (src, dst) == (row["b"], row["a"]):
            auc_oriented = 1.0 - auc
        else:
            raise RuntimeError(f"edge {row['edge_id']}: truth not an endpoint pair")
        truth.at[i, "truth_direction"] = f"{src} -> {dst}"
        truth.at[i, "truth_source"] = "literature"
        truth.at[i, "stage_auc_oriented"] = auc_oriented
        truth.at[i, "stage_against"] = bool(auc_oriented >= STAGE_AGAINST)

    counts = truth["role"].value_counts().to_dict()
    if counts != {"primary": 29, "excluded": 25}:
        raise RuntimeError(f"unexpected role counts: {counts}")
    if int(truth["stage_decisive"].sum()) != 33:
        raise RuntimeError("expected 33 stage-decisive edges")

    cols = [
        "edge_id", "a", "b", "role", "truth_src", "truth_dst",
        "truth_direction", "truth_source", "stage_auc_oriented",
        "stage_decisive", "stage_against", "citation", "note",
    ]
    out = truth[cols].copy()
    out.to_csv(TABLES / "edge_truth_54.csv", index=False)

    axis = stage[["edge_id", "a", "b", "auc_ab", "set_category"]].copy()
    axis["stage_decisive"] = axis["set_category"].isin(DECISIVE)
    axis.to_csv(TABLES / "stage_axis_54.csv", index=False)

    manifest = {
        "no_velocity_used": True,
        "source": {
            "curated_edges": str(SRC_CUR),
            "curated_edges_sha256": sha256(SRC_CUR),
            "edge_table_54": str(SRC_STAGE),
            "edge_table_54_sha256": sha256(SRC_STAGE),
        },
        "copy": {
            "curated_edges": str(cur_copy),
            "curated_edges_sha256": sha256(cur_copy),
            "edge_table_54": str(stage_copy),
            "edge_table_54_sha256": sha256(stage_copy),
        },
        "role_counts": counts,
        "stage_decisive": int(truth["stage_decisive"].sum()),
        "stage_against_convention": STAGE_AGAINST,
        "stage_note": "auc_ab = P(a later than b); stage_dir labels are not used",
    }
    (INPUTS / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print("wrote", TABLES / "edge_truth_54.csv")
    print("roles:", counts)
    print("stage_decisive:", int(truth["stage_decisive"].sum()))
    print("truth edges stage_against:",
          int(truth.loc[is_truth, "stage_against"].astype(bool).sum()))


if __name__ == "__main__":
    main()
