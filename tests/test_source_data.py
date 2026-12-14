#!/usr/bin/env python3
"""Validate the frozen source data shipped with the repository.

These tests are stdlib-only and do not import the analysis stack.  They check
that every figure panel has its source table, that the compact embedding
exports have the expected shape, and that the label tables use the public
column names.
"""
from __future__ import annotations

import csv
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Source tables read by the figure assembly code.
# ---------------------------------------------------------------------------
PANEL_FILES = {
    # Fig. 1
    "fig1.umap": "analysis/fig1/results/work/fig1_umap.csv",
    "fig1.cluster_counts": "analysis/fig1/results/work/fig1_cluster_counts.csv",
    "fig1.heat_long": "analysis/fig1/results/work/fig1_heat_long.csv",
    "fig1.heat_cells": "analysis/fig1/results/work/fig1_heat_cells.csv",
    "fig1.heat_groups": "analysis/fig1/results/work/fig1_heat_groups.csv",
    "fig1.scatter": "analysis/fig1/results/work/fig1_scatter.csv",
    "fig1.key_numbers": "analysis/fig1/results/work/fig1_key_numbers.csv",
    "fig1.feature": "analysis/fig1/results/work/fig1_feature.csv",
    "fig1.comparison": "analysis/fig1/results/work/fig1_comparison.csv",
    "fig1.ml_summary": "analysis/fig1/results/work/ml_comparison_summary.csv",
    "fig1.marker_panel": "analysis/fig1/results/tables/fig1_marker_panel.csv",
    "fig1.ml_comparison": "analysis/fig1/results/work_ml_c4/ml_comparison.csv",
    "fig1.ml_comparison_summary": (
        "analysis/fig1/results/work_ml_c4/ml_comparison_summary.csv"),
    "fig1.ml_run_stats": "analysis/fig1/results/work_ml_c4/ml_run_stats.csv",
    # Fig. 2
    "fig2.percell_umaps": "analysis/fig2/results/tables/fig2_percell_umaps.csv",
    "fig2.knn": "analysis/fig2/results/tables/fig2_knn_retention.csv",
    "fig2.moments": "analysis/fig2/results/tables/fig2_gene_moments.csv",
    "fig2.cluster_sizes": "analysis/fig2/results/tables/cluster_sizes.csv",
    "fig2.purity": "analysis/fig2/results/tables/fig2_umap_purity.csv",
    "fig2.results": "analysis/fig2/results/tables/fig2_results.csv",
    "fig2.e14_umap": (
        "analysis/fig2/results/tables/fig2_e14_heterogeneity_umap.csv"),
    "fig2.e14_heatmap": (
        "analysis/fig2/results/tables/fig2_e14_heterogeneity_heatmap.csv"),
    "fig2.e14_summary": (
        "analysis/fig2/results/tables/fig2_e14_cluster_summary.csv"),
    "fig2.denoise": "analysis/fig2/denoising/results/tables/fig3_summary.csv",
    "fig2.model_family": "analysis/model_family/tables/metrics_summary_wide.csv",
    # Fig. 3
    "fig3.results": "analysis/fig3/results/tables/fig3_results.csv",
    "fig3.ranks": "analysis/fig3/results/tables/fig3_rank_matrix.csv",
    "fig3.embedding": (
        "analysis/fig3/results/source_data/fig3a_umap_velocity.csv"),
    "fig3.transition": (
        "analysis/fig3/nasc/results/tables/transition_matrix_burstkin.csv"),
    "fig3.transition_counts": (
        "analysis/fig3/nasc/results/tables/transition_counts_burstkin.csv"),
    "fig3.key_edges": (
        "analysis/fig3/nasc/results/tables/key_edges_burstkin.csv"),
    "fig3.enrichment": (
        "analysis/fig3/nasc/results/tables/enrichment_burstkin.csv"),
    "fig3.cluster_summary": (
        "analysis/fig3/nasc/results/tables/cluster8_summary.csv"),
    "fig3.cluster_annotation": (
        "analysis/fig3/nasc/results/tables/cluster8_annotation.csv"),
    "fig3.paga_edges": (
        "analysis/fig3/nasc/tables/paga_edges_direction_t0.05.csv"),
    "fig3.paga_summary": (
        "analysis/fig3/nasc/tables/paga_direction_summary.csv"),
    "fig3.auc": "analysis/benchmark/tables/final/auc_by_dataset.csv",
    "fig3.cbdir": "analysis/benchmark/tables/final/cbdir_by_dataset.csv",
    "fig3.pooled": "analysis/benchmark/tables/final/pooled_macro.csv",
    "fig3.per_edge": "analysis/benchmark/tables/final/per_edge_scores.csv",
    "fig3.uncertainty": (
        "analysis/benchmark/tables/final/benchmark_uncertainty.csv"),
    # Fig. 4
    "fig4.results": "analysis/fig4/results/tables/fig4_results.csv",
    "fig4.methods": "analysis/fig4/results/tables/fig4_methods.csv",
    "fig4.tiers": "analysis/fig4/results/tables/fig4_known_edges_by_tier.csv",
    "fig4.candidates": "analysis/fig4/results/tables/fig4_candidate_edges.csv",
    "fig4.embedding": (
        "analysis/fig4/results/source_data/fig4ab_umap.csv"),
    "fig4.bootstrap": (
        "analysis/fig4/validation/tables/known_edge_bootstrap.csv"),
    "fig4.robustness": (
        "analysis/fig4/validation/tables/candidate_edge_robustness.json"),
    "fig4.truth": "analysis/paga_truth/tables/edge_truth_54.csv",
    "fig4.calls": "analysis/paga_truth/tables/paga54_unified_calls.csv",
    "fig4.scores": "analysis/paga_truth/tables/paga54_unified_scores.csv",
    "fig4.edge_auc": "analysis/paga_truth/tables/paga54_edge_auc.csv",
    "fig4.native_metrics": (
        "analysis/sub300_native/tables/method_metrics_native.csv"),
    "fig4.native_calls": (
        "analysis/sub300_native/tables/paga54_native.csv"),
    "fig4.stage_counts": (
        "analysis/sub300_native/tables/stage_celltype_counts_full.csv"),
    # Fig. 5
    "fig5.qc_percell": (
        "analysis/fig5/results/tables/fig5_qc_percell_methods.csv"),
    "fig5.mem_edges": "analysis/fig5/results/tables/fig5_mem18_edges.csv",
    "fig5.mem_methods": "analysis/fig5/results/tables/fig5_mem18_methods.csv",
    "fig5.fairness": "analysis/fig5/results/tables/fig5_mem18_fairness.csv",
    "fig5.controls": (
        "analysis/fig5/results/tables/fig5_controls_summary_all.csv"),
    "fig5.edges": "analysis/fig5/results/tables/fig5_edges.csv",
    "fig5.roc": "analysis/fig5/results/tables/fig5_roc_auc.csv",
    "fig5.direction": "analysis/fig5/results/tables/direction_edges.csv",
    "fig5.similarity": (
        "analysis/fig5/results/tables/velocity_direction_similarity.csv"),
    "fig5.zone_edges": (
        "analysis/fig5/results/tables/fig5_zone_source_edges.csv"),
    "fig5.zone_matrix": (
        "analysis/fig5/results/tables/fig5_zone_source_matrix.csv"),
    "fig5.embedding": (
        "analysis/fig5/results/source_data/fig5a_umap_velocity.csv"),
    "fig5.labels": "analysis/fig5/annotation/cell_labels.csv",
    "fig5.clusters": "analysis/fig5/annotation/annotation_clusters.csv",
    "fig5.state_labels": (
        "analysis/fig5/root_velo/inputs/state_labels.csv"),
    "fig5.cell_annotation": (
        "analysis/fig5/root_velo/inputs/cell_annotation.csv"),
    # S8
    "s8.stage": (
        "analysis/full_atlas/tables/stage_composition_full_vs_sub300.csv"),
    "s8.celltype": (
        "analysis/full_atlas/tables/celltype_composition_full_vs_sub300.csv"),
    "s8.known29": "analysis/full_atlas/tables/known29_full_vs_sub300.csv",
    "s8.concordance": (
        "analysis/full_atlas/tables/known29_status_concordance.csv"),
    "s8.headline": "analysis/full_atlas/tables/full_atlas_headline.csv",
    # S5
    "s5.plan": (
        "analysis/cellrank_gastrulation/results/tables/cellrank_plan.csv"),
    "s5.summary": (
        "analysis/cellrank_gastrulation/results/tables/cellrank_summary.csv"),
    "s5.unified": (
        "analysis/cellrank_gastrulation/results/tables/"
        "cellrank_unified_truth_scores.csv"),
    "s5.direct": (
        "analysis/cellrank_gastrulation/results/tables/cellrank_vs_direct.csv"),
    "s5.common_native": (
        "analysis/cellrank_gastrulation/results/tables/"
        "cellrank_common_vs_native.csv"),
    # S6
    "s6.plan": (
        "analysis/cellrank_arabidopsis/results/tables/cellrank_plan.csv"),
    "s6.summary": (
        "analysis/cellrank_arabidopsis/results/tables/cellrank_summary.csv"),
    "s6.direct": (
        "analysis/cellrank_arabidopsis/results/tables/"
        "cellrank_vs_direct.csv"),
    "s6.common_native": (
        "analysis/cellrank_arabidopsis/results/tables/"
        "cellrank_common_vs_native.csv"),
    # S7
    "s7.recovery": "analysis/identifiability/tables/recovery.csv",
    "s7.scatter": "analysis/identifiability/tables/scatter.csv",
    "s7.runtime": "analysis/identifiability/tables/runtime_summary.csv",
    "s7.stages": "analysis/identifiability/tables/runtime_stages.csv",
    # S2
    "s2.4su": "analysis/burst_agreement/tables/burst_agreement_4su.csv",
    "s2.summary": (
        "analysis/burst_agreement/tables/burst_agreement_summary_raw_rb.csv"),
}

COMPACT = {
    "analysis/fig3/results/source_data/fig3a_umap_velocity.csv": (
        8789,
        ["barcode", "umap1", "umap2", "velocity_umap1", "velocity_umap2",
         "cluster"],
    ),
    "analysis/fig4/results/source_data/fig4ab_umap.csv": (
        35605,
        ["cell_id", "umap1", "umap2", "velocity_umap1", "velocity_umap2",
         "cell_type", "stage"],
    ),
    "analysis/fig5/results/source_data/fig5a_umap_velocity.csv": (
        5475,
        ["barcode", "umap1", "umap2", "velocity_umap1", "velocity_umap2",
         "leiden", "cell_type", "major_type", "zone", "dpt", "lineage"],
    ),
}

LABEL_HEADERS = {
    "analysis/fig5/annotation/cell_labels.csv":
        ["barcode", "leiden", "cell_type", "major_type"],
    "analysis/fig5/annotation/annotation_clusters.csv":
        ["cluster", "n_cells", "cell_type", "major_type", "ers_z_median",
         "ers_z_mean", "ers_state", "note"],
    "analysis/fig5/root_velo/inputs/state_labels.csv":
        ["barcode", "cell_type", "lineage"],
    "analysis/fig5/root_velo/inputs/cell_annotation.csv":
        ["barcode", "zone", "dpt_pseudotime", "qc_score", "cell_type"],
}

NATIVE_METHODS = [
    "scVelo_stochastic", "scVelo_deterministic", "scVelo_dynamical",
    "velocyto", "UniTVelo", "cell2fate", "TopicVelo",
]
FIG4_METHODS = ["BurstKin_2935"] + NATIVE_METHODS


def _read_header(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        return next(csv.reader(handle))


def _read_rows(path: Path) -> list[list[str]]:
    with path.open(newline="") as handle:
        return list(csv.reader(handle))


class SourceDataTests(unittest.TestCase):
    def test_panel_source_files_exist(self):
        missing = [rel for rel in PANEL_FILES.values()
                   if not (ROOT / rel).is_file()]
        self.assertEqual(missing, [], f"missing source data: {missing}")

    def test_csv_files_are_parseable_and_have_headers(self):
        for path in sorted(ROOT.glob("analysis/**/*.csv")):
            with self.subTest(path=str(path.relative_to(ROOT))):
                header = _read_header(path)
                self.assertTrue(header, "empty CSV header")
                self.assertTrue(
                    all(not field.startswith("v") or not field[1:2].isdigit()
                        for field in header),
                    f"versioned column in {path}",
                )

    def test_compact_embedding_row_counts_and_headers(self):
        for rel, (n_rows, header) in COMPACT.items():
            path = ROOT / rel
            with self.subTest(path=rel):
                rows = _read_rows(path)
                self.assertEqual(rows[0], header, f"{rel}: header mismatch")
                self.assertEqual(len(rows) - 1, n_rows,
                                 f"{rel}: row count mismatch")

    def test_label_headers_are_public(self):
        for rel, expected in LABEL_HEADERS.items():
            with self.subTest(path=rel):
                self.assertEqual(_read_header(ROOT / rel), expected)

    def test_native_method_set(self):
        path = (ROOT / "analysis/sub300_native/tables/"
                "method_metrics_native.csv")
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["method"] for row in rows], NATIVE_METHODS)

    def test_fig4_method_set_and_sources(self):
        path = ROOT / "analysis/fig4/results/tables/fig4_methods.csv"
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["method"] for row in rows], FIG4_METHODS)
        for row in rows:
            expected = ("edge_protocol" if row["method"] == "BurstKin_2935"
                        else "sub300_native")
            self.assertEqual(row["source"], expected, row["method"])

    def test_top_level_files(self):
        for name in ("README.md", "REPRODUCE.md", "LICENSE", "Dockerfile",
                     "analysis/sub300_native/NATIVE_RUNS.md",
                     "analysis/si_figures/make_si_figures.py",
                     "analysis/figures/export_embedding_source.py",
                     "analysis/denoising_preprocess/scripts/run_all.py",
                     "analysis/denoising_preprocess/data/MANIFEST.csv"):
            self.assertTrue((ROOT / name).is_file(), name)

    def test_preprocessing_manifest(self):
        path = ROOT / "analysis/denoising_preprocess/data/MANIFEST.csv"
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        datasets = {row["dataset"] for row in rows}
        self.assertEqual(datasets,
                         {"nasc", "e14", "pbmc", "pancreas", "mouse", "human"})
        self.assertNotIn("melanoma", datasets)


if __name__ == "__main__":
    unittest.main()
