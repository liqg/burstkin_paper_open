# Reproduction map

Every main-figure panel and supplementary figure has (i) a plotting or
assembly script in this repository and (ii) a small source-data file.  Raw or
processed expression matrices, `.npz` velocity fields, model checkpoints and
caches are **not distributed**.  They are only needed to regenerate the
source tables from raw data; the included tables are sufficient to redraw
every panel.

Conventions:

- `analysis/<figure>/figures/` is the output directory for figure images.
- `analysis/si_figures/figures/` is the output directory for S1-S8.
- `fig3a_umap_velocity.csv`, `fig4ab_umap.csv` and
  `fig5a_umap_velocity.csv` are compact per-cell exports (barcode, UMAP,
  velocity_umap, labels).  They were produced once with
  `analysis/figures/export_embedding_source.py` from the frozen field
  objects; the script is included for provenance and accepts those objects
  through `--field`.

## Preprocessing

The unified preprocessing that builds the processed representation datasets
is included:

```bash
python3 analysis/denoising_preprocess/scripts/run_all.py --datasets all
```

Inputs are the raw count files listed in
`analysis/denoising_preprocess/data/MANIFEST.csv`; set `BURSTKIN_DATA` to the
directory that contains `download/`, `rawdata/` and `database/` (default: the
repository root).  Outputs are `results/processed/*.h5ad`,
`results/universe/*.csv` and `data/MANIFEST.csv`.  The processed objects and
per-dataset QC tables are not distributed.

## Main figures

### Fig. 1 - NASC-seq2 representation and ML comparison

| panel | code | required input | expected output |
| --- | --- | --- | --- |
| 1a | `analysis/fig1/scripts/06_fig1_plot.R` | `fig1/results/work/fig1_umap.csv`, `fig1_cluster_counts.csv` | `Fig1.png`, `Fig1.pdf` |
| 1b | same | `fig1/results/tables/fig1_marker_panel.csv`, `fig1_heat_long.csv`, `fig1_heat_cells.csv`, `fig1_heat_groups.csv` | same |
| 1c | same | `fig1/results/work/fig1_scatter.csv` | same |
| 1d | same | `fig1/results/work/fig1_feature.csv` | same |
| 1e,f | same | `fig1_comparison.csv`, `work_ml_c4/ml_comparison.csv`, `ml_comparison_summary.csv`, `ml_run_stats.csv` | same |
| run all | `analysis/fig1/scripts/run_all.sh` | `01_build_cluster8.py` output plus the prepared ML tables | `Fig1.png`, `Fig1.pdf` |

Panels e/f use the C4 refit in `results/work_ml_c4`.  The script does not
retrain the ML model.

### Fig. 2 - representation, denoising controls and model family

| panel | code | required input | expected output |
| --- | --- | --- | --- |
| 2a-e | `analysis/fig2/scripts/assemble_fig2.py` | `fig2/results/tables/fig2_*` | `Fig2_merged.png`, `Fig2_merged.pdf` |
| 2b | same | `fig2_percell_umaps.csv`, `fig2_umap_purity.csv` | same |
| 2c | same | `fig2_knn_retention.csv` | same |
| 2d,e | same | `fig2_gene_moments.csv` | same |
| 2f,g | same | `fig2/denoising/results/tables/fig3_summary.csv` | same |
| 2h | same | `analysis/model_family/tables/metrics_summary_wide.csv` | same |
| regenerate 2a-e | `analysis/fig2/scripts/01_compute_representation.py`, `02_e14_heterogeneity.py` | processed NASC/E14 objects | source tables |
| regenerate 2f,g | `analysis/fig2/denoising/scripts/run_all.sh` | counts, NB2D parameters, universe | `fig3_summary.csv` |
| regenerate 2h | `analysis/model_family/scripts/run_batch.sh` | processed E14/NASC objects | `metrics_summary_wide.csv` |

### Fig. 3 - NASC velocity and five-dataset benchmark

| panel | code | required input | expected output |
| --- | --- | --- | --- |
| 3a | `analysis/fig3/scripts/assemble_fig3.py` via `analysis/fig3/nasc/scripts/09_fig3_nasc.py` | `analysis/fig3/results/source_data/fig3a_umap_velocity.csv` | `Fig3.png`, `Fig3.pdf` |
| 3b | same | `fig3/nasc/results/tables/transition_matrix_burstkin.csv`, `fig3/nasc/tables/paga_edges_direction_t0.05.csv` | same |
| 3c-f | same | `fig3/results/tables/fig3_rank_matrix.csv`, `fig3_results.csv`, `benchmark/tables/final/{auc_by_dataset,cbdir_by_dataset,pooled_macro,per_edge_scores,benchmark_uncertainty}.csv` | same |
| regenerate 3a,b | `analysis/fig3/nasc/scripts/01_build_input.py` -> `04_evaluate.py`, `07_paga_direction.py`, `09_fig3_nasc.py` | NASC new/old count tables | field, tables |
| regenerate 3c-f | `analysis/benchmark/scripts/phase1_burstkin.py`, `aggregate_final.py`, `08_benchmark_uncertainty.py` | five benchmark datasets | `benchmark/tables/final/` |

The Fig. 3a CSV stores the unbroken UMAP; the panel applies the documented
display-only compression of the empty x band at render time.

### Fig. 4 - gastrulation edges and native methods

| panel | code | required input | expected output |
| --- | --- | --- | --- |
| 4a,b | `analysis/fig4/scripts/assemble_fig4_known.py` via `fig4_common.py` | `analysis/fig4/results/source_data/fig4ab_umap.csv` | `Fig4.png`, `Fig4.pdf` |
| 4c | same | `analysis/paga_truth/tables/paga54_unified_calls.csv`, `analysis/sub300_native/tables/stage_celltype_counts_full.csv` | same |
| 4d | same | `analysis/fig4/validation/tables/known_edge_bootstrap.csv`, `fig4/results/tables/fig4_known_edges_by_tier.csv` | same |
| 4e | same | `fig4/results/tables/fig4_methods.csv`, `sub300_native/tables/method_metrics_native.csv`, `paga54_native.csv` | same |
| 4f | same | `fig4/results/tables/fig4_candidate_edges.csv`, `fig4/validation/tables/candidate_edge_robustness.json` | same |
| regenerate 4c,d | `analysis/paga_truth/run_all.sh` | `inputs/curated_edges.csv`, `inputs/edge_table_54.csv` | `tables/edge_truth_54.csv`, `paga54_*` |
| regenerate 4d | `analysis/fig4/validation/scripts/07_known_edge_bootstrap.py` | sub300 field or source calls | `known_edge_bootstrap.csv` |
| regenerate 4e | `analysis/sub300_native/NATIVE_RUNS.md` | native run tables | `method_metrics_native.csv`, `paga54_native.csv` |

### Fig. 5 - Arabidopsis root

| panel | code | required input | expected output |
| --- | --- | --- | --- |
| 5a | `analysis/fig5/scripts/assemble_fig5_final.py` | `fig5/results/source_data/fig5a_umap_velocity.csv`, `fig5/annotation/cell_labels.csv` | `Fig5.png`, `Fig5.pdf` |
| 5b | same | `fig5/results/tables/fig5_qc_percell_methods.csv` | same |
| 5c | same | `fig5_mem18_edges.csv`, `fig5/root_velo/inputs/cell_annotation.csv` (DPT) | same |
| 5d | same | `fig5_qc_percell_methods.csv` | same |
| 5e | same | `fig5_mem18_edges.csv`, `fig5_mem18_methods.csv` | same |
| 5f | same | `fig5_controls_summary_all.csv` | same |
| 5g | same | `fig5_mem18_fairness.csv`, `fig5_zone_source_edges.csv`, `fig5_zone_source_matrix.csv` | same |
| regenerate labels | not included | - | `annotation/cell_labels.csv`, `annotation_clusters.csv` |
| regenerate panel a | `analysis/fig5/scripts/predict_root.py` | root preprocessed object, `cell_annotation.csv` | field `.npz` |
| regenerate 5b,d | `analysis/fig5/scripts/run_qc_controls.py`, `run_gene_identity_controls.py`, `run_controls_ablation.py` | root field, labels | control tables |
| regenerate 5g | `analysis/fig5/scripts/17_zone_source_fairness.py` | root field, labels, zone annotation | zone tables |
| S4 code | `analysis/fig5/scripts/fig5_roc_thresholds.py` | `fig5_mem18_edges.csv` | `fig5_roc_auc.csv` |

The annotation rebuild is not included.  Only the final label tables are
shipped.

## Supplementary figures

`analysis/si_figures/make_si_figures.py` writes all eight supplementary
figures.  It runs from the repository root and accepts `--out` to redirect
the output.

| figure | source table(s) | output |
| --- | --- | --- |
| S1 | `fig2/results/tables/fig2_e14_heterogeneity_{umap,heatmap,cluster_summary}.csv` | `SuppFig_S1_e14_heterogeneity.{png,pdf}` |
| S2 | `burst_agreement/tables/{burst_agreement_4su,burst_agreement_summary_raw_rb}.csv` | `SuppFig_S2_burst_agreement.{png,pdf}` |
| S3 | `benchmark/tables/final/{auc_by_dataset,cbdir_by_dataset,pooled_macro}.csv` | `SuppFig_S3_benchmark_detail.{png,pdf}` |
| S4 | `fig5/results/tables/fig5_mem18_edges.csv` (with `fig5/scripts/fig5_status_rule.py`) | `SuppFig_S4_root_roc.{png,pdf}` |
| S5 | `cellrank_gastrulation/results/tables/cellrank_summary.csv` | `SuppFig_S5_cellrank_gastrulation.{png,pdf}` |
| S6 | `cellrank_arabidopsis/results/tables/cellrank_summary.csv` | `SuppFig_S6_cellrank_arabidopsis.{png,pdf}` |
| S7 | `identifiability/tables/{recovery,scatter,runtime_summary,runtime_stages}.csv` | `SuppFig_S7_identifiability.{png,pdf}` |
| S8 | `full_atlas/tables/{stage_composition_full_vs_sub300,celltype_composition_full_vs_sub300,known29_full_vs_sub300}.csv` | `SuppFig_S8_gastrulation_full.{png,pdf}` |

CellRank native-graph regeneration additionally requires the native-method
field objects and the native runner code, which are not included.  The frozen
`cellrank_*` tables are the source data for S5 and S6.

## Not distributed

- raw and processed expression matrices (`.h5ad`, `.loom`, `.mtx`);
- BurstKin field objects and caches (`.npz`, `.npz`/`.npy` graph and moment
  caches);
- trained model checkpoints (`.pt`, `.pkl`, `.rds`);
- large intermediate objects under `tmp/`, `cache/` and `results/matrices/`;
- manuscript and Supplementary Information text.

The preprocessing scripts are included under
`analysis/denoising_preprocess`; raw downloads are not distributed.  The
frozen source tables are sufficient to redraw every figure without the raw
inputs.

The scripts that regenerate these objects document their expected input
paths in the file header.  Put public downloads under `download/` at the
repository root, or set the environment variables named in the scripts
(`BURSTKIN_DATA`, `BURSTKIN_SRC`, `GENCODE_GTF`, `ROOT_PRE_H5AD` and the
`SUB300_*` variables in `cellrank_gastrulation`).

## Tests

The unit checks are stdlib-only and verify the source-data contract and the
public surface of the repository:

```bash
python3 -m unittest discover -s tests -v
```

The optional integration test renders S1-S8 and Fig. 1-5 from the included
source data and needs the full runtime:

```bash
BURSTKIN_INTEGRATION=1 python3 -m unittest tests.test_figure_smoke -v
```

The same checks are available through `bash tests/run_tests.sh` and
`bash tests/run_tests.sh --integration`.
