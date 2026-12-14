# Native-method comparison on the gastrulation atlas

## Purpose

This directory documents the native-method comparison on the 35,605-cell
subsampled gastrulation atlas.  The frozen tables here are the source data
for Fig. 4c,e and Supplementary Table S4.  Seven external velocity methods
were run with their own preprocessing, gene selection and native graph or
transition matrix; BurstKin was run on its common exact-30 graph.  The
comparison asks how the BurstKin representation behaves when every external
method is allowed to use its native pipeline rather than a shared one.

## Methods and versions

| method | version | run mode |
| --- | --- | --- |
| scVelo stochastic | 0.3.4 | `scv.tl.velocity(mode="stochastic")` |
| scVelo deterministic | 0.3.4 | `scv.tl.velocity(mode="deterministic")` |
| scVelo dynamical | 0.3.4 | `scv.tl.recover_dynamics` + `mode="dynamical"` |
| velocyto | 0.17.17 | residual model |
| UniTVelo | 0.2.5.2 | `run_model`, curve model |
| cell2fate | 0.1a0 | dynamical model |
| TopicVelo | in-house | topic model + burst inference |

## Per-method inputs

All methods start from the same 35,605 cells of the subsampled gastrulation
atlas (9 stages, 34 cell types) in the order of the frozen object.  The input
contains raw spliced/unspliced counts, cluster labels and stage labels.  No
method received BurstKin velocity genes, BurstKin moments or the BurstKin
graph as input.

| method | gene universe and preprocessing | graph / representation |
| --- | --- | --- |
| scVelo (all modes) | native `filter_genes(min_shared_counts=20)`; no HVG selection; 9,697 genes | PCA 30 components, 30-NN graph, moments(30, 30); native velocity graph |
| velocyto | no gene filter; full 25,608-gene universe; native fit mask R2 > 0.1 | PCA 30, kNN imputation k = 30, native residual velocity; evaluated on the common exact-30 graph |
| UniTVelo | `filter_genes(min_shared_counts=20)` + Seurat HVG 2,000 | PCA 30, 30-NN; VGENES = `basic`; UMAP from the native pipeline |
| cell2fate | `filter_genes(min_shared_counts=10)` + `normalize_total(1e4)` + `log1p` + Seurat dispersion top 2,000 | dynamical model; native latent module activations -> 30-NN -> UMAP |
| TopicVelo | `min_shared_counts=20` + Seurat HVG 2,000; topic top-30 gene union per topic | K = 20 topics; native cell transition matrix |
| BurstKin | current 2,935-gene field; common exact-30 graph | NB2D representation and BurstKin velocity graph |

## Per-method parameters

| method | parameters |
| --- | --- |
| scVelo stochastic | `n_jobs=16`, seed 0; `velocity_graph(n_jobs=16)` |
| scVelo deterministic | `n_jobs=16`, seed 0; `velocity_graph(n_jobs=16)` |
| scVelo dynamical | `recover_dynamics(n_jobs=16)`, seed 0; `velocity_graph(n_jobs=16)` |
| velocyto | `normalize(which="both")`; `perform_PCA(which="S_norm", n_components=30)`; `knn_imputation(k=30, pca_space=True)`; `fit_gammas()`; `predict_U()`; `calculate_velocity(kind="residual")` |
| UniTVelo | `VGENES="basic"`, `IROOT=None`, `FIT_OPTION="1"`, `GENERAL="Curve"`, `MAX_ITER=12000`, `GPU=0`, `normalize=False`; seed 0 |
| cell2fate | `Cell2fate_DynamicalModel(cluster_label="clusters")`; `train(max_epochs=500, lr=0.005)`; `export_posterior(num_samples=30, batch_size=2048, return_samples=False)`; seed 0 |
| TopicVelo | K = 20 topics, seed 111; topic fit 150 iterations; topic QC: 35th-percentile cells, 95th-percentile subsample, max count 1,000, max area 200,000; inference burn-in 50,000, 500,000 reactions, mean-field 50 |
| BurstKin | current NB2D field; exact-30 graph; E-ratio direction rule ratio >= 1.3 and abs(E_ab - E_ba) > 0.05 |

The direction-status rule applied to every method is: directed when the
enrichment ratio is at least 1.3 and the absolute difference exceeds 0.05;
otherwise undirected.  Correct/reverse follows the sign of `E_ab - E_ba`.

## Outputs

| file | contents |
| --- | --- |
| `tables/method_metrics_native.csv` | per-method gene counts, masks, 29-edge counts, PAGA54 directed counts, coherence, root status, runtime |
| `tables/paga54_native.csv` | per-edge calls for every method on the 54-edge PAGA truth set |
| `tables/stage_celltype_counts_full.csv` | full-atlas stage composition per cell type, used for the Fig. 4c node pies |

## Mapping to figures

| source table | downstream table | figure |
| --- | --- | --- |
| `tables/method_metrics_native.csv` | `analysis/fig4/results/tables/fig4_methods.csv` | Fig. 4e |
| `tables/paga54_native.csv` | `analysis/paga_truth/tables/paga54_unified_calls.csv` | Fig. 4c,d |
| `tables/stage_celltype_counts_full.csv` | - | Fig. 4c node pies |

## Not distributed

The sub300 `.h5ad` object, the BurstKin field `.npz`, the full-atlas `.npz`
and the exact-30 kNN cache are not distributed with this repository.  They
can be rebuilt from the public gastrulation atlas with the BurstKin package
and the scripts under `analysis/fig3`, `analysis/edge_protocol` and
`analysis/sub300_native`.  The frozen tables above are the authoritative
source data; they are the files the figures read.

## Code availability

The original scheduler and evaluator for these runs are not included.  The
frozen result tables and the per-method parameters above are sufficient to
audit every number in Fig. 4c,e and Supplementary Table S4.
