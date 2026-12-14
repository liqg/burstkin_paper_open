# BurstKin paper repository

Analysis code and per-panel source data for the BurstKin manuscript.  The
repository covers the five main figures and eight supplementary figures.  It
does **not** contain manuscript text, raw or processed expression matrices,
model checkpoints or large field objects.

## What BurstKin is

BurstKin infers a per-cell, per-gene representation of transcriptional
bursting from the local neighbourhood distribution of expression.  The model
is a local negative-binomial representation with two fitted parameters
(`r`, `b`); effective burst coordinates (frequency, size and synthesis) are
derived from them and define the mean and variance used downstream.  The
representation is used here for denoising, velocity inference and
edge-direction scoring.  It is not a molecular parameter estimate; the
manuscript and its Methods define the effective quantities.

The `burstkin` package is developed separately at
<https://github.com/liqg/burstkin> and is installed in the runtime image at a
pinned commit.

## Repository layout

```
analysis/
  denoising_preprocess/ preprocessing for the representation datasets
  fig1/                 Fig. 1 code and source tables
  fig2/                 Fig. 2 code, source tables and denoising modules
  fig3/                 Fig. 3 NASC-seq2 code and source tables
  fig4/                 Fig. 4 code, validation tables and source data
  fig5/                 Fig. 5 Arabidopsis root code, labels and source data
  model_family/         Fig. 2h model-family ablation
  benchmark/            five-dataset velocity benchmark (Fig. 3c-f, S3)
  paga_truth/           PAGA54 truth sets (Fig. 4c,d)
  edge_protocol/        edge-direction protocol and zone evaluation (Fig. 4)
  sub300_native/        native-method comparison tables (Fig. 4c,e)
  full_atlas/           full-atlas sensitivity (S8)
  identifiability/      NB2D simulation recovery (S7)
  burst_agreement/      4sU agreement (S2)
  cellrank_gastrulation/ CellRank downstream comparison (S5)
  cellrank_arabidopsis/  CellRank downstream comparison (S6)
  scvelo_official/      official scVelo benchmark runs
  si_figures/           S1-S8 figure builder
  figures/              compact embedding source exporter
docker/                 pinned runtime
Dockerfile
REPRODUCE.md            figure -> code -> input -> output map
```

## Data access

Raw and processed expression matrices, `.npz` field objects, model
checkpoints and intermediate caches are **not distributed**.  They are large
and are regenerated from public datasets, not archived here.

Two kinds of data are included:

1. **Per-panel source data** (small CSV/JSON tables) under each analysis
   directory.  These are sufficient to redraw every panel without rerunning
   inference.
2. **Slim per-cell label tables** for the Arabidopsis root (`Fig. 5`):
   `analysis/fig5/annotation/cell_labels.csv`,
   `analysis/fig5/annotation/annotation_clusters.csv`,
   `analysis/fig5/root_velo/inputs/state_labels.csv` and
   `analysis/fig5/root_velo/inputs/cell_annotation.csv`.

To regenerate the large objects, place the public datasets described in the
manuscript under `download/` at the repository root and run the preprocessing
and downstream pipeline scripts.  Dataset-specific inputs are named in each
script header and in `REPRODUCE.md`.  The frozen source tables are sufficient
to redraw every figure without the raw inputs.

## Reproduce the figures

The runtime is pinned in `Dockerfile` (R 4.2.3, Python 3.11, CUDA PyTorch,
`burstkin` at a pinned commit).

```bash
docker/build.sh
docker/run.sh                       # interactive shell, repo at /workspace/burstkin_paper
```

Without Docker, install the packages in `docker/requirements.txt` (Python) and
`docker/R-packages.txt` (R), plus `burstkin` from GitHub.

Main figures:

```bash
python analysis/fig2/scripts/assemble_fig2.py
python analysis/fig3/scripts/assemble_fig3.py
python analysis/fig4/scripts/assemble_fig4_known.py
python analysis/fig5/scripts/assemble_fig5_final.py
bash   analysis/fig1/scripts/run_all.sh          # needs R for the final plot
```

Supplementary figures:

```bash
python analysis/si_figures/make_si_figures.py
```

Outputs are written to each analysis directory's `figures/` folder and, for
S1-S8, to `analysis/si_figures/figures/`.

Every figure script reads the included source tables when the large field
object is absent.  The field objects are only needed to regenerate the source
tables from raw data.  See `REPRODUCE.md` for the exact mapping.

## Tests

The repository ships a stdlib-only validation suite:

```bash
python3 -m unittest discover -s tests -v
```

It checks that every figure panel has its source table, that the compact
embedding exports have the expected shape, and that the public tree contains
no manuscript, raw/processed objects or internal absolute paths.

The optional figure smoke test renders Fig. 1-5 and S1-S8 from the included
source data and needs the full runtime:

```bash
BURSTKIN_INTEGRATION=1 python3 -m unittest tests.test_figure_smoke -v
```

## Package reference

- BurstKin: <https://github.com/liqg/burstkin>
- Runtime: `Dockerfile` and `docker/README.md`
- Native-method comparison: `analysis/sub300_native/NATIVE_RUNS.md`

## License

MIT.  See `LICENSE`.
