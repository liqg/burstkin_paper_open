# Tests

The repository ships a small validation suite.  It does not download data and
does not run inference.

## Unit checks (stdlib only)

```bash
python3 -m unittest discover -s tests -v
```

- `test_source_data.py` verifies that every figure panel has its source table,
  checks the compact embedding row counts and headers, and checks the public
  label columns.
- `test_public_surface.py` verifies that the repository contains no manuscript
  tree, no raw/processed objects, no internal absolute paths and no
  analysis-level process notes.

## Figure smoke test (optional, full runtime)

```bash
BURSTKIN_INTEGRATION=1 python3 -m unittest tests.test_figure_smoke -v
```

This renders S1-S8 and Fig. 1-5 from the included source data.  It needs the
Python analysis stack (matplotlib, pandas, anndata, PIL) and R for Fig. 1.
Generated images are written to temporary or ignored `figures/` directories.

## Convenience

```bash
bash tests/run_tests.sh
bash tests/run_tests.sh --integration
```
