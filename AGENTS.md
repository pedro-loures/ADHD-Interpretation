# AGENTS.md

## Cursor Cloud specific instructions

### What this repo is

Single-package Python research code for interpretable ADHD (TDAH) classification using Explainable Boosting Machines (InterpretML). There is no HTTP API, Docker Compose, or database. End-to-end work means Python + on-disk clinical spreadsheets + optional Jupyter.

### Services

| Component | Required? | How to run |
|-----------|-----------|------------|
| Python 3 + pip deps | Yes | `pip install -r requirements.txt` |
| Clinical data files | Yes | Paths are hardcoded in `static_defines.py` (Windows-style backslash paths, cwd-relative on Linux) |
| `results/treated` and `results/analisys` | Yes if saving outputs | Created by `scripts/seed_dev_data.py` |
| Jupyter | Optional | `jupyter notebook interpretation_application.ipynb` |
| InterpretML `show()` UI | Optional | May start a local server (~port 7001) from notebooks |

### Data paths (non-obvious on Linux)

`static_defines.py` loads Excel/CSV at import time. Paths use backslashes; the NITIDA filename must be joined as `...\TDAH\` + `nitida....xlsx` (backslash before `nitida`), not `.../nitida` via `pathlib` `/`, or `read_excel` will not find the file.

For Cloud Agent VMs without the original UFMG/OneDrive datasets, run once from repo root:

```bash
python3 scripts/seed_dev_data.py
```

This writes **synthetic** data to the same paths the code expects. Replace with real files locally by updating paths in `static_defines.py` or mirroring files into those directories.

### Standard commands (from repo root)

```bash
pip install -r requirements.txt
python3 scripts/seed_dev_data.py          # first-time / after clean clone
python3 scripts/run_pipeline.py         # CLI equivalent of main notebook
export MPLBACKEND=Agg                   # headless matplotlib
jupyter nbconvert --execute interpretation_application.ipynb
```

### Lint / tests

The repository has no configured linter, pre-commit hooks, or automated test suite. Validation is: successful import of `static_defines`, then `scripts/run_pipeline.py` or the main notebook.

### pandas 3.x note

`treatment.treat_commas()` groups columns by dtype; mixed string/numeric columns can fail on pandas 3.x. Synthetic seed data keeps columns numeric; real Excel exports may need dtype cleanup if that line errors.

### interpret / feature selection

`feature_selection.select_most_important_atributes` calls `predict_and_contrib`, which was removed in InterpretML 0.7.x. `evaluate_models` (EBM train + metrics) works on current `interpret`. The full notebook may fail on the feature-selection cell until that code is updated for the new API.
