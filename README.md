# Kaggle Competition

This repository contains two Kaggle projects. Novartis ranks patients by progression risk. Santa 2026 searches for short programs that solve arithmetic puzzles.

| Competition | Implementation | Result |
| --- | --- | --- |
| [Novartis](https://www.kaggle.com/competitions/novartis-breastcancer) | [Training and validation](novartis-breast-cancer/README.md) · [Notebook](novartis-breast-cancer/novartis.ipynb) | V3 scored [0.70 on the public leaderboard](novartis-breast-cancer/versions/V3/cloud/score.json). Higher is better. |
| [Santa 2026](https://www.kaggle.com/competitions/santa-2026) | [Python solvers](santa-2026/src/) · [Rust search algorithms](santa-2026/rust/) · [Design notes](santa-2026/notes/) | [best.csv](santa-2026/subs/best.csv) passed local validation with 144,155 instructions. Lower is better. |

## Getting started

On Linux, install Git and uv. Accept the rules on the relevant Kaggle competition page and download the data for the project you want to run.

```bash
git clone https://github.com/ruoyeruolan/kaggle-competition.git
cd kaggle-competition
uv sync --locked
```

Start each example from the repository root.

### Santa 2026

Extract the competition archive into `santa-2026/data/raw/`. You can validate the saved solution without compiling Rust.

```bash
cd santa-2026
uv run --locked python -I src/validate.py data/raw/puzzles.csv subs/best.csv
```

Expect `VALID score 144155`. To generate solutions, start with the [greedy baseline](santa-2026/src/greedy.py). The [merge script](santa-2026/src/merge_best.py) selects the shortest valid program for each puzzle. Batch runs require memory limits. See the [build and run instructions](santa-2026/CLAUDE.md#environment-and-commands).

### Novartis

Extract the competition data into `novartis-breast-cancer/data/`, keeping `train.csv`, `test.csv` and the accompanying directories together.

```bash
cd novartis-breast-cancer
uv run --locked python train.py
uv run --locked python check.py
```

The model uses records through treatment day 99. The checks cover features, scoring and submission format. Run the notebook on Kaggle for an official submission. The [version archive](novartis-breast-cancer/versions/) documents the experiments from V1 to V4.

## Shared Python environment

Santa 2026, Novartis V3, V4 and the optional TabPFN experiment share the root `.venv`. uv reads Python 3.12.14 from [.python-version](.python-version) and installs dependencies from [uv.lock](uv.lock). From either project directory, `uv run --locked python` finds the root [pyproject.toml](pyproject.toml). Select the root `.venv/bin/python` in your editor.

Use `uv add PACKAGE` or `uv remove PACKAGE` at the repository root. Commit both `pyproject.toml` and `uv.lock`. Run `uv sync --locked` after pulling dependency changes.

[Novartis V4](novartis-breast-cancer/versions/V4/README.md#local-reproduction) uses scikit-survival 0.28.0 with scikit-learn 1.9.1. TabPFN 10.5.0 runs with the same NumPy and pandas versions as V3. The shared installation includes PyTorch and can download several gigabytes of GPU libraries on Linux. Only the optional TabPFN script requires a CUDA device and local model weights.

The repository excludes competition data, virtual environments, build artifacts, Novartis `outputs/` directories and the V4 offline dependency archive. Some historical instructions and checksums refer to those local files.
