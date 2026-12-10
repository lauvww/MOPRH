# PRISM

**Primitive Representation and Intelligent Selection for Manipulation**
面向机器人操作的原语表示与智能选择框架

PRISM turns a final binary dirt mask plus a tool calibration into an executable
cleaning plan. It is split into two layers with a hard boundary between them:

* **Representation** (`utils/`) builds actionable targets and, for every
  target, a pool of structurally different candidate trajectories (skeleton
  traversal, contour following, area sweeps) plus one declared carrier route.
  It contains **no cost model, no ranking and no selection**.
* **Decision** (`system/`) consumes that pool: it scores candidates under the
  unified execution cost model, sequences the targets so physical footprints
  and transfers are shared rather than double-paid, simulates residue feedback,
  and evaluates any route set with one independent geometry.

The pipeline is layered as **task representation → candidate pool → joint
decision → execution**.

## Self-contained

PRISM never imports Ground_SAM. The representation layer depends only on numpy /
opencv-contrib-python / scikit-image / PyYAML / Pillow (`requirements.txt`). It
receives an already-intersected final mask and returns geometry in memory; it
does not read upstream state or write the production JSON.

The decision layer additionally uses PyTorch, only to read a learned ordering
policy's weights. Those weights are data, not code: the repository does not
import the training project that produced them.

## Environment

This repository carries its own conda environment; it never borrows another
project's.

```bash
# One-time setup (creates /070054/PRISM/.conda)
/070054/DevTools/miniconda/bin/conda env create --prefix ./.conda --file environment.yaml

# Every subsequent run uses the environment's interpreter directly
./.conda/bin/python main.py run --exp E00
./.conda/bin/python -m pytest tests
```

`.conda/` is git-ignored and deliberately not shared with any sibling project.

## Usage

```bash
# Run one experiment (writes results/<exp>/runs/<run_id>/)
./.conda/bin/python main.py run --exp E00

# Compare finished runs (point-estimate difference table, no verdict)
./.conda/bin/python main.py compare E01 E00
```

An experiment is a single config file under `config/` that `extends: base.yaml`
and overrides only the `settings` that differ. There is exactly one runner;
new experiments never add code.

## Layout

```
config/       declarations (base.yaml + config-Exx-*.yaml)
data/         read-only input mask copies (data/mask_<upstream>/)
utils/        representation: targets + candidate pools (PRISM.utils.*)
runtime/      thin orchestration: config_loader / runner / compare
system/       decision layer: cost, selection, joint sequencing, feedback
environment.yaml  project-local conda environment
main.py       single entry point
results/      per-run artifacts: config.yaml / provenance.json / per_image.csv / summary.json
tests/        golden-baseline contract test + unit tests
```

## Reproducibility

`tests/fixtures/golden_00c1387/` pins the exported geometry of 12 representative
masks from Ground_SAM commit `00c1387`. `tests/test_contract_golden.py` asserts
field-for-field equality, so accidental behavior drift during refactoring is
caught. Every run's `provenance.json` records the PRISM commit, per-file input
sha256, output sha256, and the full resolved settings.

See `AGENTS.md` for the engineering rules (single runner, experiment-as-data,
no in-algorithm branching, program records numbers but issues no verdict).
