# PRISM

**Primitive Representation and Intelligent Selection for Manipulation**
面向机器人操作的原语表示与智能选择框架

PRISM turns a final binary dirt mask plus a tool calibration into an executable
cleaning trajectory. Instead of a single path representation it offers every
dirt target the same candidate set — skeleton traversal, contour following, and
area sweeps (serpentine / spiral) — and selects the winner under a normalized
multi-objective cost with cleaning coverage as a hard constraint. The output is
a compact motion-primitive program with a self-consistent audit, not a waypoint
cloud.

The pipeline is layered as **task representation → primitive → selection →
execution**.

## Self-contained

PRISM never imports Ground_SAM. It depends only on numpy /
opencv-contrib-python / scikit-image / PyYAML / Pillow. It receives an already-intersected final mask and
returns geometry in memory; it does not read upstream state or write the
production JSON.

## Usage

```bash
# Run one baseline (writes results/<exp>/runs/<run_id>/)
python main.py run --exp E00

# Compare finished runs (point-estimate difference table, no verdict)
python main.py compare E01 E00
```

A baseline is a single config file under `config/` that `extends: base.yaml`
and overrides only the `settings` that differ. There is exactly one runner;
new baselines never add code.

## Layout

```
config/    declarations (base.yaml + config-Exx-*.yaml)
data/      read-only input mask copies (data/mask_<upstream>/)
utils/     algorithm package (PRISM.utils.*, ten modules, one-way deps)
runtime/   thin orchestration: config_loader / runner / compare
main.py    single entry point
results/   per-run artifacts: config.yaml / provenance.json / per_image.csv / summary.json
tests/     golden-baseline contract test + unit tests
```

## Reproducibility

`tests/fixtures/golden_00c1387/` pins the exported geometry of 12 representative
masks from Ground_SAM commit `00c1387`. `tests/test_contract_golden.py` asserts
byte-for-byte field equality, so any accidental behavior drift during
refactoring is caught. Every run's `provenance.json` records the PRISM commit,
per-file input sha256, output sha256, and the full resolved settings.

See `AGENTS.md` for the engineering rules (single runner, experiment-as-data,
no in-algorithm branching, program records numbers but issues no verdict).
