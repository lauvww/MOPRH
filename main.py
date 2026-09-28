"""PRISM single entry point.

Two modes, one runner:

    python main.py run --exp E01
    python main.py compare E00 E01

`run` plans every mask in the experiment's dataset with the resolved settings
and writes exactly four artifacts under results/<exp>/runs/<run_id>/. It only
records numbers; it never emits a go/no-go or pass/fail verdict. `compare`
reads finished runs and prints a point-estimate difference table.

The program never imports Ground_SAM. It depends only on numpy / opencv /
scipy / scikit-image / PyYAML.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_PARENT = str(Path(__file__).resolve().parent.parent)
if _REPO_PARENT not in sys.path:
    sys.path.insert(0, _REPO_PARENT)

from PRISM.runtime.compare import compare_experiments  # noqa: E402
from PRISM.runtime.runner import run_experiment  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prism", description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    run = sub.add_parser("run", help="Plan one experiment and record its metrics.")
    run.add_argument("--exp", required=True, help="Experiment id, e.g. E01")
    run.add_argument("--config-dir", default=None, help="Override config directory")
    run.add_argument("--run-id", default="", help="Optional run id override")
    run.add_argument("--limit", type=int, default=-1, help="Max images (debug)")
    run.add_argument("--log-level", default="INFO")

    compare = sub.add_parser("compare", help="Print a difference table across runs.")
    compare.add_argument("exp_ids", nargs="+", help="Experiment ids to compare")
    compare.add_argument("--config-dir", default=None)
    compare.add_argument("--run-id", default="", help="Pin a specific run per exp")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo_root = Path(__file__).resolve().parent
    config_dir = Path(args.config_dir) if args.config_dir else repo_root / "config"

    if args.mode == "run":
        run_experiment(
            exp_id=args.exp,
            config_dir=config_dir,
            repo_root=repo_root,
            run_id=args.run_id or None,
            limit=args.limit,
            log_level=args.log_level,
        )
        return 0

    if args.mode == "compare":
        compare_experiments(
            exp_ids=args.exp_ids,
            repo_root=repo_root,
            run_id=args.run_id or None,
        )
        return 0

    raise ValueError(f"unknown mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
