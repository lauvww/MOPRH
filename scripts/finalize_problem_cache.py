"""Record the problem-cache hashes in the manifest without rebuilding anything.

``scripts/build_problem_cache.py`` builds and writes the pickles; this script
only reconciles ``MANIFEST.json`` with what is on disk, so an interrupted build
can be finished without re-deriving any geometry. An instance with no pickle
simply has no ``problem``/``problem_sha256`` entry, and the corpus then builds it
from the hash-verified task set on first use.

    ./.conda/bin/python scripts/finalize_problem_cache.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-sets", type=Path, default=_REPO_ROOT / "data" / "task_sets")
    args = parser.parse_args(argv)
    directory = args.task_sets
    manifest_path = directory / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    recorded = 0
    absent = []
    for item in manifest["instances"]:
        if item.get("empty"):
            continue
        relative = Path("problems") / f"{item['instance_id'].replace('/', '__')}.pkl"
        path = directory / relative
        if not path.is_file():
            item.pop("problem", None)
            item.pop("problem_sha256", None)
            item.pop("problem_bytes", None)
            absent.append(item["instance_id"])
            continue
        payload = path.read_bytes()
        item["problem"] = str(relative)
        item["problem_sha256"] = hashlib.sha256(payload).hexdigest()
        item["problem_bytes"] = len(payload)
        recorded += 1

    cache = manifest.setdefault("problem_cache", {})
    cache.update(
        {
            "kind": "pickled_decision_problem",
            "note": (
                "DecisionProblem built once from the task set and pickled; keyed by the "
                "task set's own hashes, so a regenerated or repacked task set "
                "invalidates it. Entries absent from this manifest are built on demand."
            ),
            "recorded_instances": recorded,
            "absent_instances": sorted(absent),
            "bytes": sum(
                int(item.get("problem_bytes", 0)) for item in manifest["instances"]
            ),
        }
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "recorded": recorded,
                "absent": sorted(absent),
                "bytes": cache["bytes"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
