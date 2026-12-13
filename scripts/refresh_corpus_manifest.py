"""Refresh the corpus manifest from what is actually on disk.

Needed whenever the cached files are rewritten outside the generator (e.g. by
``scripts/compact_training_corpus.py``): the manifest pins each file's SHA-256 so
the corpus can refuse a stale cache, so the hashes must be re-derived from the
files themselves.

It also records two *measured* cost facts per instance, because they decide
whether an instance is usable in a training loop at all:

* ``npz_uncompressed_bytes`` -- how much the NPZ inflates to (the ZIP central
  directory states it, so this needs no decompression);
* ``npz_array_count`` -- one array per mask/polyline; reading an NPZ costs about
  0.5 ms per member, so this dominates load time for the big basins.

An instance whose archive exceeds ``--max-bytes`` or ``--max-arrays`` is kept in
the manifest but marked ``excluded`` with the reason. Excluding is recorded, never
silent: the split, the trainer and the report all read the same flag.

    ./.conda/bin/python scripts/refresh_corpus_manifest.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-sets", type=Path, default=_REPO_ROOT / "data" / "task_sets")
    parser.add_argument("--max-bytes", type=int, default=4 << 30, help="4 GiB inflated")
    parser.add_argument("--max-arrays", type=int, default=120_000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    directory = args.task_sets
    manifest_path = directory / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    changed = 0
    excluded = []
    for item in manifest["instances"]:
        json_path = directory / item["json"]
        npz_path = directory / item["npz"]
        item["json_sha256"] = _sha256(json_path)
        item["npz_sha256"] = _sha256(npz_path)
        with zipfile.ZipFile(npz_path) as archive:
            infos = archive.infolist()
            item["npz_array_count"] = len(infos)
            item["npz_uncompressed_bytes"] = int(sum(info.file_size for info in infos))
        reasons = []
        if item["npz_uncompressed_bytes"] > args.max_bytes:
            reasons.append(
                f"NPZ inflates to {item['npz_uncompressed_bytes'] / 1e9:.1f} GB "
                f"(budget {args.max_bytes / 1e9:.0f} GB)"
            )
        if item["npz_array_count"] > args.max_arrays:
            reasons.append(
                f"{item['npz_array_count']} NPZ members (budget {args.max_arrays}); "
                "reading costs ~0.5 ms each, so one load exceeds a minute"
            )
        item["excluded"] = bool(reasons)
        item["exclusion_reason"] = "; ".join(reasons)
        if reasons:
            excluded.append(item["instance_id"])
        changed += 1

    manifest["hash_refresh_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["excluded_instances"] = sorted(excluded)
    manifest["excluded_instance_count"] = len(excluded)
    manifest["instance_count"] = len(manifest["instances"])
    manifest["empty_instance_count"] = sum(1 for i in manifest["instances"] if i["empty"])
    manifest["usable_instance_count"] = sum(
        1 for i in manifest["instances"] if not i["empty"] and not i["excluded"]
    )
    print(
        json.dumps(
            {
                "refreshed": changed,
                "excluded": len(excluded),
                "excluded_ids": sorted(excluded),
                "usable": manifest["usable_instance_count"],
            },
            indent=2,
        )
    )
    if not args.dry_run:
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
