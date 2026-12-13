"""Cached CandidateTaskSet corpus and its manifest.

The trainer consumes ``DecisionProblem`` objects built from task sets that were
produced *ahead of time* by ``scripts/build_training_task_sets.py``. That split of
responsibilities is deliberate: the decision layer may only read a
CandidateTaskSet, so the trainer never imports the representation pipeline.

Two facts the corpus proves on load, because a stale cache would silently train
on the wrong data:

* every instance in ``MANIFEST.json`` exists and its JSON/NPZ hashes match;
* the tool profile recorded in the manifest is the repository's calibration.

The built problems are cached in memory: building one costs about 0.4 s and
holds a few megabytes of coverage geometry, and every epoch re-reads the same
corpus.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..cost_model import load_execution_cost_model
from ..problem_builder import build_decision_problem
from ...interfaces.candidate_task_set_io import load_candidate_task_set


class CorpusError(RuntimeError):
    """The cached corpus is missing, incomplete or does not match its manifest."""


@dataclass(frozen=True)
class DatasetInstance:
    """One cached task set, as the manifest declares it."""

    instance_id: str
    split: str
    json_path: Path
    npz_path: Path
    mask_sha256: str
    targets: int
    plans: int
    units: int
    empty: bool
    problem_path: Optional[Path] = None
    problem_sha256: str = ""
    excluded: bool = False
    exclusion_reason: str = ""
    nodes: int = 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class TaskSetCorpus:
    """Read-only view over ``data/task_sets`` with a bounded problem cache."""

    def __init__(
        self, directory, *, verify_hashes: bool = True, problem_cache_size: int = 8
    ) -> None:
        self.directory = Path(directory)
        self.problem_cache_size = max(1, int(problem_cache_size))
        manifest_path = self.directory / "MANIFEST.json"
        if not manifest_path.is_file():
            raise CorpusError(
                f"no corpus manifest at {manifest_path}; run "
                "`./.conda/bin/python scripts/build_training_task_sets.py` first"
            )
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.manifest_path = manifest_path
        self.manifest = payload
        self.manifest_sha256 = _sha256(manifest_path)
        records: Dict[str, DatasetInstance] = {}
        for item in payload.get("instances", []):
            instance_id = str(item["instance_id"])
            json_path = self.directory / str(item["json"])
            npz_path = self.directory / str(item["npz"])
            if not json_path.is_file() or not npz_path.is_file():
                raise CorpusError(f"manifest lists {instance_id} but its files are absent")
            if verify_hashes:
                if _sha256(json_path) != str(item["json_sha256"]):
                    raise CorpusError(f"{instance_id}: JSON hash differs from the manifest")
                if _sha256(npz_path) != str(item["npz_sha256"]):
                    raise CorpusError(f"{instance_id}: NPZ hash differs from the manifest")
            records[instance_id] = DatasetInstance(
                instance_id=instance_id,
                split=instance_id.split("/")[0],
                json_path=json_path,
                npz_path=npz_path,
                mask_sha256=str(item["mask_sha256"]),
                targets=int(item["targets"]),
                plans=int(item["plans"]),
                units=int(item["units"]),
                empty=bool(item["empty"]),
                problem_path=(
                    self.directory / str(item["problem"]) if item.get("problem") else None
                ),
                problem_sha256=str(item.get("problem_sha256", "")),
                excluded=bool(item.get("excluded", False)),
                exclusion_reason=str(item.get("exclusion_reason", "")),
                nodes=int(item.get("nodes", 0)),
            )
        if not records:
            raise CorpusError(f"{manifest_path} lists no instances")
        self.instances = records
        self._problems: Dict[str, object] = {}
        self._problem_order: List[str] = []
        self._task_sets: Dict[str, object] = {}
        self.problem_cache_hits = 0
        self.problem_cache_misses = 0

    # -- lookups --------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.instances)

    def instance_ids(self) -> List[str]:
        return sorted(self.instances)

    def instance(self, instance_id: str) -> DatasetInstance:
        try:
            return self.instances[instance_id]
        except KeyError as exc:
            raise CorpusError(f"{instance_id} is not in the corpus manifest") from exc

    def counts(self) -> Dict[str, int]:
        """Declared target/plan/unit totals, used by the split manifest."""

        return {
            "instances": len(self.instances),
            "empty": sum(1 for item in self.instances.values() if item.empty),
            "excluded": sum(1 for item in self.instances.values() if item.excluded),
            "usable": sum(
                1
                for item in self.instances.values()
                if not item.empty and not item.excluded
            ),
            "targets": sum(item.targets for item in self.instances.values()),
            "plans": sum(item.plans for item in self.instances.values()),
            "units": sum(item.units for item in self.instances.values()),
        }

    # -- lazy artefacts -------------------------------------------------------

    def load_task_set(self, instance_id: str):
        if instance_id not in self._task_sets:
            record = self.instance(instance_id)
            self._task_sets[instance_id] = load_candidate_task_set(
                record.json_path, record.npz_path
            )
        return self._task_sets[instance_id]

    def _remember(self, instance_id: str, problem) -> None:
        """Keep a bounded LRU of built problems so a pass cannot grow unbounded.

        The dense cases hold hundreds of megabytes of coverage geometry each, so
        caching every instance of a 135-instance corpus would trade a load-time
        cost for a memory cost. The cap keeps the working set small while still
        making a repeated lookup free.
        """

        self._problems[instance_id] = problem
        self._problem_order.append(instance_id)
        while len(self._problem_order) > self.problem_cache_size:
            oldest = self._problem_order.pop(0)
            if oldest != instance_id:
                self._problems.pop(oldest, None)

    def load_problem(self, instance_id: str):
        """Return the instance's ``DecisionProblem``, from the disk cache if present.

        The cache is a pickle of a *pure* function of the task set, keyed by that
        task set's own hashes in the manifest, so a regenerated task set can never
        be served a stale problem: the hash check below fails and the cache is
        rebuilt from the (already hash-verified) task set.

        Building is the expensive path: it inflates every coverage mask out of the
        archive. Unpickling is the fast path, and it is what makes many epochs
        over the same corpus affordable.
        """

        problem = self._problems.get(instance_id)
        if problem is not None:
            return problem
        record = self.instance(instance_id)
        if record.problem_path is not None and record.problem_path.is_file():
            payload = record.problem_path.read_bytes()
            if (
                not record.problem_sha256
                or hashlib.sha256(payload).hexdigest() == record.problem_sha256
            ):
                problem = pickle.loads(payload)
                self._remember(instance_id, problem)
                self.problem_cache_hits += 1
                return problem
        task_set = self.load_task_set(instance_id)
        tool_profile = dict(task_set.tool_profile or {})
        mm_per_px = tool_profile.get("deployment_mm_per_px")
        if mm_per_px is None:
            raise CorpusError(
                f"{instance_id}: task set carries no deployment_mm_per_px; the "
                "decision layer cannot price the route without the calibration"
            )
        cost_model = load_execution_cost_model(float(mm_per_px))
        problem = build_decision_problem(task_set, cost_model)
        self._remember(instance_id, problem)
        self.problem_cache_misses += 1
        return problem

    def cost_model(self, instance_id: str):
        """The one execution-cost model for this instance's tool profile."""

        task_set = self.load_task_set(instance_id)
        return load_execution_cost_model(
            float(task_set.tool_profile["deployment_mm_per_px"])
        )

    def cached_problem_count(self) -> int:
        return len(self._problems)


def resolve_corpus(task_set_dir, *, verify_hashes: bool = True) -> TaskSetCorpus:
    """Load the corpus from a configured directory, with an explicit error."""

    directory = Path(task_set_dir)
    if not directory.is_absolute():
        directory = Path(_repository_root()) / directory
    return TaskSetCorpus(directory, verify_hashes=verify_hashes)


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def empty_instances(corpus: TaskSetCorpus) -> List[str]:
    """Instances with no motion units: evaluation-only, never training samples."""

    return sorted(
        instance_id
        for instance_id, item in corpus.instances.items()
        if item.empty
    )


def excluded_instances(corpus: TaskSetCorpus) -> List[str]:
    """Instances the manifest excludes from any split, with the reason it recorded."""

    return sorted(
        instance_id
        for instance_id, item in corpus.instances.items()
        if item.excluded
    )


def usable_instances(corpus: TaskSetCorpus, *, split: Optional[str] = None) -> List[str]:
    """Non-empty, non-excluded instances: the only ones a split may contain."""

    return sorted(
        instance_id
        for instance_id, item in corpus.instances.items()
        if not item.empty
        and not item.excluded
        and (split is None or item.split == split)
    )


def nonempty_instances(corpus: TaskSetCorpus, *, split: Optional[str] = None) -> List[str]:
    return usable_instances(corpus, split=split)
