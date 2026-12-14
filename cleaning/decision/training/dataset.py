"""Static planning-input corpus with a new cache schema and path.

What is cached: the read-only static planning inputs built from the original
``CandidateTaskSet`` (the ``DecisionProblem`` static view including its pure-data
``PlanningDomain`` and static skill graph).  Deterministic geometry facts remain
pure functions of the domain and are probed lazily with a read-only cache per
problem; no "all rollouts share one selected geometry" and no stale problem is
cached.

Old pickles and reference costs are not read.  The new cache lives under
``data/morph_task_sets`` with its own manifest schema identifier, built once by
``scripts/build_planning_cache.py``.  ``load_planning_input`` is the training
main-chain entry point.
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

CACHE_SCHEMA = "morph-planning-input/1"


class CorpusError(RuntimeError):
    """The corpus is missing, incomplete or does not match its manifest."""


@dataclass(frozen=True)
class DatasetInstance:
    instance_id: str
    split: str
    json_path: Path
    npz_path: Path
    mask_sha256: str
    targets: int
    plans: int
    units: int
    empty: bool
    planning_path: Optional[Path] = None
    planning_sha256: str = ""
    planning_schema: str = ""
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
    """Read-only view over the static planning-input corpus."""

    def __init__(
        self, directory, *, verify_hashes: bool = True, problem_cache_size: int = 8
    ) -> None:
        self.directory = Path(directory)
        self.problem_cache_size = max(1, int(problem_cache_size))
        manifest_path = self.directory / "MANIFEST.json"
        if not manifest_path.is_file():
            raise CorpusError(
                f"no corpus manifest at {manifest_path}; run "
                "`./.conda/bin/python scripts/build_data_cache.py` first"
            )
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("schema") != CACHE_SCHEMA:
            raise CorpusError(
                f"{manifest_path}: schema {payload.get('schema')!r} is not {CACHE_SCHEMA!r}; "
                "old problem pickles are not read, rebuild with scripts/build_data_cache.py"
            )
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
                planning_path=(
                    self.directory / str(item["planning_input"])
                    if item.get("planning_input")
                    else None
                ),
                planning_sha256=str(item.get("planning_sha256", "")),
                planning_schema=str(item.get("planning_schema", "")),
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

    def load_task_set(self, instance_id: str):
        if instance_id not in self._task_sets:
            record = self.instance(instance_id)
            self._task_sets[instance_id] = load_candidate_task_set(
                record.json_path, record.npz_path
            )
        return self._task_sets[instance_id]

    def _remember(self, instance_id: str, problem) -> None:
        self._problems[instance_id] = problem
        self._problem_order.append(instance_id)
        while len(self._problem_order) > self.problem_cache_size:
            oldest = self._problem_order.pop(0)
            if oldest != instance_id:
                self._problems.pop(oldest, None)

    def load_planning_input(self, instance_id: str):
        """Load the static planning input (DecisionProblem w/ domain + graph)."""

        problem = self._problems.get(instance_id)
        if problem is not None:
            return problem
        record = self.instance(instance_id)
        if record.planning_path is not None and record.planning_path.is_file():
            if record.planning_schema != CACHE_SCHEMA:
                raise CorpusError(
                    f"{instance_id}: planning input schema {record.planning_schema!r} "
                    f"is not {CACHE_SCHEMA!r}"
                )
            payload = record.planning_path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != record.planning_sha256:
                raise CorpusError(f"{instance_id}: planning input hash differs from manifest")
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
        task_set = self.load_task_set(instance_id)
        return load_execution_cost_model(
            float(task_set.tool_profile["deployment_mm_per_px"])
        )

    def cached_problem_count(self) -> int:
        return len(self._problems)


def load_planning_input(task_set_dir, instance_id: str, *, verify_hashes: bool = True):
    """The training main-chain loader: static planning input for one instance."""

    corpus = resolve_corpus(task_set_dir, verify_hashes=verify_hashes)
    return corpus.load_planning_input(instance_id)


def resolve_corpus(task_set_dir, *, verify_hashes: bool = True) -> TaskSetCorpus:
    directory = Path(task_set_dir)
    if not directory.is_absolute():
        directory = Path(_repository_root()) / directory
    return TaskSetCorpus(directory, verify_hashes=verify_hashes)


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def empty_instances(corpus: TaskSetCorpus) -> List[str]:
    return sorted(
        instance_id
        for instance_id, item in corpus.instances.items()
        if item.empty
    )


def excluded_instances(corpus: TaskSetCorpus) -> List[str]:
    return sorted(
        instance_id
        for instance_id, item in corpus.instances.items()
        if item.excluded
    )


def usable_instances(corpus: TaskSetCorpus, *, split: Optional[str] = None) -> List[str]:
    return sorted(
        instance_id
        for instance_id, item in corpus.instances.items()
        if not item.empty
        and not item.excluded
        and (split is None or item.split == split)
    )


def nonempty_instances(corpus: TaskSetCorpus, *, split: Optional[str] = None) -> List[str]:
    return usable_instances(corpus, split=split)
