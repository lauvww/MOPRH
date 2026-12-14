"""The adapter training loop: batching, early stopping and run artefacts.

One epoch walks every training instance once, in a seeded shuffle order, in
batches of ``batch_size``. For each instance it encodes once, draws
``rollout_samples`` decisions and turns them into one group advantage. A batch's
loss is the mean of its usable groups' losses, so a batch is one optimiser step
over several problems rather than one step per problem -- that is what makes
``batch_size`` mean what it says.

Groups that carry no signal (identical action traces, or a cost spread below
``1e-9`` s) are counted in ``low_diversity_groups`` and skipped. They contribute
no gradient, no NaN, and no fabricated zero advantage.

Early stopping watches the validation mean total time of the *full* corpus split,
evaluated greedily. The best epoch's adapter is kept as ``best_adapter.ckpt``;
``last_adapter.ckpt`` is written every epoch so an interrupted run can resume.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from ..baselines.joint_cost import JointSearchSettings
from ..models.rrnco.checkpoint_loader import CHECKPOINT_SHA256
from ..models.rrnco.loader import load_policy
from ..models.rrnco.network import RrncoJointPolicy
from .checkpoint import (
    ADAPTER_FORMAT_PARAMETRIC,
    CheckpointMetadata,
    adapter_hash,
    code_version,
    load_adapter_checkpoint,
    save_adapter_checkpoint,
    write_json,
)
from .dataset import TaskSetCorpus, resolve_corpus
from .group_split import SplitManifest, build_split, load_split, write_split
from .metrics import append_history_row, read_history, write_history, write_summary
from .policy_gradient import (
    ADAPTER_PARAMETER_COUNT,
    AdamWSettings,
    FrozenGuard,
    StepMetrics,
    adapter_optimizer,
)
from .reward import (
    ReferenceCostCache,
    entropy_coefficient,
    group_advantages,
    sampling_temperature,
)
from .rollout_sampler import StructureCache, encode, sample_group
from .validation import evaluate_instance, summarise


class TrainingDisabledError(RuntimeError):
    """Raised when the training entry point is asked to run without a config.

    Training is not disabled any more: :func:`run_training` is a real entry point
    that only ever writes adapter checkpoints. The historical error name is kept
    so an existing caller can still catch it, and so a *misuse* of the entry point
    (no config, no corpus) has one explicit error family instead of a silent
    no-op.
    """


@dataclass(frozen=True)
class TrainingConfig:
    """Every knob of a run, read from ``configs/training.yaml``."""

    optimizer: str = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    rollout_samples: int = 8
    batch_size: int = 4
    max_epochs: int = 100
    early_stopping_patience: int = 12
    gradient_clip_norm: float = 1.0
    entropy_coefficient: float = 0.01
    entropy_decay: str = "linear"
    sampling_temperature: float = 1.0
    temperature_decay: str = "linear"
    random_seed: int = 0
    device: str = "cuda"
    task_set_dir: str = "data/task_sets"
    output_dir: str = "results/rrnco_training"
    scene_groups: str = "data/mask_64B/scene_groups.json"
    validation_instances: Optional[int] = None
    validation_every: int = 1
    log_every: int = 1
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.optimizer not in ("adamw", "adam"):
            raise ValueError(f"unsupported optimizer {self.optimizer!r}")
        if self.rollout_samples < 2:
            raise ValueError("rollout_samples must be at least 2 to standardise advantages")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive")
        if self.sampling_temperature <= 0:
            raise ValueError("sampling_temperature must be positive")

    @classmethod
    def from_mapping(cls, mapping: Dict[str, object]) -> "TrainingConfig":
        """Build from the YAML ``training:`` section, ignoring unknown keys."""

        section = dict(mapping.get("training", mapping))
        known = {field_name for field_name in cls.__dataclass_fields__}
        unknown = sorted(set(section) - known)
        if unknown:
            raise ValueError(f"configs/training.yaml has unknown training keys: {unknown}")
        return cls(**section)

    def as_dict(self) -> Dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass
class EpochRecord:
    """One epoch's aggregates, in the same shape the CSV row uses."""

    epoch: int
    train_reward: float
    train_cost: float
    joint_cost_reference: float
    relative_improvement: float
    entropy: float
    gradient_norm: float
    adapter_parameter_change: float
    low_diversity_groups: int
    instances: int
    illegal_rollouts: int
    epoch_seconds: float
    learning_rate: float
    entropy_coefficient: float
    sampling_temperature: float
    validation: Optional[Dict[str, object]] = None
    pretrained_max_delta: float = 0.0
    pretrained_gradient_norm: float = 0.0
    adapter_parameters: int = ADAPTER_PARAMETER_COUNT
    usable_groups: int = 0
    optimiser_steps: int = 0

    def as_row(self) -> Dict[str, object]:
        validation = self.validation or {}
        return {
            "epoch": self.epoch,
            "train_reward": self.train_reward,
            "train_cost": self.train_cost,
            "validation_cost": validation.get("mean_total_s", ""),
            "joint_cost_reference": validation.get(
                "mean_joint_cost_reference_s", self.joint_cost_reference
            ),
            "relative_improvement": validation.get(
                "mean_relative_gain", self.relative_improvement
            ),
            "sweep_time": validation.get("mean_sweep_s", ""),
            "turn_time": validation.get("mean_turn_s", ""),
            "contact_switch_time": validation.get("mean_contact_switch_s", ""),
            "transfer_time": validation.get("mean_transfer_s", ""),
            "feasibility_rate": validation.get("feasibility_rate", ""),
            "entropy": self.entropy,
            "usable_groups": self.usable_groups,
            "optimiser_steps": self.optimiser_steps,
            "gradient_norm": self.gradient_norm,
            "adapter_parameter_change": self.adapter_parameter_change,
            "low_diversity_groups": self.low_diversity_groups,
            "instances": self.instances,
            "low_diversity_rate": (
                self.low_diversity_groups / self.instances if self.instances else ""
            ),
            "pretrained_max_delta": self.pretrained_max_delta,
            "pretrained_gradient_norm": self.pretrained_gradient_norm,
            "adapter_parameters": self.adapter_parameters,
            "epoch_seconds": self.epoch_seconds,
            "learning_rate": self.learning_rate,
            "entropy_coefficient": self.entropy_coefficient,
            "sampling_temperature": self.sampling_temperature,
            "illegal_rollouts": self.illegal_rollouts,
        }


@dataclass
class TrainingResult:
    """What a finished (or stopped) run produced."""

    output_dir: Path
    best_epoch: int
    best_validation: Dict[str, object]
    history: List[Dict[str, object]]
    summary: Dict[str, object]
    stopped_early: bool
    epochs_run: int
    total_seconds: float


class Trainer:
    """Owns the policy, the fixed data split and the run's artefacts."""

    def __init__(
        self,
        config: TrainingConfig,
        *,
        corpus: Optional[TaskSetCorpus] = None,
        policy: Optional[RrncoJointPolicy] = None,
        report=None,
        repository_root=None,
    ) -> None:
        self.config = config
        self.repository_root = (
            Path(repository_root) if repository_root is not None
            else Path(__file__).resolve().parents[3]
        )
        self.output_dir = self._absolute(config.output_dir)
        self.corpus = corpus if corpus is not None else resolve_corpus(config.task_set_dir)
        self.structure_cache = StructureCache()
        self.reference_cache = ReferenceCostCache(
            settings=JointSearchSettings.load(),
            path=self.output_dir / "joint_cost_reference.json",
        )

        if policy is None:
            self.policy, self.report = load_policy()
        else:
            if report is None:
                raise ValueError("an injected policy must come with its LoadReport")
            self.policy, self.report = policy, report
        self.device = torch.device(
            config.device if torch.cuda.is_available() or config.device == "cpu" else "cpu"
        )
        self.policy.to(self.device)
        self.optimizer = adapter_optimizer(
            self.policy,
            AdamWSettings(
                learning_rate=config.learning_rate,
                weight_decay=config.weight_decay,
                gradient_clip_norm=config.gradient_clip_norm,
            ),
        )
        self.guard = FrozenGuard(self.policy)
        if self.guard.parameter_count != self.report.pretrained_parameters:
            raise ValueError(
                f"the freeze guard covers {self.guard.parameter_count} pretrained "
                f"parameters, but the load report says {self.report.pretrained_parameters}"
            )
        self.split: Optional[SplitManifest] = None
        self._best_epoch = 0
        self._best_validation: Dict[str, object] = {}
        self._history: List[Dict[str, object]] = []

    # -- paths ---------------------------------------------------------------

    def _absolute(self, value) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.repository_root / path

    def _seed_everything(self, seed: int) -> None:
        random.seed(int(seed))
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    # -- data ----------------------------------------------------------------

    def prepare_split(self, *, force: bool = False) -> SplitManifest:
        """Load the committed split, or draw and write it the first time."""

        path = self.output_dir / "split_manifest.json"
        if path.is_file() and not force:
            self.split = load_split(path)
        else:
            manifest = build_split(
                self.corpus,
                scene_groups_path=self._absolute(self.config.scene_groups),
                seed=self.config.random_seed,
            )
            write_split(
                manifest,
                path,
                extra={
                    "dataset_manifest": str(self.corpus.manifest_path),
                    "dataset_manifest_hash": self.corpus.manifest_sha256,
                    "corpus_counts": self.corpus.counts(),
                },
            )
            self.split = manifest
        self._validate_split()
        return self.split

    def _validate_split(self) -> None:
        """The corpus, the split and the split's own groups must agree."""

        assert self.split is not None
        known = set(self.corpus.instance_ids())
        assigned = set(self.split.assignment)
        stray = sorted(assigned - known)
        if stray:
            raise ValueError(f"split lists instances absent from the corpus: {stray[:5]}")
        empty_assigned = {
            instance_id
            for instance_id in assigned
            if self.corpus.instances[instance_id].empty
        }
        if empty_assigned:
            raise ValueError(
                "the split contains empty instances that must be evaluation-only: "
                f"{sorted(empty_assigned)[:5]}"
            )
        for split in ("train", "val", "test"):
            if not self.split.instances(split):
                raise ValueError(f"split {split!r} is empty; a comparison needs instances")

    def training_instances(self) -> List[str]:
        assert self.split is not None
        return self.split.instances("train")

    def validation_instances(self) -> List[str]:
        assert self.split is not None
        ids = self.split.instances("val")
        if self.config.validation_instances is not None:
            return ids[: int(self.config.validation_instances)]
        return ids

    def test_instances(self) -> List[str]:
        assert self.split is not None
        return self.split.instances("test")

    # -- evaluation ----------------------------------------------------------

    def evaluate(self, instance_ids: Sequence[str], *, split: str) -> Dict[str, object]:
        rows = [
            evaluate_instance(
                self.policy,
                self.corpus,
                instance_id,
                split=split,
                structures=self.structure_cache,
                reference=self.reference_cache,
                seed=self.config.random_seed,
            )
            for instance_id in instance_ids
        ]
        summary = summarise(rows)
        summary["rows"] = [row.as_dict() for row in rows]
        return summary

    # -- one epoch -----------------------------------------------------------

    def train_epoch(self, epoch: int, *, instances: Optional[Sequence[str]] = None) -> EpochRecord:
        config = self.config
        self.policy.train()
        order = list(instances if instances is not None else self.training_instances())
        random.Random(config.random_seed + epoch).shuffle(order)
        temperature = sampling_temperature(
            config.sampling_temperature,
            epoch=epoch,
            max_epochs=config.max_epochs,
            decay=config.temperature_decay,
        )
        beta = entropy_coefficient(
            config.entropy_coefficient,
            epoch=epoch,
            max_epochs=config.max_epochs,
            decay=config.entropy_decay,
        )
        started = time.perf_counter()

        totals = {
            "reward": 0.0,
            "cost": 0.0,
            "reference": 0.0,
            "entropy": 0.0,
            "gradient_norm": 0.0,
            "parameter_change": 0.0,
            "low_diversity": 0,
            "illegal_rollouts": 0,
            "groups": 0,
            "steps": 0,
            "usable_groups": 0,
            "entropy_groups": 0,
        }

        for batch_start in range(0, len(order), config.batch_size):
            batch = order[batch_start : batch_start + config.batch_size]
            losses: List[torch.Tensor] = []
            batch_entropies: List[torch.Tensor] = []
            batch_advantages: List[float] = []
            for offset, instance_id in enumerate(batch):
                problem = self.corpus.load_problem(instance_id)
                structure = self.structure_cache.get(instance_id, problem)
                seed = config.random_seed + epoch * 1009 + batch_start + offset
                prepare_started = time.perf_counter()
                encoded = encode(
                    self.policy, problem, structure, seed=seed, grad=True
                )
                torch.cuda.synchronize() if self.device.type == "cuda" else None
                prepare_seconds = time.perf_counter() - prepare_started

                group = sample_group(
                    self.policy,
                    problem,
                    structure,
                    encoded,
                    instance_id=instance_id,
                    samples=config.rollout_samples,
                    temperature=temperature,
                    seed=seed,
                    prepare_seconds=prepare_seconds,
                )
                reference_cost = self.reference_cache.get(instance_id, problem)
                advantages = group_advantages(
                    group.costs,
                    group.legal_flags,
                    group.action_traces,
                    reference_cost,
                )
                totals["groups"] += 1
                totals["illegal_rollouts"] += sum(1 for ok in group.legal_flags if not ok)
                legal_samples = group.legal_samples()
                if legal_samples:
                    totals["cost"] += sum(sample.cost_s for sample in legal_samples) / len(
                        legal_samples
                    )
                    totals["reward"] += sum(
                        advantages.rewards[i]
                        for i in range(len(advantages.rewards))
                        if math.isfinite(advantages.rewards[i])
                    ) / len(legal_samples)
                    totals["reference"] += reference_cost
                if not advantages.is_usable:
                    totals["low_diversity"] += 1
                    continue
                totals["usable_groups"] += 1
                usable = [
                    index for index, value in enumerate(advantages.advantages) if value != 0.0
                ]
                if not usable:
                    totals["low_diversity"] += 1
                    continue
                for index in usable:
                    losses.append(group.samples[index].log_probability)
                    batch_entropies.append(group.samples[index].entropy)
                    batch_advantages.append(float(advantages.advantages[index]))
                # Recorded per group as the *sum of per-decision-step* entropy,
                # i.e. the entropy of one whole route, not per action. It is then
                # averaged over optimiser steps, so the CSV's `entropy` column is
                # "mean route entropy of the usable samples in a batch". The
                # per-action figure a report usually quotes is that value divided
                # by the route length; `results/*/entropy_evaluation.json` records
                # it explicitly for the greedy decode.
                totals["entropy"] += float(
                    torch.stack([group.samples[i].entropy for i in usable]).mean().detach()
                )
                totals["entropy_groups"] += 1

            if not losses:
                # Every group in this batch was skipped: there is nothing to
                # differentiate. Counting it is the honest record; inventing a
                # zero loss would step the optimiser on noise.
                continue

            from .policy_gradient import apply_group_update

            metrics: StepMetrics = apply_group_update(
                self.policy,
                self.optimizer,
                self.guard,
                log_probabilities=losses,
                entropies=batch_entropies,
                advantages=batch_advantages,
                beta=beta,
                gradient_clip_norm=config.gradient_clip_norm,
            )
            totals["steps"] += 1
            totals["gradient_norm"] += metrics.gradient_norm
            totals["parameter_change"] = max(
                totals["parameter_change"], metrics.adapter_parameter_change
            )

        pretrained_delta = self.guard.assert_unchanged(
            self.policy, where=f"at the end of epoch {epoch}"
        )
        pretrained_gradient = self.guard.pretrained_gradient_norm(self.policy)
        groups = max(1, totals["groups"])
        steps = max(1, totals["steps"])
        return EpochRecord(
            epoch=epoch,
            train_reward=totals["reward"] / groups,
            train_cost=totals["cost"] / groups,
            joint_cost_reference=totals["reference"] / groups,
            relative_improvement=(
                (totals["reference"] - totals["cost"]) / totals["reference"]
                if totals["reference"] > 0 else float("nan")
            ),
            entropy=(
                totals["entropy"] / totals["entropy_groups"]
                if totals["entropy_groups"] else float("nan")
            ),
            gradient_norm=totals["gradient_norm"] / steps,
            adapter_parameter_change=totals["parameter_change"],
            low_diversity_groups=totals["low_diversity"],
            instances=len(order),
            illegal_rollouts=totals["illegal_rollouts"],
            epoch_seconds=time.perf_counter() - started,
            learning_rate=config.learning_rate,
            entropy_coefficient=beta,
            sampling_temperature=temperature,
            pretrained_max_delta=pretrained_delta,
            pretrained_gradient_norm=pretrained_gradient,
            adapter_parameters=ADAPTER_PARAMETER_COUNT,
            usable_groups=totals["usable_groups"],
            optimiser_steps=totals["steps"],
        )

    # -- run -----------------------------------------------------------------

    def fit(self, *, resume: Optional[Path] = None, smoke: bool = False) -> TrainingResult:
        config = self.config
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._seed_everything(config.random_seed)
        self.prepare_split()
        history_path = self.output_dir / "training_history.csv"
        start_epoch = 0
        if resume is not None:
            metadata = load_adapter_checkpoint(
                resume, self.policy, optimizer=self.optimizer
            )
            start_epoch = int(metadata.epoch) + 1
            self._history = read_history(history_path)
            best = metadata.validation_metrics.get("mean_total_s")
            if best is not None and math.isfinite(float(best)):
                self._best_validation = dict(metadata.validation_metrics)
                self._best_epoch = int(metadata.epoch)
            print(
                f"resumed {resume} at epoch {start_epoch} (base sha256 "
                f"{metadata.base_checkpoint_sha256[:12]}...)",
                flush=True,
            )
        else:
            write_history(history_path, [])

        train_ids = self.training_instances()
        validation_ids = self.validation_instances()
        if smoke:
            train_ids = train_ids[:1]
            validation_ids = validation_ids[:1]
        patience = 0
        epochs_run = 0
        stopped_early = False
        started = time.perf_counter()

        for epoch in range(start_epoch, config.max_epochs):
            record = self.train_epoch(epoch, instances=train_ids)
            epochs_run += 1
            if epoch % max(1, config.validation_every) == 0 or smoke:
                validation = self.evaluate(validation_ids, split="val")
                record.validation = validation
                mean_cost = float(validation["mean_total_s"])
                if (
                    not self._best_validation
                    or mean_cost < float(self._best_validation["mean_total_s"]) - 1e-9
                ):
                    self._best_validation = validation
                    self._best_epoch = epoch
                    # The best adapter is written out immediately: keeping a copy
                    # in memory as well would double the memory an adapter is
                    # allowed to occupy and buy nothing (the file is the source of
                    # truth for `--resume` too).
                    self._save_checkpoint(
                        self.output_dir / "best_adapter.ckpt",
                        epoch=epoch,
                        metrics=validation,
                    )
                    patience = 0
                else:
                    patience += 1
            self._save_checkpoint(
                self.output_dir / "last_adapter.ckpt",
                epoch=epoch,
                metrics=record.validation or {},
            )
            row = record.as_row()
            self._history.append(row)
            append_history_row(history_path, row)
            print(
                f"epoch {epoch}: train_cost={row['train_cost']:.3f} "
                f"val_cost={row['validation_cost']} "
                f"entropy={row['entropy']:.4f} grad={row['gradient_norm']:.3f} "
                f"skipped={record.low_diversity_groups}/{record.instances} "
                f"{row['epoch_seconds']:.1f}s",
                flush=True,
            )
            if smoke:
                break
            if patience >= config.early_stopping_patience:
                stopped_early = True
                print(
                    f"early stop: {patience} epoch(s) without a better validation cost",
                    flush=True,
                )
                break

        total_seconds = time.perf_counter() - started
        summary = self._summary(
            epochs_run=epochs_run,
            stopped_early=stopped_early,
            total_seconds=total_seconds,
            resumed_from=str(resume) if resume is not None else None,
        )
        write_summary(self.output_dir / "training_summary.json", summary)
        write_history(history_path, self._history)
        return TrainingResult(
            output_dir=self.output_dir,
            best_epoch=self._best_epoch,
            best_validation=self._best_validation,
            history=self._history,
            summary=summary,
            stopped_early=stopped_early,
            epochs_run=epochs_run,
            total_seconds=total_seconds,
        )

    # -- artefacts -----------------------------------------------------------

    def _checkpoint_metadata(self, *, epoch: int, metrics: Dict[str, object]) -> CheckpointMetadata:
        assert self.split is not None
        return CheckpointMetadata(
            base_checkpoint_sha256=CHECKPOINT_SHA256,
            model_config=self.report.as_dict(),
            training_config=self.config.as_dict(),
            epoch=int(epoch),
            random_seed=int(self.config.random_seed),
            dataset_manifest_hash=self.corpus.manifest_sha256,
            code_version=code_version(self.repository_root),
            validation_metrics={
                key: value
                for key, value in dict(metrics).items()
                if key != "rows"
            },
            adapter_format=ADAPTER_FORMAT_PARAMETRIC,
            adapter_parameter_count=int(self.policy.adapter_parameter_count()),
        )

    def _save_checkpoint(self, path: Path, *, epoch: int, metrics: Dict[str, object]) -> Path:
        return save_adapter_checkpoint(
            path,
            self.policy,
            metadata=self._checkpoint_metadata(epoch=epoch, metrics=metrics),
            optimizer=self.optimizer,
        )

    def _summary(
        self,
        *,
        epochs_run: int,
        stopped_early: bool,
        total_seconds: float,
        resumed_from: Optional[str],
    ) -> Dict[str, object]:
        assert self.split is not None
        return {
            "artifact": "rrnco_adapter_training_summary",
            "run_id": self.output_dir.name,
            "epochs_run": epochs_run,
            "max_epochs": self.config.max_epochs,
            "stopped_early": stopped_early,
            "early_stopping_patience": self.config.early_stopping_patience,
            "best_epoch": self._best_epoch,
            "best_validation": {
                key: value
                for key, value in self._best_validation.items()
                if key != "rows"
            },
            "total_seconds": total_seconds,
            "seconds_per_epoch": total_seconds / epochs_run if epochs_run else float("nan"),
            "training_config": self.config.as_dict(),
            "device": str(self.device),
            "base_checkpoint_sha256": CHECKPOINT_SHA256,
            "load_report": self.report.as_dict(),
            "dataset_manifest": str(self.corpus.manifest_path),
            "dataset_manifest_hash": self.corpus.manifest_sha256,
            "split_counts": self.split.counts,
            "split_seed": self.split.seed,
            "evaluation_only": list(self.split.evaluation_only),
            "adapter_parameter_count": ADAPTER_PARAMETER_COUNT,
            "frozen_parameter_count": self.guard.parameter_count,
            "adapter_hash": adapter_hash(self.policy),
            "resumed_from": resumed_from,
            "code_version": code_version(self.repository_root),
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
        }

    # -- test-set evaluation --------------------------------------------------

    def evaluate_test(self, *, checkpoint: Optional[Path] = None) -> Dict[str, object]:
        """One greedy pass over the test split, with the best adapter loaded."""

        path = checkpoint or (self.output_dir / "best_adapter.ckpt")
        if not path.is_file():
            raise FileNotFoundError(f"no adapter checkpoint to evaluate: {path}")
        load_adapter_checkpoint(path, self.policy, optimizer=self.optimizer)
        self.prepare_split()
        summary = self.evaluate(self.test_instances(), split="test")
        summary["checkpoint"] = str(path)
        summary["split"] = "test"
        write_json(self.output_dir / "test_evaluation.json", summary)
        columns = [
            "instance_id", "split", "legal", "total_s", "joint_cost_reference_s",
            "relative_gain", "internal_execution_s", "transition_s",
            "initial_transition_s", "sweep_s", "turn_s", "contact_switch_s",
            "transfer_s", "unit_count", "coverage_min_fraction",
            "coverage_shortfall_px", "unsatisfied_constraints",
        ]
        from .metrics import write_csv

        write_csv(self.output_dir / "test_instances.csv", summary["rows"], columns)
        return summary


def run_training(
    config: Optional[TrainingConfig] = None,
    *,
    config_path=None,
    resume: Optional[Path] = None,
    smoke: bool = False,
    output_dir=None,
    repository_root=None,
) -> TrainingResult:
    """The real training entry point: adapter-only, checkpointed, auditable.

    ``config_path`` (the CLI's ``--config``) takes precedence over ``config``.
    ``smoke`` restricts the run to one instance and one epoch so the whole chain
    -- split, sample, update, freeze check, checkpoint write, checkpoint read --
    is exercised in seconds.
    """

    if config is None:
        if config_path is None:
            raise TrainingDisabledError(
                "run_training needs a config: pass config_path=configs/training.yaml"
            )
        config = load_training_config(config_path)
    if output_dir is not None:
        config = TrainingConfig(
            **{**config.as_dict(), "output_dir": str(output_dir)}
        )
    trainer = Trainer(config, repository_root=repository_root)
    return trainer.fit(resume=resume, smoke=smoke)


def load_training_config(path) -> TrainingConfig:
    """Read ``configs/training.yaml`` (an ``extends: base.yaml`` file)."""

    from ...configuration import load_yaml

    payload = load_yaml(Path(path))
    return TrainingConfig.from_mapping(payload)
