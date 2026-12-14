"""Adapter-only training of the single joint motion policy.

Necessary exports only: the data corpus, split, rollout sampler, reward math,
policy-gradient update, validation, checkpointing, metrics and the trainer.
The trainer's own functions are the only update implementation; there is no
second single-step interface here.
"""

from __future__ import annotations

from .checkpoint import (
    CheckpointCompatibilityError,
    CheckpointMetadata,
    adapter_hash,
    load_adapter_checkpoint,
    save_adapter_checkpoint,
)
from .dataset import (
    CorpusError,
    DatasetInstance,
    TaskSetCorpus,
    load_planning_input,
    resolve_corpus,
)
from .group_split import SplitError, build_split, load_split, write_split
from .metrics import append_history_row, read_history, write_history, write_summary
from .policy_gradient import (
    AdapterShapeError,
    AdamWSettings,
    FrozenGuard,
    FrozenParameterError,
    StepMetrics,
    adapter_optimizer,
    apply_group_update,
)
from .reward import (
    GroupAdvantages,
    RewardError,
    build_loss,
    entropy_coefficient,
    group_advantages,
    sampling_temperature,
)
from .rollout_sampler import RolloutGroup, RolloutSample, sample_group
from .trainer import (
    TrainingConfig,
    TrainingDisabledError,
    TrainingResult,
    Trainer,
    load_training_config,
    run_training,
)
from .validation import InstanceEvaluation, evaluate_instance, summarise

__all__ = [
    "AdapterShapeError",
    "AdamWSettings",
    "CheckpointCompatibilityError",
    "CheckpointMetadata",
    "CorpusError",
    "DatasetInstance",
    "FrozenGuard",
    "FrozenParameterError",
    "GroupAdvantages",
    "InstanceEvaluation",
    "RewardError",
    "RolloutGroup",
    "RolloutSample",
    "SplitError",
    "StepMetrics",
    "TaskSetCorpus",
    "Trainer",
    "TrainingConfig",
    "TrainingDisabledError",
    "TrainingResult",
    "adapter_hash",
    "adapter_optimizer",
    "append_history_row",
    "apply_group_update",
    "build_loss",
    "build_split",
    "entropy_coefficient",
    "evaluate_instance",
    "group_advantages",
    "load_adapter_checkpoint",
    "load_planning_input",
    "load_split",
    "load_training_config",
    "read_history",
    "resolve_corpus",
    "run_training",
    "sample_group",
    "sampling_temperature",
    "save_adapter_checkpoint",
    "summarise",
    "write_history",
    "write_split",
    "write_summary",
]
