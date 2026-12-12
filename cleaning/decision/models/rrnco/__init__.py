"""RRNCO decision model: a verified checkpoint and an honest gap.

Nothing here fakes a network. ``checkpoint_loader`` proves the weights on disk
are the pinned ones; ``model.RrncoDecisionModel`` declares the contract the
next stage must fill and refuses to answer until it is filled.
"""

from .checkpoint_loader import CHECKPOINT_SHA256, CheckpointMetadata, load_checkpoint_metadata
from .model import RrncoDecisionModel

__all__ = [
    "CHECKPOINT_SHA256",
    "CheckpointMetadata",
    "RrncoDecisionModel",
    "load_checkpoint_metadata",
]
