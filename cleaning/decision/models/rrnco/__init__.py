"""RRNCO joint decision model: verified weights, a real decoder, no training.

``checkpoint_loader`` proves the pinned file is the pinned file; ``weights``
reads its tensors with a restricted unpickler; ``loader`` proves the tensor
mapping is complete; ``network`` runs the frozen encoder plus the trained
adapter; ``model`` exposes the single ``DecisionModel`` implementation.

No training code is imported and no weights are produced here.
"""

from .checkpoint_loader import CHECKPOINT_SHA256, CheckpointMetadata, load_checkpoint_metadata
from .loader import CheckpointLoadError, LoadReport, checkpoint_facts, load_policy
from .model import RrncoDecisionModel
from .network import RrncoArchitecture, RrncoJointPolicy
from .weights import CheckpointWeightsError, load_verified_tensors, read_state_dict

__all__ = [
    "CHECKPOINT_SHA256",
    "CheckpointLoadError",
    "CheckpointMetadata",
    "CheckpointWeightsError",
    "LoadReport",
    "RrncoArchitecture",
    "RrncoDecisionModel",
    "RrncoJointPolicy",
    "checkpoint_facts",
    "load_checkpoint_metadata",
    "load_policy",
    "load_verified_tensors",
    "read_state_dict",
]
