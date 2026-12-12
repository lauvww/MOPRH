"""CandidateTaskSet JSON metadata + NPZ geometry serialization.

JSON holds identifiers, scalars and the geometry archive path; NPZ holds every
array (masks, point sequences). The split keeps the JSON readable and the
arrays exact. Missing arrays are an error, never a silent empty geometry.
"""

from .candidate_task_set_io import (
    candidate_task_set_from_payload,
    load_candidate_task_set,
    save_candidate_task_set,
)

__all__ = [
    "candidate_task_set_from_payload",
    "load_candidate_task_set",
    "save_candidate_task_set",
]
