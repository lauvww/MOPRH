from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class GeometryValidity:
    """Whether geometry is executable, and why it is not when it is not.

    An invalid item is a data fact, never an invitation to guess: the reasons
    travel with the item so a downstream layer can report them verbatim.
    """

    valid: bool = True
    reasons: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(self, "reasons", [str(reason) for reason in self.reasons])
        if not self.valid and not self.reasons:
            raise ValueError("an invalid geometry must carry at least one reason")

    @classmethod
    def invalid(cls, *reasons: str) -> "GeometryValidity":
        return cls(valid=False, reasons=[str(reason) for reason in reasons])
