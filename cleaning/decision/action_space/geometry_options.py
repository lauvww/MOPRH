"""Per-target discrete geometry options, measured by the generators themselves.

``GeometryOptions`` is the bridge between the parametric generators
(``cleaning.primitives.parametric``) and the action space. It answers one
question per target: *which geometries can actually be built here, and which
were measured and refused?*

Feasibility is never inferred from a parameter value. Every option listed under
``options`` was instantiated for real and its achieved sweep length, transfer
length, turn count and covered pixels were read back off the generated
geometry. The refused ones keep the generator's own reason string, so a decoded
decision that could not merge two targets can say "gap 228 px > diameter 150 px"
instead of "not chosen".

Scope, stated plainly:

* area options come from the axis enumeration plus the layout variants of the
  PCA long axis (the layout is what makes "same mask, different organisation"
  observable);
* contour and branch options are enumerated when their geometry exists;
* decomposition options are enumerated with the default area parameters applied
  to each part, because a decomposition without an inner sweep is not a plan;
* merge options need the *other* targets' masks, so they are only produced when
  the caller supplies a mask per target, and they are only ever admissible when
  the allowed region was supplied -- otherwise the record says
  ``allowed_region_checked: false`` and the option is marked inadmissible
  because the merge could not be verified.

That last rule is a deliberate refusal to fabricate: the repository does have
``data/allowed_region_64B/``, but those images are not available for the
synthetic fixtures the tests use, so the tests exercise the "unverified" path and
the production path requires an explicit allowed region.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ...primitives.parametric import (
    DecompositionParameters,
    GeometryOption,
    PlanKey,
    ToolProfile,
    enumerate_area_options,
    enumerate_branch_options,
    enumerate_contour_options,
    enumerate_decomposition_options,
    enumerate_merge_options,
)
from ..action_space.action_generator import GeometryOptions


@dataclass(frozen=True)
class TargetGeometry:
    """One target as the geometry layer sees it."""

    target_id: str
    region_mask: np.ndarray
    origin_xy: Tuple[int, int] = (0, 0)
    branch_paths: Tuple[Tuple[Tuple[int, int], ...], ...] = ()

    def __post_init__(self) -> None:
        if not str(self.target_id):
            raise ValueError("a target geometry needs a target_id")
        if len(tuple(self.origin_xy)) != 2:
            raise ValueError("origin_xy must have two components")


def _merge_option_records(
    options: Sequence[GeometryOption],
    refused: Sequence[GeometryOption],
) -> Tuple[Dict[str, Any], ...]:
    return tuple(option.as_dict() for option in options if option.feasible)


def build_geometry_options(
    targets: Sequence[TargetGeometry],
    tool_profile: ToolProfile,
    *,
    allowed_region: Optional[np.ndarray] = None,
    include_families: Iterable[str] = ("area", "contour", "branch", "decomposition"),
    decomposition_modes: Iterable[str] = ("split_by_constriction", "split_by_concavity"),
    max_parts: int = 4,
    min_part_area_px: int = 200,
    merge_groups: Optional[Sequence[Sequence[str]]] = None,
    axis_step_deg: float = 30.0,
) -> GeometryOptions:
    """Enumerate and measure every geometry option of every target."""

    families = tuple(str(name) for name in include_families)
    options: Dict[str, Dict[str, Tuple[Dict[str, Any], ...]]] = {}
    refused: Dict[str, Dict[str, Tuple[Dict[str, Any], ...]]] = {}
    groups: Dict[str, Tuple[Tuple[str, ...], ...]] = {}
    masks = {target.target_id: np.asarray(target.region_mask, dtype=bool) for target in targets}

    for target in targets:
        key = PlanKey(
            target_id=target.target_id,
            origin_xy=tuple(target.origin_xy),
            plan_id=f"{target.target_id}:parametric",
            execution_role="alternative",
            alternative_group_id=f"{target.target_id}:geometry",
        )
        accepted: Dict[str, List[Dict[str, Any]]] = {}
        denied: Dict[str, List[Dict[str, Any]]] = {}

        def record(family: str, items: Sequence[GeometryOption]) -> None:
            for item in items:
                (accepted if item.feasible else denied).setdefault(family, []).append(
                    item.as_dict()
                )

        if "area" in families:
            _plans, records = enumerate_area_options(
                masks[target.target_id],
                tool_profile,
                key,
                step_deg=float(axis_step_deg),
            )
            record("area", records)
        if "contour" in families:
            _plans, records = enumerate_contour_options(masks[target.target_id], tool_profile, key)
            record("contour", records)
        if "branch" in families and target.branch_paths:
            _plans, records = enumerate_branch_options(
                masks[target.target_id],
                tool_profile,
                key,
                branch_paths=target.branch_paths,
            )
            record("branch", records)
        if "decomposition" in families:
            _plans, records = enumerate_decomposition_options(
                masks[target.target_id],
                tool_profile,
                key,
                modes=decomposition_modes,
                max_parts=int(max_parts),
                min_part_area_px=int(min_part_area_px),
            )
            record("decomposition", records)

        options[target.target_id] = {
            family: tuple(items) for family, items in accepted.items()
        }
        refused[target.target_id] = {
            family: tuple(items) for family, items in denied.items()
        }

        if merge_groups:
            relevant = [
                tuple(group) for group in merge_groups if target.target_id in tuple(group)
            ]
            if relevant:
                _plans, records = enumerate_merge_options(
                    masks,
                    tool_profile,
                    key,
                    groups=relevant,
                    allowed_region=allowed_region,
                )
                for item in records:
                    if not item.feasible:
                        refused[target.target_id].setdefault("merge", [])
                        refused[target.target_id]["merge"] = (
                            *refused[target.target_id]["merge"],
                            item.as_dict(),
                        )
                        continue
                    if allowed_region is None:
                        # Verified-adjacent but unverified-containment: listed
                        # as refused, with the measured reason, because an
                        # unverified merge must not be actionable.
                        record_dict = item.as_dict()
                        record_dict["reason"] = (
                            "merge geometry is adjacent, but no allowed region was "
                            "supplied so containment is unverified"
                        )
                        refused[target.target_id].setdefault("merge", [])
                        refused[target.target_id]["merge"] = (
                            *refused[target.target_id]["merge"],
                            record_dict,
                        )
                        continue
                    options[target.target_id].setdefault("merge", ())
                    options[target.target_id]["merge"] = (
                        *options[target.target_id]["merge"],
                        item.as_dict(),
                    )
                    groups.setdefault(target.target_id, ())
                    groups[target.target_id] = (
                        *groups[target.target_id],
                        tuple(item.parameters["merge"]["merge_group"]),
                    )
    return GeometryOptions(options=options, refused=refused, merge_groups=groups)


def geometry_option_parameter(
    options: GeometryOptions, target_id: str, family: str, index: int
) -> Dict[str, Any]:
    """The declared parameter record behind one option index."""

    records = options.records(target_id, family)
    if not records:
        raise KeyError(f"target {target_id!r} declares no {family!r} option")
    if not 0 <= int(index) < len(records):
        raise IndexError(
            f"target {target_id!r} has {len(records)} {family!r} option(s); "
            f"index {index} is out of range"
        )
    return dict(records[int(index)]["parameters"])


def total_option_count(options: GeometryOptions) -> int:
    return sum(
        len(items)
        for families in options.options.values()
        for items in families.values()
    )
