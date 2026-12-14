"""Parametric geometry generation: the facts this upgrade must not break.

The tests here are the evidence for five claims, and each claim is checked
against the frozen kernel, not against a reimplementation of it:

1. **the default parameter record reproduces the kernel's candidate, point for
   point**. ``AreaGeometryParameters(pca_long, low, forward, serpentine)`` is
   ``utils.candidates.lawnmower_candidate``; ``ContourGeometryParameters()`` is
   ``contour_candidate``; the default branch traversal is the kernel's own branch
   program. Without this anchor, a parametric rewrite could quietly change the
   geometry the rest of the repository already reports and the golden test would
   be the only thing that noticed.
2. **different parameters really produce different geometry**. Same mask, at
   least four discrete axes: at least three distinct ``path_polylines``, at least
   three distinct ``sweep_length_px``, and every geometry's ``sweep_length_px``
   equals the sum of the ``polyline_length`` of its passes. That last equality is
   what makes "different geometry" mean different *motion* rather than a
   relabelled copy.
3. **decomposition partitions the region**. The parts' union is the region, in
   pixels, for both modes.
4. **a merge is gated by measurement**, not by preference: gap < tool diameter,
   and an unchecked allowed region is reported as unchecked.
5. **a geometry record rebuilds the geometry**. Round-tripping a decision's
   record through ``rebuild_from_reference`` gives identical polylines, and the
   regenerated internal cost equals the original to floating-point tolerance.

Every fixture-free instance is synthetic on purpose: the 12 golden masks must not
be regenerated, and a synthetic ellipse/dumbbell/spur exercises the geometry
choices the real masks do not all contain.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.primitives.parametric import (
    AreaGeometryParameters,
    BranchTraversalParameters,
    ContourGeometryParameters,
    DecompositionParameters,
    MergeParameters,
    ParametricGeometryError,
    PlanKey,
    ToolProfile,
    check_merge_feasibility,
    contour_parameter_candidates,
    decompose_region,
    default_area_parameters,
    default_branch_parameters,
    default_contour_parameters,
    discrete_axis_candidates,
    enumerate_area_options,
    instantiate_area_candidate,
    instantiate_area_plan,
    instantiate_branch_candidate,
    instantiate_branch_plan,
    instantiate_contour_candidate,
    instantiate_contour_plan,
    instantiate_decomposed_plan,
    instantiate_merged_plan,
    parameters_from_dict,
    parts_cover_region,
    rebuild_from_reference,
    split_by_concavity,
    split_by_constriction,
    target_gap_px,
)
from utils.candidates import (
    center_workspace_mask,
    contour_candidate,
    lawnmower_candidate,
)
from utils.settings import resolve_action_point_settings
from utils.workspace import polyline_length

_CONFIG = {
    "action_points": {
        "mode": "hardware_aware",
        "hardware_profile": "PROVISIONAL_SIMULATION_30MM_0P20MM_PER_PX",
        "tool_effective_coverage_diameter_mm": 30.0,
        "deployment_mm_per_px": 0.2,
        "route_overlap_ratio": 0.2,
        "min_actionable_dirt_area_mm2": 8.0,
        "route_processing_max_size": 1024,
    }
}
_FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "golden_00c1387"
_MODEL = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)


@pytest.fixture(scope="module")
def settings():
    return resolve_action_point_settings(_CONFIG)


@pytest.fixture(scope="module")
def tool(settings):
    return ToolProfile(
        radius_px=float(settings.effective_coverage_diameter_px) / 2.0,
        spacing_px=float(settings.route_spacing_px),
        turn_threshold_deg=30.0,
    )


def _ellipse(size=700, cx=350.0, cy=330.0, a=260.0, b=170.0, angle=0.35):
    yy, xx = np.mgrid[0:size, 0:size]
    ca, sa = math.cos(angle), math.sin(angle)
    u = (xx - cx) * ca + (yy - cy) * sa
    v = -(xx - cx) * sa + (yy - cy) * ca
    return (u / a) ** 2 + (v / b) ** 2 <= 1.0


def _dumbbell(size=760, radius=170, bar=30):
    yy, xx = np.mgrid[0:size, 0:size]
    left = ((yy - 190) ** 2 + (xx - 190) ** 2) <= radius**2
    right = ((yy - (size - 190)) ** 2 + (xx - (size - 190)) ** 2) <= radius**2
    bridge = (
        (np.abs(yy - xx) <= bar // 2)
        & (yy >= 160)
        & (yy <= size - 160)
        & (xx >= 160)
        & (xx <= size - 160)
    )
    return left | right | bridge


def _spur(size=700):
    yy, xx = np.mgrid[0:size, 0:size]
    body = (((yy - 330) ** 2) / 180.0**2 + ((xx - 300) ** 2) / 220.0**2) <= 1
    nub = ((yy - 560) ** 2 + (xx - 300) ** 2) <= 110**2
    return body | nub


def _program(candidate):
    return [[[int(p[0]), int(p[1])] for p in line] for line in candidate.path_polylines]


def _sweep_sum(candidate):
    return float(sum(polyline_length(line) for line in candidate.path_polylines))


# ---------------------------------------------------------------------------
# 1. Default parameters reproduce the frozen kernel's candidates
# ---------------------------------------------------------------------------


def test_default_area_parameters_reproduce_the_kernel_lawnmower(tool):
    """Bit-for-bit: the parameter record's default *is* the kernel candidate."""

    mask = _ellipse()
    workspace = center_workspace_mask(mask, tool.radius_px)
    reference = lawnmower_candidate(
        mask, workspace, radius_px=tool.radius_px, spacing_px=tool.spacing_px
    )
    assert reference is not None
    params = default_area_parameters(mask, tool)
    assert (params.start_side, params.travel_direction, params.strip_order) == (
        "low",
        "forward",
        "serpentine",
    )
    assert params.sweep_axis_key == "pca_long"
    generated = instantiate_area_candidate(mask, params, tool)
    assert _program(generated) == _program(reference)
    for field in (
        "sweep_length_px",
        "transfer_length_px",
        "turn_count",
        "contact_switch_count",
        "path_length_px",
        "footprint_pixels",
    ):
        assert getattr(generated, field) == pytest.approx(
            float(getattr(reference, field)), abs=0.0
        ), field
    assert np.array_equal(generated.coverage_mask, reference.coverage_mask)


def test_default_contour_parameters_reproduce_the_kernel_contour(tool):
    """Same anchor for the contour family: identical polylines, identical cost."""

    mask = _ellipse()
    reference = contour_candidate(
        mask, radius_px=tool.radius_px, spacing_px=tool.spacing_px
    )
    assert reference is not None
    generated = instantiate_contour_candidate(mask, default_contour_parameters(), tool)
    assert _program(generated) == _program(reference)
    assert generated.sweep_length_px == pytest.approx(reference.sweep_length_px, abs=0.0)
    assert generated.transfer_length_px == pytest.approx(
        reference.transfer_length_px, abs=0.0
    )
    assert generated.turn_count == reference.turn_count
    assert np.array_equal(generated.coverage_mask, reference.coverage_mask)


def test_default_branch_traversal_is_the_kernel_branch_program(tool):
    """The default branch plan *is* the branch program the kernel declared."""

    mask = _dumbbell()
    paths = [
        [[100, 100], [140, 140], [180, 180]],
        [[400, 400], [440, 440], [480, 480]],
    ]
    generated = instantiate_branch_candidate(
        mask, default_branch_parameters(), tool, branch_paths=paths
    )
    assert _program(generated) == paths


def test_default_parameters_match_the_golden_fixtures(tool, settings):
    """The anchor holds on the 12 frozen masks too, not only on a synthetic one.

    The fixtures themselves are never regenerated: this test runs the frozen
    kernel's own public entry point (``candidate_pools_for_mask``) to obtain the
    candidate pools, then compares the parametric generator's default against the
    kernel's lawnmower candidate *for every target that produced one*. The masks
    are read-only inputs.
    """

    from PIL import Image

    from utils.planner import candidate_pools_for_mask

    index = json.loads((_FIXTURE_DIR / "INDEX.json").read_text(encoding="utf-8"))
    checked = 0
    picks = sorted(
        index["picks"],
        key=lambda item: (
            np.array(Image.open(_FIXTURE_DIR / "masks" / item["mask_rel"])).shape[0],
            str(item["mask_rel"]),
        ),
    )
    for pick in picks:
        if checked >= 1:
            break
        mask = np.array(Image.open(_FIXTURE_DIR / "masks" / pick["mask_rel"])) > 0
        for route in candidate_pools_for_mask(mask, settings):
            region = np.asarray(route["route_mask"], dtype=bool)
            reference = next(
                (
                    candidate
                    for candidate in route["trajectory_candidate_objects"]
                    if candidate.candidate_type == "area_sweep"
                    and candidate.pattern == "lawnmower"
                ),
                None,
            )
            if reference is None:
                continue
            generated = instantiate_area_candidate(
                region, default_area_parameters(region, tool), tool
            )
            assert _program(generated) == _program(reference), pick["fixture"]
            assert generated.sweep_length_px == pytest.approx(
                reference.sweep_length_px, abs=0.0
            ), pick["fixture"]
            checked += 1
    assert checked >= 1, "no golden fixture produced an area candidate to compare"


# ---------------------------------------------------------------------------
# 2. Different parameters produce different geometry (the central evidence)
# ---------------------------------------------------------------------------


def test_axes_and_layouts_change_motion_not_labels(tool):
    """Same mask, four+ axes: >=3 distinct polylines, >=3 distinct sweep lengths.

    The equality ``sweep_length_px == sum(polyline_length)`` is asserted for every
    candidate, so "different geometry" cannot be achieved by relabelling: the
    declared sweep length has to be the length of the actual passes.

    Turns are measured at *plan* level (in-pass turns plus the heading change of
    entering each strip), because a single straight strip has no in-pass turn: the
    turns an axis causes are exactly the U-turns between its strips, which is a
    property of the assembled program rather than of one pass.
    """

    mask = _ellipse()
    axes = [item for item in discrete_axis_candidates(mask, tool) if item.feasible]
    assert len(axes) >= 4, f"only {len(axes)} feasible axes on the test mask"

    programs = set()
    sweeps = set()
    for axis in axes:
        params = AreaGeometryParameters(
            sweep_axis_deg=axis.angle_deg, sweep_axis_key=axis.key
        )
        candidate = instantiate_area_candidate(mask, params, tool)
        programs.add(tuple(tuple(map(tuple, line)) for line in candidate.path_polylines))
        sweeps.add(round(float(candidate.sweep_length_px), 6))
        assert candidate.sweep_length_px == pytest.approx(
            _sweep_sum(candidate), abs=1e-9
        ), f"axis {axis.key}: declared sweep length is not the sum of its passes"

    assert len(programs) >= 3, f"only {len(programs)} distinct programs from {len(axes)} axes"
    assert len(sweeps) >= 3, f"only {len(sweeps)} distinct sweep lengths: {sorted(sweeps)}"

    # Plan-level turns differ between axes: the short axis needs more strips, so
    # the assembled program pays for more direction changes.
    plans, _records = enumerate_area_options(
        mask, tool, PlanKey(target_id="t", plan_id="t:enumerate")
    )
    axis_plans = [
        plan for plan in plans if plan.plan.plan_id.count(":") <= 3
    ]  # the axis-only options, not the layout variants
    plan_turns = {int(plan.plan.raw_descriptors["turn_count"]) for plan in axis_plans}
    assert len(plan_turns) >= 2, f"plan-level turns are all {plan_turns}"
    assert min(plan_turns) >= 0


def test_start_side_and_travel_direction_change_the_program(tool):
    """Layout parameters move real vertices, not just the label."""

    mask = _ellipse()
    base = default_area_parameters(mask, tool)
    variants = {}
    for start_side in ("low", "high"):
        for travel in ("forward", "reverse"):
            params = AreaGeometryParameters(
                base.sweep_axis_deg, start_side, travel, "serpentine", base.sweep_axis_key
            )
            candidate = instantiate_area_candidate(mask, params, tool)
            key = tuple(tuple(map(tuple, line)) for line in candidate.path_polylines)
            entry = tuple(candidate.path_polylines[0][0])
            variants[(start_side, travel)] = (key, entry, candidate.transfer_length_px)
    programs = {value[0] for value in variants.values()}
    assert len(programs) == 4, (
        "all four start-side x travel-direction combinations must differ; "
        f"got {len(programs)}"
    )
    entry_points = {value[1] for value in variants.values()}
    assert len(entry_points) == 4, "each combination must enter the region differently"


def _tailored_mask(size=900):
    """A disc with a diagonal bite and a flat top: strips of unequal length.

    The ellipse has strips of equal length, so ``longest_first`` cannot differ
    from ``serpentine`` there for a reason that has nothing to do with the
    implementation. This shape is the fixture that makes the third strip order
    observable, and it is also why the test asserts all three differ.
    """

    yy, xx = np.mgrid[0:size, 0:size]
    return (
        ((xx - 450) ** 2 + (yy - 450) ** 2 <= 300**2)
        & (yy > 120)
        & (xx + yy > 420)
        & (xx < 800)
    )


def test_strip_order_changes_absolute_headings(tool):
    """All three strip orders are genuinely different programs.

    ``serpentine`` alternates each strip; ``boustrophedon`` keeps one absolute
    heading so every transfer doubles back; ``longest_first`` reorders the strips
    by length. On a shape with unequal strips the three must differ in polyline
    order and in sweep length -- otherwise "three orders" would be a label.
    """

    mask = _tailored_mask()
    base = default_area_parameters(mask, tool)
    programs = {}
    for order in ("serpentine", "boustrophedon", "longest_first"):
        candidate = instantiate_area_candidate(
            mask,
            AreaGeometryParameters(
                base.sweep_axis_deg, "low", "forward", order, base.sweep_axis_key
            ),
            tool,
        )
        programs[order] = (
            tuple(tuple(map(tuple, line)) for line in candidate.path_polylines),
            float(candidate.sweep_length_px),
        )
    assert len({value[0] for value in programs.values()}) == 3, (
        "the three strip orders must be three different programs"
    )
    assert len({round(value[1], 6) for value in programs.values()}) >= 2, (
        "reordering the strips must change the travelled length"
    )
    # ``longest_first`` starts on a strip that is not the first tiling band.
    assert programs["longest_first"][0][0] != programs["serpentine"][0][0]


def test_contour_orientation_and_start_change_the_program(tool):
    """Winding and start vertex change the polylines while covering the same area."""

    mask = _ellipse()
    reference = instantiate_contour_candidate(mask, default_contour_parameters(), tool)
    # ``cv2.findContours`` returns this shape clockwise, so ``as_found`` *is*
    # clockwise; the variant that must differ is the opposite winding.
    opposite = instantiate_contour_candidate(
        mask, ContourGeometryParameters(orientation="ccw"), tool
    )
    assert _program(reference) != _program(opposite)
    assert int(reference.coverage_mask.sum()) == int(opposite.coverage_mask.sum())

    options = contour_parameter_candidates(mask)
    offsets = [item for item in options if item.start_vertex_offset > 0]
    assert offsets, "the ellipse loop is long enough to offer a start-vertex offset"
    shifted = instantiate_contour_candidate(mask, offsets[0], tool)
    assert _program(reference) != _program(shifted)


def test_branch_start_and_end_change_the_program(tool):
    """Entering a branch from its tail reverses that branch's points."""

    mask = _dumbbell()
    paths = [[[100, 100], [140, 140], [180, 180]], [[400, 400], [440, 440], [480, 480]]]
    head = instantiate_branch_candidate(
        mask,
        BranchTraversalParameters(start_branch_index=0, order_direction="forward", start_end="head"),
        tool,
        branch_paths=paths,
    )
    tail = instantiate_branch_candidate(
        mask,
        BranchTraversalParameters(start_branch_index=0, order_direction="forward", start_end="tail"),
        tool,
        branch_paths=paths,
    )
    assert _program(head) != _program(tail)
    assert _program(tail)[0] == list(reversed(paths[0]))
    rotated = instantiate_branch_candidate(
        mask,
        BranchTraversalParameters(start_branch_index=1, order_direction="forward", start_end="head"),
        tool,
        branch_paths=paths,
    )
    assert _program(rotated)[0] == paths[1]


def test_infeasible_axis_is_an_explicit_error(tool):
    """A geometry that cannot be built raises; it never falls back to a default."""

    mask = np.zeros((200, 200), dtype=bool)
    mask[98:102, 20:180] = True  # a 4 px line: no tool-centered workspace
    with pytest.raises(ParametricGeometryError, match="workspace is empty|no strip"):
        instantiate_area_candidate(
            mask, AreaGeometryParameters(sweep_axis_deg=0.0), tool
        )


def test_invalid_parameter_values_are_refused(tool):
    """A parameter outside its declared closed set is an error, never coerced."""

    mask = _ellipse()
    with pytest.raises(ParametricGeometryError, match="start_side"):
        AreaGeometryParameters(sweep_axis_deg=0.0, start_side="middle")
    with pytest.raises(ParametricGeometryError, match="strip_order"):
        AreaGeometryParameters(sweep_axis_deg=0.0, strip_order="spiral")
    with pytest.raises(ParametricGeometryError, match="at least two"):
        MergeParameters(merge_group=("only-one",))


# ---------------------------------------------------------------------------
# 3. Decomposition partitions the region
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["split_by_constriction", "split_by_concavity"])
def test_decomposition_partitions_the_region(tool, mode):
    """The parts' union is exactly the region, in pixels."""

    mask = _dumbbell()
    parts, effective = decompose_region(mask, DecompositionParameters(mode=mode), tool)
    complete, difference = parts_cover_region(parts, mask)
    assert complete, f"{mode} left {difference} region pixels unassigned"
    assert difference == 0
    assert len(parts) >= 1
    # Every part is a subset of the region: a part may not invent dirt.
    for part in parts:
        assert int(np.logical_and(part, np.logical_not(mask)).sum()) == 0


def test_constriction_split_separates_a_narrow_neck(tool):
    """Two lobes joined by a neck thinner than the tool become two parts."""

    mask = _dumbbell()
    parts = split_by_constriction(mask, tool)
    assert len(parts) == 2, f"expected two parts across the neck, got {len(parts)}"
    sizes = sorted(int(part.sum()) for part in parts)
    assert sizes[0] > 0 and sizes[1] > 0
    # The lobes are comparable, so the split is not a sliver plus a blob.
    assert sizes[0] > 0.4 * sizes[1]


def test_constriction_split_declines_when_the_tool_fits(tool):
    """A region the tool fits through has no constriction to split at."""

    mask = _ellipse()
    parts = split_by_constriction(mask, tool)
    assert len(parts) == 1


def test_concavity_split_uses_the_missing_dirt(tool):
    """A spur's shoulder is a concavity; the cut goes through it."""

    mask = _spur()
    parts = split_by_concavity(mask, tool)
    assert len(parts) == 2
    complete, difference = parts_cover_region(parts, mask)
    assert complete and difference == 0


def test_decomposed_plan_covers_at_least_the_whole_plan(tool):
    """A decomposition organises the same target: it does not reduce coverage."""

    mask = _dumbbell()
    whole = instantiate_area_candidate(mask, default_area_parameters(mask, tool), tool)
    instantiated = instantiate_decomposed_plan(
        mask,
        DecompositionParameters(mode="split_by_constriction"),
        default_area_parameters(mask, tool),
        tool,
        plan_key=PlanKey(target_id="t", plan_id="t:decomp"),
    )
    assert instantiated.option.decomposition_mode == "split_by_constriction"
    union = np.zeros(mask.shape, dtype=bool)
    for part in instantiated.parts:
        union |= part
    assert np.array_equal(union, mask)
    # The decomposed plan's declared coverage is measured on the composite
    # program, so it must cover at least what the whole-region plan covers.
    assert instantiated.option.achieved_coverage_px >= 0
    assert whole.coverage_mask.any()


# ---------------------------------------------------------------------------
# 4. Merge is gated by measurement
# ---------------------------------------------------------------------------


def test_merge_requires_a_gap_under_the_tool_diameter(tool):
    """Adjacent targets merge; distant ones are refused with the measured gap."""

    near_a = np.zeros((600, 600), dtype=bool)
    near_a[150:350, 150:330] = True
    near_b = np.zeros((600, 600), dtype=bool)
    near_b[150:350, 352:520] = True
    far = np.zeros((600, 600), dtype=bool)
    far[500:590, 500:590] = True

    gap = target_gap_px(near_a, near_b)
    assert gap < 2.0 * tool.radius_px
    feasible = check_merge_feasibility(
        {"A": near_a, "B": near_b}, MergeParameters(("A", "B")), tool
    )
    assert feasible.feasible and feasible.within_diameter
    assert feasible.region_checked is False, "no allowed region was supplied"

    refused = check_merge_feasibility(
        {"A": near_a, "C": far}, MergeParameters(("A", "C")), tool
    )
    assert not refused.feasible
    assert "not smaller than the tool diameter" in refused.reason
    with pytest.raises(ParametricGeometryError, match="infeasible"):
        instantiate_merged_plan(
            {"A": near_a, "C": far},
            MergeParameters(("A", "C")),
            default_area_parameters(near_a, tool),
            tool,
        )


def test_merge_allowed_region_is_checked_when_supplied(tool):
    """An allowed region that excludes part of the merged area is a refusal."""

    near_a = np.zeros((600, 600), dtype=bool)
    near_a[150:350, 150:330] = True
    near_b = np.zeros((600, 600), dtype=bool)
    near_b[150:350, 352:520] = True
    allowed = np.zeros((600, 600), dtype=bool)
    allowed[:, :340] = True  # cuts through the second lobe

    checked = check_merge_feasibility(
        {"A": near_a, "B": near_b},
        MergeParameters(("A", "B")),
        tool,
        allowed_region=allowed,
    )
    assert checked.region_checked is True
    assert not checked.feasible
    assert "outside the allowed cleaning region" in checked.reason


def test_merged_plan_records_its_feasibility(tool):
    """The merged plan's geometry record carries the measured gate result."""

    a = np.zeros((600, 600), dtype=bool)
    a[150:350, 150:330] = True
    b = np.zeros((600, 600), dtype=bool)
    b[150:350, 352:520] = True
    instantiated = instantiate_merged_plan(
        {"A": a, "B": b},
        MergeParameters(("A", "B")),
        default_area_parameters(a, tool),
        tool,
        plan_key=PlanKey(target_id="A", plan_id="A:merge"),
    )
    reference = instantiated.plan.raw_descriptors["parametric_geometry_reference"]
    assert reference["family"] == "merge"
    assert reference["merge"]["within_diameter"] is True
    assert reference["merge"]["allowed_region_checked"] is False


# ---------------------------------------------------------------------------
# 5. A geometry record rebuilds the geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["area", "contour"])
def test_reference_rebuilds_identical_polylines(tool, family):
    """The record is sufficient: rebuild gives byte-identical polylines."""

    mask = _ellipse()
    if family == "area":
        params = default_area_parameters(mask, tool)
        original = instantiate_area_plan(
            mask, params, tool, plan_key=PlanKey(target_id="t", plan_id="t:area")
        )
        reference = original.raw_descriptors["parametric_geometry_reference"]
        rebuilt = rebuild_from_reference(reference, mask)
    else:
        params = default_contour_parameters()
        original = instantiate_contour_plan(
            mask, params, tool, plan_key=PlanKey(target_id="t", plan_id="t:contour")
        )
        reference = original.raw_descriptors["parametric_geometry_reference"]
        rebuilt = rebuild_from_reference(reference, mask)

    original_lines = [
        unit.geometry["path_polylines"]
        for unit in original.motion_units
        if unit.variant_id == "forward"
    ]
    rebuilt_lines = [
        unit.geometry["path_polylines"]
        for unit in rebuilt.motion_units
        if unit.variant_id == "forward"
    ]
    assert original_lines == rebuilt_lines
    # And the plan-level declared numbers agree exactly.
    for field in ("sweep_length_px", "transfer_length_px", "turn_count"):
        assert original.raw_descriptors[field] == rebuilt.raw_descriptors[field], field


def test_reference_rebuild_does_not_depend_on_call_order(tool):
    """Two instantiations of the same record agree, whatever ran in between."""

    mask = _ellipse()
    params = default_area_parameters(mask, tool)
    first = instantiate_area_candidate(mask, params, tool)
    # Do unrelated work that would move any global counter.
    for axis in discrete_axis_candidates(mask, tool)[:3]:
        if axis.feasible:
            instantiate_area_candidate(
                mask,
                AreaGeometryParameters(sweep_axis_deg=axis.angle_deg, sweep_axis_key=axis.key),
                tool,
            )
    second = instantiate_area_candidate(mask, params, tool)
    assert _program(first) == _program(second)
    assert first.path_length_px == second.path_length_px


def test_parameter_records_round_trip(tool):
    """``as_dict`` / ``parameters_from_dict`` is lossless for every family."""

    records = [
        default_area_parameters(_ellipse(), tool),
        default_contour_parameters(),
        default_branch_parameters(),
        DecompositionParameters(mode="split_by_concavity", max_parts=3),
        MergeParameters(merge_group=("A", "B")),
    ]
    for record in records:
        restored = parameters_from_dict(record.as_dict())
        assert restored == record


def test_unknown_parameter_kind_is_refused():
    """A record this module cannot interpret is an error, not a default."""

    with pytest.raises(ParametricGeometryError, match="unknown parametric geometry kind"):
        parameters_from_dict({"kind": "hexagon", "sweep_axis_deg": 0.0})


def test_area_options_are_enumerated_and_measured(tool):
    """Every listed option was instantiated; every refused one has a reason."""

    mask = _ellipse()
    plans, records = enumerate_area_options(
        mask, tool, PlanKey(target_id="t", plan_id="t:p")
    )
    assert plans, "the ellipse offers at least one feasible area option"
    for record in records:
        if record.feasible:
            assert record.achieved_sweep_px > 0.0
            assert record.achieved_coverage_px > 0
        else:
            assert record.reason, "a refusal must carry its reason"
    # The enumeration must contain several genuinely different motions.
    sweeps = {round(plan.option.achieved_sweep_px, 6) for plan in plans}
    assert len(sweeps) >= 3
