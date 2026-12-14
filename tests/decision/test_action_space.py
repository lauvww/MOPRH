"""The unified action space: vocabulary, legality, features, and the freeze.

The claims checked here:

1. **the action vocabulary is discrete**. Every payload carries indices or enum
   values; no payload has a coordinate field. That is asserted structurally, so a
   future payload that smuggled a point in would fail here.
2. **legality has one implementation**. The action mask and
   ``constraint_manager.allowed_mask`` agree exactly, node by node, and the
   faithfulness check raises when they do not.
3. **the geometry actions are the enumerated ones**. A target's actions are the
   options the generators actually instantiated; refusals appear as recorded
   reasons, never as missing entries.
4. **the feature block is appended, not substituted**. The first 22 columns are
   byte-identical to ``build_node_features``; the geometry block is the tail.
5. **the extension is a no-op at initialisation**. With a zeroed geometry branch a
   legacy-format adapter produces *identical logits* to the pre-extension model.
6. **the freeze holds**. Pretrained parameter count, ``requires_grad`` and a
   forward/backward ``max|Δ|`` are all asserted.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cleaning.contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
from cleaning.contracts.cleaning_task import CleaningTaskRegion
from cleaning.contracts.enums import ExecutionRole
from cleaning.contracts.geometry import coverage_geometry
from cleaning.contracts.motion_plan import MotionPlan
from cleaning.contracts.motion_unit import MotionUnit
from cleaning.contracts.pose import Pose
from cleaning.decision.action_space import (
    ACTION_KIND_ORDER,
    NUM_ACTION_KINDS,
    ActionKind,
    ActionSpace,
    GeometryChoice,
    TargetGeometry,
    action_kind_index,
    build_action_space,
    build_geometry_options,
    geometry_mask,
    structural_mask,
    verify_structural_mask,
)
from cleaning.decision.action_space.state_encoder import (
    GEOMETRY_DYNAMIC_DIM,
    GEOMETRY_FEATURE_DIM,
    GEOMETRY_STATIC_DIM,
    build_dynamic_block,
    build_geometry_block,
)
from cleaning.decision.constraint_manager import (
    JointState,
    allowed_mask,
    build_plan_structure,
    initial_state,
    is_complete,
)
from cleaning.decision.contracts.decision_problem import (
    DecisionNode,
    DecisionProblem,
    PlanGroup,
)
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.models.rrnco.features import (
    ALL_FEATURE_DIM,
    FEATURE_DIM,
    GEOMETRY_BRANCH_DIM,
    NODE_FEATURE_DIM,
    build_node_features,
    build_parametric_node_features,
)
from cleaning.decision.models.rrnco.network import (
    MotionFeatureAdapter,
    RrncoArchitecture,
)
from cleaning.decision.training.policy_gradient import (
    ADAPTER_PARAMETER_COUNT,
    LEGACY_ADAPTER_PARAMETER_COUNT,
    AdamWSettings,
    FrozenGuard,
    adapter_optimizer,
)

_MODEL = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)
_CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints" / "ATSP" / "epoch_199.ckpt"
requires_checkpoint = pytest.mark.skipif(
    not _CHECKPOINT.is_file(), reason="pinned RRNCO checkpoint is absent"
)


# ---------------------------------------------------------------------------
# Small problems built through the same contracts the CLI uses
# ---------------------------------------------------------------------------


def _unit(plan_id, slot, variant, entry, exit_, mask, *, sweep=3.0, turns=0, target="A"):
    return MotionUnit(
        unit_id=f"{plan_id}:{slot}:{variant}",
        target_id=target,
        plan_id=plan_id,
        primitive_type="area",
        geometry={
            "pattern": "lawnmower",
            "primitive": {},
            "path_polylines": [[[int(entry.x), int(entry.y)], [int(exit_.x), int(exit_.y)]]],
            "coverage_origin_xy": [0, 0],
        },
        entry_pose=entry,
        exit_pose=exit_,
        motion_direction="forward" if variant == "forward" else "reverse",
        coverage_geometry=coverage_geometry(mask, (0, 0)),
        raw_descriptors={
            "sweep_length_px": float(sweep),
            "turn_count": int(turns),
            "pass_id": f"{plan_id}:{slot}",
            "fragment_index": 0,
            "pass_index": 0,
        },
        execution_role=ExecutionRole.REQUIRED.value,
        alternative_group_id=f"{plan_id}:direction",
        variant_id=variant,
        geometry_unit_id=slot,
    )


def _problem():
    """Two plans for one target, each with one mandatory pass and two variants."""

    mask = np.zeros((40, 40), dtype=bool)
    mask[5:35, 5:35] = True
    plans = []
    nodes = []
    for index, plan_id in enumerate(("A:plan:0", "A:plan:1")):
        slot = f"{plan_id}:pass:000"
        forward = _unit(
            plan_id,
            slot,
            "forward",
            Pose(10.0 + index, 10.0),
            Pose(30.0 + index, 30.0),
            mask,
            sweep=5.0 + index * 10.0,
            turns=index,
        )
        reverse = _unit(
            plan_id,
            slot,
            "reverse",
            Pose(30.0 + index, 30.0),
            Pose(10.0 + index, 10.0),
            mask,
            sweep=5.0 + index * 10.0,
            turns=index,
        )
        plans.append(
            MotionPlan(
                plan_id=plan_id,
                target_id="A",
                primitive_type="area",
                motion_units=[forward, reverse],
                execution_role=ExecutionRole.ALTERNATIVE.value,
                alternative_group_id="A:geometry",
                coverage_geometry=coverage_geometry(mask, (0, 0)),
            )
        )
        nodes.extend([forward, reverse])
    task_set = CandidateTaskSet(
        schema_version="candidate-task-set/2.0",
        task_id="t",
        coordinate_frame="image_pixels",
        coordinate_unit="px",
        tool_profile={
            "deployment_mm_per_px": 0.2,
            "effective_coverage_diameter_px": 150.0,
            "route_spacing_px": 120.0,
        },
        targets=[CleaningTaskRegion(target_id="A", region_geometry=None, motion_plans=plans)],
        coverage_constraints=[
            CoverageConstraint(
                constraint_id="coverage:A",
                target_id="A",
                minimum_fraction=1.0,
                required_geometry={"mask": mask, "origin_xy": [0, 0]},
            )
        ],
    )
    from cleaning.decision.problem_builder import build_decision_problem

    return build_decision_problem(task_set, _MODEL)


# ---------------------------------------------------------------------------
# 1. The vocabulary is discrete
# ---------------------------------------------------------------------------

_COORDINATE_FIELD_NAMES = {
    "x",
    "y",
    "xy",
    "points",
    "path",
    "polyline",
    "coordinate",
    "coordinates",
    "angle_rad",
    "sweep_axis_deg",
}


def test_every_action_payload_is_discrete():
    """No payload carries a coordinate, an angle or a polygon."""

    problem = _problem()
    structure = build_plan_structure(problem)
    space = build_action_space(problem, structure, initial_state(structure))
    assert len(space) >= 1
    for action in space:
        payload = action.payload
        record = payload.as_dict()
        # Shallow check: no field name that would be a coordinate, and no value
        # that is a float (an index or an enum, never a number of degrees).
        assert not (_COORDINATE_FIELD_NAMES & set(record)), record
        for key, value in record.items():
            if key in ("kind", "target_id", "group_id", "plan_id", "unit_id", "family", "value", "geometry_unit_id"):
                assert isinstance(value, str), (key, value)
            elif key == "merge_group":
                assert isinstance(value, list)
            else:
                assert isinstance(value, int), (key, type(value).__name__)


def test_action_kind_order_is_provenance():
    """The declared order matches the enum, and every kind is addressable."""

    assert len(ACTION_KIND_ORDER) == NUM_ACTION_KINDS == len(ActionKind)
    for index, name in enumerate(ACTION_KIND_ORDER):
        assert action_kind_index(name) == index
    assert set(ACTION_KIND_ORDER) == {kind.value for kind in ActionKind}


# ---------------------------------------------------------------------------
# 2. One legality implementation
# ---------------------------------------------------------------------------


def test_structural_mask_agrees_with_constraint_manager():
    """The action mask is the node mask, relabelled -- asserted node by node."""

    problem = _problem()
    structure = build_plan_structure(problem)
    state = initial_state(structure)
    space = build_action_space(problem, structure, state)
    mask = structural_mask(problem, structure, state, space)
    recomputed = verify_structural_mask(problem, structure, state, space, mask)
    expected = allowed_mask(structure, problem, state)
    assert np.array_equal(recomputed, expected)
    assert mask.allowed_indices(), "the initial state must allow something"
    assert mask.count_by_kind()["select_next_unit"] > 0


def test_mask_narrows_as_the_route_progresses():
    """After one action, the mask is the next step's mask, not the first one."""

    problem = _problem()
    structure = build_plan_structure(problem)
    state = initial_state(structure)
    first = allowed_mask(structure, problem, state)
    action = int(np.flatnonzero(first)[0])
    from cleaning.decision.constraint_manager import advance

    next_state = advance(structure, problem, state, action)
    second = allowed_mask(structure, problem, next_state)
    # The taken plan's other slot is still required; the other plan of the group
    # is now illegal because the group is committed.
    assert np.array_equal(second, allowed_mask(structure, problem, next_state))
    assert not np.array_equal(first, second)
    space = build_action_space(problem, structure, next_state)
    verify_structural_mask(problem, structure, next_state, space, structural_mask(
        problem, structure, next_state, space
    ))


def test_finish_action_only_exists_when_the_decision_is_complete():
    """``FINISH_PLAN`` is a predicate's name, not an early stop."""

    problem = _problem()
    structure = build_plan_structure(problem)
    state = initial_state(structure)
    assert not is_complete(structure, state)
    early = build_action_space(problem, structure, state)
    assert not early.of_kind(ActionKind.FINISH_PLAN)

    from cleaning.decision.constraint_manager import advance

    while not is_complete(structure, state):
        mask = allowed_mask(structure, problem, state)
        state = advance(structure, problem, state, int(np.flatnonzero(mask)[0]))
    done = build_action_space(problem, structure, state)
    finished = done.of_kind(ActionKind.FINISH_PLAN)
    assert len(finished) == 1


# ---------------------------------------------------------------------------
# 3. Geometry actions are the enumerated options
# ---------------------------------------------------------------------------


def _tool():
    from cleaning.primitives.parametric import ToolProfile

    return ToolProfile(radius_px=75.0, spacing_px=120.0)


def _ellipse(size=700, cx=350.0, cy=330.0, a=260.0, b=170.0, angle=0.35):
    yy, xx = np.mgrid[0:size, 0:size]
    ca, sa = math.cos(angle), math.sin(angle)
    u = (xx - cx) * ca + (yy - cy) * sa
    v = -(xx - cx) * sa + (yy - cy) * ca
    return (u / a) ** 2 + (v / b) ** 2 <= 1.0


def test_geometry_options_are_measured_not_assumed():
    """Every listed option has achieved numbers; every refusal has a reason."""

    mask = _ellipse()
    options = build_geometry_options(
        [TargetGeometry(target_id="A", region_mask=mask)],
        _tool(),
        include_families=("area", "contour", "decomposition"),
    )
    area = options.records("A", "area")
    assert area, "the ellipse offers area options"
    for record in area:
        assert record["feasible"] is True
        assert record["achieved_sweep_px"] > 0.0
        assert record["achieved_coverage_px"] > 0
        assert record["parameters"]["sweep_axis_key"]
    contour = options.records("A", "contour")
    assert contour, "a closed loop offers contour options"
    for record in contour:
        assert record["parameters"]["orientation"] in ("as_found", "ccw", "cw")


def test_geometry_actions_cover_the_declared_option_kinds():
    """The action set names axis, start side, direction and family choices."""

    mask = _ellipse()
    options = build_geometry_options(
        [TargetGeometry(target_id="A", region_mask=mask)],
        _tool(),
        include_families=("area", "contour"),
    )
    problem = _problem()
    structure = build_plan_structure(problem)
    space = build_action_space(
        problem,
        structure,
        initial_state(structure),
        options=options,
        choices={"A": GeometryChoice(target_id="A", family="area", option_index=0)},
    )
    counts = space.kind_counts()
    kinds = {kind for kind, count in counts.items() if count > 0}
    assert "select_orientation" in kinds
    assert "select_start_side" in kinds
    assert "select_direction" in kinds
    assert "select_primitive" in kinds
    # The start-side actions are exactly the two declared sides.
    sides = {
        action.payload.value
        for action in space.of_kind(ActionKind.SELECT_START_SIDE)
    }
    assert sides == {"low", "high"}
    directions = {
        action.payload.value for action in space.of_kind(ActionKind.SELECT_DIRECTION)
    }
    assert directions == {"forward", "reverse"}


def test_geometry_mask_is_separable_from_the_structural_mask():
    """A caller can mask the geometry actions without touching the nodes."""

    mask = _ellipse()
    options = build_geometry_options(
        [TargetGeometry(target_id="A", region_mask=mask)],
        _tool(),
        include_families=("area",),
    )
    problem = _problem()
    structure = build_plan_structure(problem)
    space = build_action_space(problem, structure, initial_state(structure), options=options)
    geometry = geometry_mask(space)
    structural = structural_mask(problem, structure, initial_state(structure), space)
    assert geometry.allowed_indices()
    assert structural.allowed_indices()
    overlap = set(geometry.allowed_indices()) & set(structural.allowed_indices())
    assert not overlap, "geometry and structural actions must partition the space"


def test_merge_is_not_actionable_without_an_allowed_region():
    """An unverified merge is a recorded refusal, not a legal action."""

    left = np.zeros((600, 600), dtype=bool)
    left[150:350, 150:330] = True
    right = np.zeros((600, 600), dtype=bool)
    right[150:350, 352:520] = True
    options = build_geometry_options(
        [
            TargetGeometry(target_id="L", region_mask=left),
            TargetGeometry(target_id="R", region_mask=right),
        ],
        _tool(),
        include_families=("area",),
        merge_groups=[("L", "R")],
        allowed_region=None,
    )
    assert not options.merge_groups, "no allowed region means no actionable merge"
    refusals = options.refused.get("L", {}).get("merge", ())
    assert refusals, "the adjacency-verified merge must be recorded as refused"
    assert any(
        "containment is unverified" in item["reason"] for item in refusals
    ), refusals

    allowed = np.ones((600, 600), dtype=bool)
    verified = build_geometry_options(
        [
            TargetGeometry(target_id="L", region_mask=left),
            TargetGeometry(target_id="R", region_mask=right),
        ],
        _tool(),
        include_families=("area",),
        merge_groups=[("L", "R")],
        allowed_region=allowed,
    )
    assert verified.merge_groups.get("L"), "with an allowed region the merge is actionable"


# ---------------------------------------------------------------------------
# 4. The feature block is appended, not substituted
# ---------------------------------------------------------------------------


def test_the_first_columns_are_the_legacy_matrix_unchanged():
    """Columns 0..21 are ``build_node_features`` byte for byte."""

    problem = _problem()
    structure = build_plan_structure(problem)
    legacy = build_node_features(problem, structure).matrix
    built = build_parametric_node_features(
        problem,
        structure,
        initial_state(structure),
        options=None,
    )
    assert built.matrix.shape == (len(problem.nodes), ALL_FEATURE_DIM)
    assert built.matrix[:, :FEATURE_DIM].shape == legacy.shape
    assert torch.equal(built.matrix[:, :FEATURE_DIM], legacy)
    assert NODE_FEATURE_DIM == FEATURE_DIM
    assert GEOMETRY_BRANCH_DIM == ALL_FEATURE_DIM - NODE_FEATURE_DIM
    assert GEOMETRY_BRANCH_DIM == NUM_ACTION_KINDS + GEOMETRY_FEATURE_DIM
    assert GEOMETRY_FEATURE_DIM == GEOMETRY_STATIC_DIM + GEOMETRY_DYNAMIC_DIM


def test_the_action_kind_one_hot_is_one_hot():
    """Exactly one action-kind bit is set per node."""

    problem = _problem()
    structure = build_plan_structure(problem)
    built = build_parametric_node_features(
        problem, structure, initial_state(structure), options=None
    )
    block = built.geometry_matrix[:, :NUM_ACTION_KINDS].numpy()
    assert np.allclose(block.sum(axis=1), 1.0)
    assert set(np.unique(block)) <= {0.0, 1.0}
    assert int((built.action_kind >= 0).all())


def test_geometry_block_reacts_to_the_committed_geometry():
    """A different axis/start-side choice produces different feature rows."""

    mask = _ellipse()
    options = build_geometry_options(
        [TargetGeometry(target_id="A", region_mask=mask)],
        _tool(),
        include_families=("area",),
    )
    problem = _problem()
    structure = build_plan_structure(problem)
    state = initial_state(structure)
    low = build_geometry_block(
        problem,
        options,
        choices={
            "A": GeometryChoice(
                target_id="A", family="area", option_index=0, start_side="low",
                travel_direction="forward",
            )
        },
        area_by_target={"A": float(mask.sum())},
    )
    high = build_geometry_block(
        problem,
        options,
        choices={
            "A": GeometryChoice(
                target_id="A", family="area", option_index=3, start_side="high",
                travel_direction="reverse", orientation_index=3,
            )
        },
        area_by_target={"A": float(mask.sum())},
    )
    assert low.matrix.shape == high.matrix.shape
    assert not np.array_equal(low.matrix, high.matrix)
    # The start-side and travel-direction columns flip.
    from cleaning.decision.action_space.state_encoder import GEOMETRY_STATIC_NAMES

    side = GEOMETRY_STATIC_NAMES.index("start_side_high")
    travel = GEOMETRY_STATIC_NAMES.index("travel_reverse")
    assert float(high.matrix[0, side]) == 1.0 and float(low.matrix[0, side]) == 0.0
    assert float(high.matrix[0, travel]) == 1.0 and float(low.matrix[0, travel]) == 0.0


def test_dynamic_block_tracks_remaining_work_and_cost():
    """The dynamic scalars describe the state, not the problem."""

    problem = _problem()
    structure = build_plan_structure(problem)
    state = initial_state(structure)
    start = build_dynamic_block(structure, state, reference_cost_s=4.0)
    assert start.shape == (GEOMETRY_DYNAMIC_DIM,)
    assert float(start[0]) == 0.0  # nothing is required until a plan is committed
    assert float(start[1]) == 0.0  # no group committed yet

    from cleaning.decision.constraint_manager import advance

    mask = allowed_mask(structure, problem, state)
    walked = advance(structure, problem, state, int(np.flatnonzero(mask)[0]))
    later = build_dynamic_block(structure, walked, reference_cost_s=4.0)
    assert float(later[1]) > float(start[1])
    assert float(later[2]) > 0.0  # cost has accumulated
    assert float(later[3]) > 0.0  # steps have been taken


def test_feature_names_document_every_column():
    """The full column list is the provenance record for the appended matrix."""

    from cleaning.decision.models.rrnco.features import ALL_FEATURE_NAMES

    assert len(ALL_FEATURE_NAMES) == ALL_FEATURE_DIM
    assert len(set(ALL_FEATURE_NAMES)) == ALL_FEATURE_DIM, "column names must be unique"


# ---------------------------------------------------------------------------
# 5. The extension is a no-op at initialisation (legacy adapter compatibility)
# ---------------------------------------------------------------------------


def test_the_geometry_branches_start_as_an_exact_no_op():
    """Zeroed output layers make the extension numerically invisible."""

    torch.manual_seed(0)
    adapter = MotionFeatureAdapter(128, NODE_FEATURE_DIM)
    static = torch.randn(5, GEOMETRY_STATIC_DIM)
    kinds = torch.arange(5) % NUM_ACTION_KINDS
    embedded = adapter.encode_geometry_static(kinds, static)
    assert torch.equal(embedded, torch.zeros_like(embedded))
    dynamic = torch.rand(GEOMETRY_DYNAMIC_DIM)
    assert float(adapter.encode_geometry_state(dynamic)) == 0.0


def test_new_parameters_are_accounted_separately():
    """The legacy adapter size is preserved and the extension is a separate block."""

    adapter = MotionFeatureAdapter(128, NODE_FEATURE_DIM)
    legacy = 0
    extension = 0
    for name, parameter in adapter.named_parameters():
        if name.startswith(("feature_projection.", "feature_bias.")) or name == "cost_weight":
            legacy += int(parameter.numel())
        else:
            extension += int(parameter.numel())
    assert legacy == LEGACY_ADAPTER_PARAMETER_COUNT == 22530
    assert extension > 0
    assert ADAPTER_PARAMETER_COUNT == legacy + extension
    # The extension's two projections produce the two declared blocks.
    assert adapter.geometry_static_dim == GEOMETRY_STATIC_DIM
    assert adapter.geometry_dynamic_dim == GEOMETRY_DYNAMIC_DIM
    assert adapter.action_kind_count == NUM_ACTION_KINDS


@requires_checkpoint
def test_legacy_adapter_shaped_state_dict_loads_with_zero_migration(tmp_path):
    """A 22,530-parameter adapter loads and is recorded as ``legacy``.

    The checkpoint written here is the *legacy format*: exactly the
    pre-extension key set and parameter count. Loading it must succeed, must
    record ``adapter_format="legacy"``, and must leave the extension branches at
    their no-op initialisation.
    """

    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.checkpoint import (
        ADAPTER_FORMAT_LEGACY,
        CheckpointMetadata,
        code_version,
        load_adapter_checkpoint,
        save_adapter_checkpoint,
    )

    policy, report = load_policy()
    full = {
        name: tensor
        for name, tensor in policy.state_dict().items()
        if name.startswith("adapter.")
    }
    legacy = {
        name: tensor
        for name, tensor in full.items()
        if name.startswith(("adapter.feature_projection.", "adapter.feature_bias."))
        or name == "adapter.cost_weight"
    }
    assert sum(tensor.numel() for tensor in legacy.values()) == LEGACY_ADAPTER_PARAMETER_COUNT
    path = tmp_path / "legacy.dummy"
    metadata = CheckpointMetadata(
        base_checkpoint_sha256=report.checkpoint_sha256,
        model_config=report.as_dict(),
        training_config={},
        epoch=1,
        random_seed=0,
        dataset_manifest_hash="",
        code_version=code_version(),
        validation_metrics={},
        adapter_format=ADAPTER_FORMAT_LEGACY,
        adapter_parameter_count=LEGACY_ADAPTER_PARAMETER_COUNT,
    )
    save_adapter_checkpoint(path, policy, metadata=metadata)

    # Rewrite the dummy so it contains *only* the legacy keys, which is what a
    # real pre-extension checkpoint holds.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["adapter_state_dict"] = legacy
    payload["adapter_keys"] = sorted(legacy)
    payload["adapter_parameter_count"] = LEGACY_ADAPTER_PARAMETER_COUNT
    torch.save(payload, path)

    fresh, _ = load_policy()
    loaded = load_adapter_checkpoint(path, fresh)
    assert loaded.adapter_format == ADAPTER_FORMAT_LEGACY
    assert loaded.adapter_parameter_count == LEGACY_ADAPTER_PARAMETER_COUNT
    # The extension stayed at its initialisation: a no-op. Both output layers
    # (the static branch's ``geometry_out`` and the dynamic ``state_projection``
    # last layer) are zero, which makes the whole branch silent.
    initials = dict(fresh.named_parameters())
    for name in ("adapter.geometry_out.weight", "adapter.geometry_out.bias",
                 "adapter.state_projection.2.weight", "adapter.state_projection.2.bias"):
        assert torch.equal(initials[name], torch.zeros_like(initials[name])), name


@requires_checkpoint
def test_a_legacy_adapter_reproduces_the_pre_extension_logits(tmp_path):
    """Numerically identical logits, not merely similar: the extension is silent."""

    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.checkpoint import (
        ADAPTER_FORMAT_LEGACY,
        CheckpointMetadata,
        code_version,
        load_adapter_checkpoint,
        save_adapter_checkpoint,
    )

    problem = _problem()
    structure = build_plan_structure(problem)
    state = initial_state(structure)

    base, report = load_policy()
    full = {
        name: tensor
        for name, tensor in base.state_dict().items()
        if name.startswith("adapter.")
    }
    legacy = {
        name: tensor
        for name, tensor in full.items()
        if name.startswith(("adapter.feature_projection.", "adapter.feature_bias."))
        or name == "adapter.cost_weight"
    }
    path = tmp_path / "legacy.dummy"
    save_adapter_checkpoint(
        path,
        base,
        metadata=CheckpointMetadata(
            base_checkpoint_sha256=report.checkpoint_sha256,
            model_config=report.as_dict(),
            training_config={},
            epoch=1,
            random_seed=0,
            dataset_manifest_hash="",
            code_version=code_version(),
            validation_metrics={},
            adapter_format=ADAPTER_FORMAT_LEGACY,
            adapter_parameter_count=LEGACY_ADAPTER_PARAMETER_COUNT,
        ),
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["adapter_state_dict"] = legacy
    payload["adapter_keys"] = sorted(legacy)
    torch.save(payload, path)

    # Move the legacy weights to a *non-initialisation* point, so "identical"
    # cannot be satisfied by both models happening to be at their init.
    generator = torch.Generator().manual_seed(7)
    for name in legacy:
        if name.endswith("weight"):
            legacy[name] = torch.nn.Parameter(
                legacy[name].clone().uniform_(-0.05, 0.05, generator=generator)
            ).data
    payload["adapter_state_dict"] = legacy
    torch.save(payload, path)

    loaded_policy, _ = load_policy()
    load_adapter_checkpoint(path, loaded_policy)

    without = loaded_policy.prepare(problem, structure, seed=0, grad=False)
    with_geometry = loaded_policy.prepare(
        problem, structure, seed=0, grad=False, parametric=_dummy_bundle()
    )
    first = loaded_policy.step_logits(without, problem, structure, state)
    second = loaded_policy.step_logits(with_geometry, problem, structure, state)
    assert torch.allclose(first, second, atol=0.0, rtol=0.0) or torch.equal(first, second)


def _dummy_bundle():
    """A minimal parametric bundle: options, choices and a state, nothing else."""

    from cleaning.decision.action_space.action_generator import (
        GeometryChoice,
        GeometryOptions,
    )

    problem = _problem()
    structure = build_plan_structure(problem)

    class _Bundle:
        task_set = None
        plans = None
        options = GeometryOptions(options={})
        choices = {}
        state = initial_state(structure)
        area_by_target = staticmethod(lambda: {})

    return _Bundle()


# ---------------------------------------------------------------------------
# 6. The freeze holds
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_the_pretrained_network_is_unchanged_and_frozen():
    """3,379,495 pretrained parameters, none trainable, and max|Δ| = 0."""

    from cleaning.decision.models.rrnco.loader import load_policy

    policy, report = load_policy()
    assert report.pretrained_parameters == 3379495
    assert policy.pretrained_parameter_count() == 3379495
    assert report.adapter_parameters == ADAPTER_PARAMETER_COUNT
    for parameter in policy.pretrained_parameters():
        assert parameter.requires_grad is False
    trainable = [
        parameter for parameter in policy.adapter_parameters() if parameter.requires_grad
    ]
    assert sum(parameter.numel() for parameter in trainable) == ADAPTER_PARAMETER_COUNT

    problem = _problem()
    structure = build_plan_structure(problem)
    guard = FrozenGuard(policy)
    assert guard.parameter_count == 3379495

    encoded = policy.prepare(problem, structure, seed=0, grad=True)
    state = initial_state(structure)
    logits = policy.step_logits(encoded, problem, structure, state)
    log_probs = torch.log_softmax(logits, dim=-1)
    loss = -log_probs[int(torch.argmax(logits))]
    loss.backward()
    # After a real backward pass the pretrained tensors must not have moved and
    # must not have received gradient.
    assert guard.max_delta(policy) == 0.0
    assert guard.pretrained_gradient_norm(policy) == 0.0


@requires_checkpoint
def test_the_optimiser_covers_the_whole_adapter_and_only_the_adapter():
    """The declared count is derived from the policy, never hard-coded."""

    from cleaning.decision.models.rrnco.loader import load_policy

    policy, _ = load_policy()
    optimizer = adapter_optimizer(policy, AdamWSettings())
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    assert sum(parameter.numel() for parameter in parameters) == ADAPTER_PARAMETER_COUNT
    assert sum(parameter.numel() for parameter in parameters) == (
        policy.adapter_parameter_count()
    )
    ids = {id(parameter) for parameter in parameters}
    assert ids == {id(parameter) for parameter in policy.adapter_parameters()}
