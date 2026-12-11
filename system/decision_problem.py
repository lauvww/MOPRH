"""The candidate-level decision problem: one cluster per target, one node per candidate.

PRISM's decision layer used to be two independent steps: arbitrate each target
on its own (pick the cheapest pool member), then sequence the chosen members.
That is a *two-stage* relaxation of what is really one problem. Choosing a
candidate changes where the tool enters and leaves a target, so it changes the
cost of visiting that target between two neighbours; choosing the order changes
which candidate is cheapest. The two decisions are coupled.

``DecisionProblem`` is the data structure that makes the coupled problem
explicit, in the vocabulary a generalized TSP (GTSP) solver expects:

* every target is a **cluster**;
* every pool member of that target is a **candidate node** of that cluster;
* exactly one candidate per cluster is visited;
* visiting a candidate costs its own cleaning time once -- never twice, never
  as part of a transition;
* moving between candidates costs a transfer priced from the exiting
  candidate's exit pose to the entering candidate's entry pose;
* the path is **open**: a fixed start may be supplied, no return leg is
  invented.

The structure is deliberately plain data -- numpy arrays plus identifier
tuples -- so it can be serialised, diffed and handed to a decoder without the
decoder reaching back into the planner. Two serialisations are provided:

* ``to_payload`` / ``from_payload`` -- JSON-compatible nested lists, for
  provenance and for tests that must not depend on numpy on disk;
* ``to_npz`` / ``from_npz`` -- one compressed archive, the transport format for
  anything of realistic size (the JSON form materialises every matrix entry).

Padding: a decoder consumes fixed-shape tensors, but candidate counts differ
per scene (and per target). ``to_padded`` produces arrays of a requested size
with a boolean ``valid`` mask and a ``cluster_index`` array; padded slots carry
zero rows/columns and cluster ``-1``. ``from_padded`` reconstructs the problem
and rejects any padded slot that is not actually empty, so a mask bug cannot
silently turn padding into fake candidates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .ordering_input import (
    TerminalPose,
    build_transition_matrices,
    polyline_heading,
    visit_positions_mm,
)


class DecisionProblemError(ValueError):
    """A decision problem is malformed or cannot be built from a plan."""


#: Serialisation format tag, stored in every payload so a reader can refuse a
#: format it does not understand instead of misreading fields.
PAYLOAD_FORMAT = "prism-decision-problem/1"

#: Fields the trained policy's forward pass actually consumes.
POLICY_INPUT_FIELDS = ("time_s", "coords_mm")

#: Fields that are deliberately NOT policy inputs, with the reason each one is
#: still carried. Declaring this here (and asserting it in the test suite) is
#: what stops the problem from accumulating plausible-looking tensors that no
#: code ever reads: a field is either consumed by the decoder, or it is labelled
#: as an audit/evaluator quantity.
EVALUATOR_ONLY_FIELDS = {
    "distance_mm": (
        "straight-line travel, a labelled lower bound; time_s prices the same "
        "geometry plus per-edge turn and contact terms, so feeding both would "
        "claim two different prices for one motion and let the decoder pick "
        "whichever is cheaper"
    ),
    "phi_rad": (
        "bearing of the exit->entry vector, kept for audit; it is not an "
        "independent engineering quantity: the object turns at its own exit "
        "heading and must arrive at its own entry heading, so the transfer "
        "claim can only hold for a compatible pair, and the frozen model prices "
        "a heading CHANGE, not a bearing"
    ),
    "delta_heading_rad": (
        "the turn that produced the turn term inside time_s; retained so the "
        "originating angle is auditable rather than only its bucketed effect"
    ),
    "internal_time_s": (
        "the candidate's own cleaning time, billed once by the deterministic "
        "evaluator (total_time_s); it is not a transition, so a decoder that "
        "prices moves must not consume it"
    ),
}


@dataclass
class DecisionProblem:
    """One GTSP instance: candidates grouped into clusters.

    Shapes: ``coords_mm (n, 2)``, ``distance_mm (n, n)``, ``time_s (n, n)``,
    ``phi_rad (n, n)``, ``delta_heading_rad (n, n)``, ``internal_time_s (n,)``,
    ``transition_feasible (n, n)``. ``cluster_ids`` has length ``n`` and is the
    cluster each candidate belongs to.

    ``time_s`` prices transitions only; ``internal_time_s`` is the candidate's
    own cleaning time and is billed once, when the candidate is visited. The
    two are separate arrays rather than one merged number precisely so that a
    decoder cannot accidentally charge local cleaning per move.
    """

    candidate_ids: Tuple[str, ...]
    cluster_ids: Tuple[int, ...]
    coords_mm: np.ndarray
    distance_mm: np.ndarray
    time_s: np.ndarray
    phi_rad: np.ndarray
    delta_heading_rad: np.ndarray
    internal_time_s: np.ndarray
    transition_feasible: np.ndarray
    entry_poses: Tuple[TerminalPose, ...] = ()
    exit_poses: Tuple[TerminalPose, ...] = ()
    depot_pose: Optional[TerminalPose] = None
    scene_id: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.candidate_ids)
        if len(self.cluster_ids) != n:
            raise DecisionProblemError(
                f"cluster_ids has {len(self.cluster_ids)} entries for {n} candidates"
            )
        if n == 0:
            raise DecisionProblemError("a decision problem needs at least one candidate")
        if len(set(self.candidate_ids)) != n:
            duplicates = sorted(
                {
                    candidate_id
                    for candidate_id in self.candidate_ids
                    if self.candidate_ids.count(candidate_id) > 1
                }
            )
            raise DecisionProblemError(
                f"candidate ids must be unique; duplicated: {duplicates[:8]}"
            )
        if any(not str(candidate_id) for candidate_id in self.candidate_ids):
            raise DecisionProblemError("candidate ids must be non-empty strings")
        if any(int(cluster) < 0 for cluster in self.cluster_ids):
            raise DecisionProblemError("cluster ids must be non-negative")
        distinct_clusters = sorted({int(cluster) for cluster in self.cluster_ids})
        if distinct_clusters != list(range(len(distinct_clusters))):
            raise DecisionProblemError(
                "cluster ids must be contiguous from 0, got "
                f"{distinct_clusters[:8]}. An empty cluster is not "
                "representable, and a gap would silently vanish from the tour."
            )

        expected_shapes = {
            "coords_mm": (n, 2),
            "distance_mm": (n, n),
            "time_s": (n, n),
            "phi_rad": (n, n),
            "delta_heading_rad": (n, n),
            "internal_time_s": (n,),
            "transition_feasible": (n, n),
        }
        for name, shape in expected_shapes.items():
            value = np.asarray(getattr(self, name))
            if value.shape != shape:
                raise DecisionProblemError(
                    f"{name} has shape {value.shape}, expected {shape} for {n} "
                    "candidates"
                )
            setattr(self, name, value)
        if self.transition_feasible.dtype != bool:
            raise DecisionProblemError("transition_feasible must be boolean")
        if np.any(np.diag(self.transition_feasible)):
            raise DecisionProblemError(
                "the diagonal of transition_feasible must be False: moving from a "
                "candidate to itself is not a transition"
            )
        if np.any(~np.isfinite(self.distance_mm)) or np.any(
            ~np.isfinite(self.time_s)
        ):
            raise DecisionProblemError(
                "distance_mm and time_s must be finite; a NaN transition would "
                "silently poison any ordering cost"
            )
        if np.any(np.asarray(self.internal_time_s) < 0.0):
            raise DecisionProblemError("internal_time_s must be non-negative")
        if self.entry_poses and len(self.entry_poses) != n:
            raise DecisionProblemError(
                f"entry_poses has {len(self.entry_poses)} entries for {n} candidates"
            )
        if self.exit_poses and len(self.exit_poses) != n:
            raise DecisionProblemError(
                f"exit_poses has {len(self.exit_poses)} entries for {n} candidates"
            )

    # -- construction ------------------------------------------------------

    @classmethod
    def from_terminals(
        cls,
        *,
        candidate_ids: Sequence[str],
        cluster_ids: Sequence[int],
        entry_poses: Sequence[TerminalPose],
        exit_poses: Sequence[TerminalPose],
        internal_time_s,
        model,
        depot_pose: Optional[TerminalPose] = None,
        turn_threshold_deg: Optional[float] = None,
        scene_id: str = "",
        metadata: Optional[Dict[str, object]] = None,
    ) -> "DecisionProblem":
        """Build the whole problem from terminal poses and the cost model.

        This is the *only* place the four transition quantities are derived, so
        ``distance_mm``, ``time_s``, ``phi_rad`` and ``delta_heading_rad``
        cannot disagree with each other or with the poses they describe:

        * ``distance_mm`` -- exit_i -> entry_j straight line, a labelled lower
          bound;
        * ``delta_heading_rad`` -- the turn between the exit heading at i and
          the entry heading at j;
        * ``time_s`` -- travel priced at transfer speed, one payable turn when
          the heading delta crosses the measurement threshold, one contact
          engagement;
        * ``phi_rad`` -- bearing of the same exit_i -> entry_j vector.

        ``coords_mm`` is the visit midpoint in millimetres, the single
        coordinate a one-node-per-visit encoder can consume.
        """

        kwargs = (
            {}
            if turn_threshold_deg is None
            else {"turn_threshold_deg": float(turn_threshold_deg)}
        )
        matrices = build_transition_matrices(
            entry_poses, exit_poses, model, **kwargs
        )
        return cls.from_arrays(
            candidate_ids=candidate_ids,
            cluster_ids=cluster_ids,
            coords_mm=visit_positions_mm(entry_poses, exit_poses, model),
            distance_mm=matrices.distance_mm,
            time_s=matrices.time_s,
            phi_rad=matrices.phi_rad,
            delta_heading_rad=matrices.delta_heading_rad,
            internal_time_s=internal_time_s,
            transition_feasible=matrices.feasible,
            entry_poses=entry_poses,
            exit_poses=exit_poses,
            depot_pose=depot_pose,
            scene_id=scene_id,
            metadata={
                "distance_kind": matrices.distance_kind,
                "turn_threshold_deg": float(matrices.turn_threshold_deg),
                "turn_time_rule": matrices.turn_time_rule,
                "mm_per_px": float(model.mm_per_px),
                **dict(metadata or {}),
            },
        )

    @classmethod
    def from_arrays(
        cls,
        *,
        candidate_ids: Sequence[str],
        cluster_ids: Sequence[int],
        coords_mm,
        distance_mm,
        time_s,
        internal_time_s,
        phi_rad=None,
        delta_heading_rad=None,
        transition_feasible=None,
        entry_poses: Sequence[TerminalPose] = (),
        exit_poses: Sequence[TerminalPose] = (),
        depot_pose: Optional[TerminalPose] = None,
        scene_id: str = "",
        metadata: Optional[Dict[str, object]] = None,
    ) -> "DecisionProblem":
        """Build a legal instance from raw arrays, applying the two invariants.

        Every construction site needs the same two facts to be true: "move to
        yourself" is not a transition, and "switch to a sibling candidate of the
        same cluster" is not either (one candidate per cluster). Applying them
        here means a caller cannot forget one and get a problem that looks valid
        but allows a tour to visit a target twice.
        """

        identifiers = tuple(str(value) for value in candidate_ids)
        clusters = tuple(int(value) for value in cluster_ids)
        n = len(identifiers)
        if len(clusters) != n:
            raise DecisionProblemError(
                f"cluster_ids has {len(clusters)} entries for {n} candidates"
            )
        coords = _shaped(coords_mm, (n, 2), "coords_mm")
        distance = _shaped(distance_mm, (n, n), "distance_mm")
        times = _shaped(time_s, (n, n), "time_s")
        internal = _shaped(internal_time_s, (n,), "internal_time_s")
        bearing = (
            np.full((n, n), np.nan)
            if phi_rad is None
            else _shaped(phi_rad, (n, n), "phi_rad")
        )
        heading_delta = (
            np.zeros((n, n))
            if delta_heading_rad is None
            else _shaped(delta_heading_rad, (n, n), "delta_heading_rad")
        )
        feasible = (
            np.ones((n, n), dtype=bool)
            if transition_feasible is None
            else np.asarray(transition_feasible, dtype=bool)
        )
        if feasible.shape != (n, n):
            raise DecisionProblemError(
                f"transition_feasible has shape {feasible.shape}, expected "
                f"{(n, n)}"
            )
        feasible = feasible.copy()
        np.fill_diagonal(feasible, False)
        for index in range(n):
            for other in range(n):
                if clusters[index] == clusters[other]:
                    feasible[index, other] = False
        np.fill_diagonal(bearing, np.nan)
        return cls(
            candidate_ids=identifiers,
            cluster_ids=clusters,
            coords_mm=coords,
            distance_mm=distance,
            time_s=times,
            phi_rad=bearing,
            delta_heading_rad=heading_delta,
            internal_time_s=internal,
            transition_feasible=feasible,
            entry_poses=tuple(entry_poses),
            exit_poses=tuple(exit_poses),
            depot_pose=depot_pose,
            scene_id=str(scene_id),
            metadata=dict(metadata or {}),
        )

    @property
    def num_candidates(self) -> int:
        return len(self.candidate_ids)

    @property
    def num_clusters(self) -> int:
        return len({int(cluster) for cluster in self.cluster_ids})

    def cluster_members(self) -> List[List[int]]:
        """Candidate indices per cluster, ordered by cluster id."""

        members: Dict[int, List[int]] = {
            cluster: [] for cluster in range(self.num_clusters)
        }
        for index, cluster in enumerate(self.cluster_ids):
            members[int(cluster)].append(index)
        return [members[cluster] for cluster in range(self.num_clusters)]

    def cluster_of(self, candidate_index: int) -> int:
        return int(self.cluster_ids[int(candidate_index)])

    def cluster_member_mask(self) -> np.ndarray:
        """``(num_clusters, num_candidates)`` boolean membership matrix."""

        mask = np.zeros((self.num_clusters, self.num_candidates), dtype=bool)
        for index, cluster in enumerate(self.cluster_ids):
            mask[int(cluster), index] = True
        return mask

    def candidates_without_incoming_transition(self) -> List[int]:
        """Candidates that no other candidate can reach.

        Not an error by itself -- the first candidate needs no incoming edge --
        but a *second* such candidate is unreachable in any tour, so a decoder
        that meets one must say so rather than emit a partial order.
        """

        return [
            int(index)
            for index in range(self.num_candidates)
            if not self.transition_feasible[:, index].any()
        ]

    def empty_clusters(self) -> List[int]:
        members = self.cluster_members()
        return [cluster for cluster, items in enumerate(members) if not items]

    # -- padding -----------------------------------------------------------

    def to_padded(self, pad_to: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Fixed-shape tensors plus a valid mask, for a decoder's batch dim.

        Padded rows/columns are zero and padded slots carry cluster ``-1`` and
        an empty candidate id, so nothing that reads the tensors can mistake
        padding for a candidate.
        """

        n = self.num_candidates
        size = int(pad_to) if pad_to is not None else n
        if size < n:
            raise DecisionProblemError(
                f"pad_to={size} is smaller than the {n} candidates"
            )
        valid = np.zeros(size, dtype=bool)
        valid[:n] = True

        coords = np.zeros((size, 2), dtype=np.float64)
        coords[:n] = self.coords_mm
        cluster_index = np.full(size, -1, dtype=np.int64)
        cluster_index[:n] = np.asarray(self.cluster_ids, dtype=np.int64)
        internal = np.zeros(size, dtype=np.float64)
        internal[:n] = self.internal_time_s

        matrices = {}
        for name in (
            "distance_mm",
            "time_s",
            "phi_rad",
            "delta_heading_rad",
        ):
            padded = np.zeros((size, size), dtype=np.float64)
            padded[:n, :n] = np.asarray(getattr(self, name))
            matrices[name] = padded
        feasible = np.zeros((size, size), dtype=bool)
        feasible[:n, :n] = self.transition_feasible

        candidate_ids = list(self.candidate_ids) + [""] * (size - n)
        return {
            "valid": valid,
            "cluster_index": cluster_index,
            "coords_mm": coords,
            "internal_time_s": internal,
            "transition_feasible": feasible,
            "candidate_ids": np.array(candidate_ids, dtype=object),
            "num_valid": np.array([n], dtype=np.int64),
            **matrices,
        }

    @classmethod
    def from_padded(
        cls,
        padded: Mapping[str, np.ndarray],
        *,
        depot_pose: Optional[TerminalPose] = None,
        scene_id: str = "",
        metadata: Optional[Dict[str, object]] = None,
    ) -> "DecisionProblem":
        """Reconstruct a problem from ``to_padded`` output.

        Every masked-out slot must be genuinely empty: a slot with a cluster id
        or a non-zero transition while ``valid`` is False means the mask and
        the data disagree, and guessing which one is right would silently
        change the instance.
        """

        valid = np.asarray(padded["valid"], dtype=bool)
        n = int(valid.sum())
        if n == 0:
            raise DecisionProblemError("padded problem contains no valid candidate")
        if not np.array_equal(valid, np.concatenate([np.ones(n, bool), np.zeros(len(valid) - n, bool)])):
            raise DecisionProblemError(
                "valid mask must place the real candidates first (prefix True)"
            )
        size = len(valid)
        cluster_index = np.asarray(padded["cluster_index"], dtype=np.int64)
        ids = list(np.asarray(padded["candidate_ids"], dtype=object))
        if np.any(cluster_index[n:] != -1):
            raise DecisionProblemError("padded slots carry a cluster id")
        if any(str(candidate_id) for candidate_id in ids[n:]):
            raise DecisionProblemError("padded slots carry a candidate id")
        for name in ("distance_mm", "time_s", "phi_rad", "delta_heading_rad"):
            matrix = np.asarray(padded[name], dtype=np.float64)
            if matrix.shape != (size, size):
                raise DecisionProblemError(f"{name} has shape {matrix.shape}")
            if np.any(matrix[n:, :] != 0.0) or np.any(matrix[:, n:] != 0.0):
                raise DecisionProblemError(f"{name} has non-zero padded rows/columns")
        feasible = np.asarray(padded["transition_feasible"], dtype=bool)
        if np.any(feasible[n:, :]) or np.any(feasible[:, n:]):
            raise DecisionProblemError(
                "transition_feasible marks a padded slot as reachable"
            )

        ph = np.asarray(padded["phi_rad"], dtype=np.float64)[:n, :n].copy()
        # The diagonal carries no bearing; ``to_padded`` zeroes it, so restore
        # the documented "undefined" value rather than assert "east".
        np.fill_diagonal(ph, np.nan)
        return cls.from_arrays(
            candidate_ids=[str(candidate_id) for candidate_id in ids[:n]],
            cluster_ids=[int(value) for value in cluster_index[:n]],
            coords_mm=np.asarray(padded["coords_mm"], dtype=np.float64)[:n],
            distance_mm=np.asarray(padded["distance_mm"], dtype=np.float64)[:n, :n],
            time_s=np.asarray(padded["time_s"], dtype=np.float64)[:n, :n],
            phi_rad=ph,
            delta_heading_rad=np.asarray(
                padded["delta_heading_rad"], dtype=np.float64
            )[:n, :n],
            internal_time_s=np.asarray(
                padded["internal_time_s"], dtype=np.float64
            )[:n],
            transition_feasible=np.asarray(
                padded["transition_feasible"], dtype=bool
            )[:n, :n],
            depot_pose=depot_pose,
            scene_id=scene_id,
            metadata=metadata,
        )

    # -- serialisation -----------------------------------------------------

    def to_payload(self) -> Dict[str, object]:
        """JSON-compatible payload (matrices as nested lists)."""

        return {
            "format": PAYLOAD_FORMAT,
            "scene_id": str(self.scene_id),
            "metadata": _jsonable(self.metadata),
            "candidate_ids": list(self.candidate_ids),
            "cluster_ids": [int(cluster) for cluster in self.cluster_ids],
            "coords_mm": np.asarray(self.coords_mm).tolist(),
            "distance_mm": np.asarray(self.distance_mm).tolist(),
            "time_s": np.asarray(self.time_s).tolist(),
            "phi_rad": _nan_to_none(np.asarray(self.phi_rad)).tolist(),
            "delta_heading_rad": np.asarray(self.delta_heading_rad).tolist(),
            "internal_time_s": np.asarray(self.internal_time_s).tolist(),
            "transition_feasible": np.asarray(self.transition_feasible).tolist(),
            "entry_poses": [pose.as_dict() for pose in self.entry_poses],
            "exit_poses": [pose.as_dict() for pose in self.exit_poses],
            "depot_pose": self.depot_pose.as_dict() if self.depot_pose else None,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "DecisionProblem":
        if str(payload.get("format", "")) != PAYLOAD_FORMAT:
            raise DecisionProblemError(
                f"unsupported payload format {payload.get('format')!r}; expected "
                f"{PAYLOAD_FORMAT!r}"
            )
        depot = payload.get("depot_pose")
        return cls(
            candidate_ids=tuple(str(value) for value in payload["candidate_ids"]),
            cluster_ids=tuple(int(value) for value in payload["cluster_ids"]),
            coords_mm=np.asarray(payload["coords_mm"], dtype=np.float64),
            distance_mm=np.asarray(payload["distance_mm"], dtype=np.float64),
            time_s=np.asarray(payload["time_s"], dtype=np.float64),
            phi_rad=_none_to_nan(np.asarray(payload["phi_rad"], dtype=object)),
            delta_heading_rad=np.asarray(
                payload["delta_heading_rad"], dtype=np.float64
            ),
            internal_time_s=np.asarray(payload["internal_time_s"], dtype=np.float64),
            transition_feasible=np.asarray(
                payload["transition_feasible"], dtype=bool
            ),
            entry_poses=tuple(
                _pose_from_dict(item) for item in payload.get("entry_poses") or []
            ),
            exit_poses=tuple(
                _pose_from_dict(item) for item in payload.get("exit_poses") or []
            ),
            depot_pose=_pose_from_dict(depot) if depot else None,
            scene_id=str(payload.get("scene_id", "")),
            metadata=dict(payload.get("metadata") or {}),
        )

    def save_json(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_payload(), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load_json(cls, path: Path | str) -> "DecisionProblem":
        return cls.from_payload(json.loads(Path(path).read_text(encoding="utf-8")))

    def save_npz(self, path: Path | str) -> Path:
        target = Path(path)
        if target.suffix != ".npz":
            target = target.with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_padded()
        payload["scene_id"] = np.array([str(self.scene_id)], dtype=object)
        np.savez_compressed(target, **payload)
        return target

    @classmethod
    def load_npz(cls, path: Path | str) -> "DecisionProblem":
        with np.load(Path(path), allow_pickle=True) as archive:
            payload = {key: archive[key] for key in archive.files}
        scene_id = ""
        if "scene_id" in payload:
            value = payload.pop("scene_id")
            scene_id = str(np.asarray(value).reshape(-1)[0])
        return cls.from_padded(payload, scene_id=scene_id)

    # -- evaluation --------------------------------------------------------

    def total_time_s(
        self,
        candidate_sequence: Sequence[int],
        *,
        closed: bool = False,
        model=None,
    ) -> float:
        """Total time of one candidate sequence: cleaning once, transfers once.

        This is the determinism-preserving evaluator: it is what a decoded order
        is *worth*, and the one number every arm of a comparison is scored on.
        Candidate cleaning is billed once per visited candidate; transfers are
        billed once per gap; nothing else is added. ``closed`` appends one
        return leg only when explicitly requested.
        """

        sequence = [int(index) for index in candidate_sequence]
        if not sequence:
            return 0.0
        if len(set(sequence)) != len(sequence):
            raise DecisionProblemError("a candidate sequence must not repeat a node")
        total = float(np.sum(self.internal_time_s[sequence]))
        total += sum(
            float(self.time_s[sequence[position], sequence[position + 1]])
            for position in range(len(sequence) - 1)
        )
        if closed:
            if self.depot_pose is None or model is None:
                raise DecisionProblemError(
                    "a closed path needs a depot pose and the execution model to "
                    "price the return leg"
                )
            from .ordering_input import transfer_time

            total += transfer_time(
                self.exit_poses[sequence[-1]], self.depot_pose, model
            )[0]
        return float(total)

    def sequence_is_valid(self, candidate_sequence: Sequence[int]) -> Tuple[bool, str]:
        """Whether a sequence visits exactly one candidate of every cluster."""

        sequence = [int(index) for index in candidate_sequence]
        if len(sequence) != self.num_clusters:
            return False, (
                f"sequence has {len(sequence)} visits for {self.num_clusters} clusters"
            )
        if len(set(sequence)) != len(sequence):
            return False, "sequence repeats a candidate"
        clusters = [self.cluster_of(index) for index in sequence]
        if sorted(clusters) != list(range(self.num_clusters)):
            return False, f"sequence clusters are {sorted(clusters)}, not one each"
        for position in range(len(sequence) - 1):
            if not bool(self.transition_feasible[sequence[position], sequence[position + 1]]):
                return False, (
                    f"transition {sequence[position]}->{sequence[position + 1]} is "
                    "infeasible"
                )
        return True, ""


# ---------------------------------------------------------------------------
# Building a problem from a plan's routes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateNode:
    """One pool member as a visitable node.

    ``entry_pose`` / ``exit_pose`` are read from the candidate's own traversal
    polylines -- the same geometry the candidate row was measured on -- so a
    candidate's terminals are properties of *that* candidate, not of the target
    as a whole. Two candidates of one target can therefore have different entry
    and exit poses, which is exactly the information the two-stage arbitration
    could not express.
    """

    candidate_id: str
    cluster_id: int
    region_index: int
    pool_index: int
    candidate_type: str
    entry_pose: TerminalPose
    exit_pose: TerminalPose
    sweep_length_px: float
    transfer_length_px: float
    turn_count: int
    contact_switch_count: int
    coverage_pixels: int
    length_px: float
    feasible: bool
    pose_source: str


def candidate_nodes(
    route: Dict[str, object],
    *,
    cluster_id: int,
    feasible_pool_indices: Optional[Iterable[int]] = None,
) -> List[CandidateNode]:
    """Every pool member of one target as a candidate node.

    Geometry comes from ``trajectory_candidate_objects`` when present (full
    traversal polylines), falling back to the exported route geometry when the
    object list is absent -- which is the case for the declared-carrier
    fallback, a single candidate by definition.

    ``feasible_pool_indices`` restricts feasibility (the coverage gate). When
    the pool has exactly one member and no gate result is supplied, that member
    is the only option and is feasible by construction.
    """

    region_index = int(route.get("region_index", -1))
    rows = list(route.get("trajectory_candidates", []) or [])
    objects = list(route.get("trajectory_candidate_objects", []) or [])
    allowed = (
        None
        if feasible_pool_indices is None
        else {int(index) for index in feasible_pool_indices}
    )

    nodes: List[CandidateNode] = []
    if rows and objects:
        for pool_index, row in enumerate(rows):
            obj = objects[pool_index] if pool_index < len(objects) else None
            entry, exit_pose, source = _candidate_terminals(obj, route)
            nodes.append(
                CandidateNode(
                    candidate_id=f"r{region_index}:c{pool_index}",
                    cluster_id=int(cluster_id),
                    region_index=region_index,
                    pool_index=int(pool_index),
                    candidate_type=str(row.get("candidate_type", "")),
                    entry_pose=entry,
                    exit_pose=exit_pose,
                    sweep_length_px=float(row.get("sweep_length", 0.0) or 0.0),
                    transfer_length_px=float(row.get("transfer_length", 0.0) or 0.0),
                    turn_count=int(row.get("turn_count", 0) or 0),
                    contact_switch_count=int(
                        row.get("contact_switch_count", 0) or 0
                    ),
                    coverage_pixels=int(row.get("coverage_pixels", 0) or 0),
                    length_px=float(row.get("length", 0.0) or 0.0),
                    feasible=(allowed is None) or (pool_index in allowed),
                    pose_source=source,
                )
            )
        return nodes

    # No pool: the representation layer's declared carrier is the single
    # candidate. It is not a decision between options, but it is still a visit
    # that must appear in the tour exactly once.
    polylines, source = _route_polylines_for_terms(route)
    if not polylines:
        return []
    entry = TerminalPose(
        x_px=float(polylines[0][0][0]),
        y_px=float(polylines[0][0][1]),
        heading_rad=polyline_heading(polylines[0], from_start=True),
    )
    exit_pose = TerminalPose(
        x_px=float(polylines[-1][-1][0]),
        y_px=float(polylines[-1][-1][1]),
        heading_rad=polyline_heading(polylines[-1], from_start=False),
    )
    breakdown = route.get("path_motion_breakdown") or {}
    nodes.append(
        CandidateNode(
            candidate_id=f"r{region_index}:c0",
            cluster_id=int(cluster_id),
            region_index=region_index,
            pool_index=0,
            candidate_type=str(route.get("trajectory_primitive_type", "branch_sweep")),
            entry_pose=entry,
            exit_pose=exit_pose,
            sweep_length_px=float(breakdown.get("sweep_length_px", 0.0) or 0.0),
            transfer_length_px=float(breakdown.get("transfer_length_px", 0.0) or 0.0),
            turn_count=int(breakdown.get("turn_count", 0) or 0),
            contact_switch_count=int(breakdown.get("contact_switch_count", 0) or 0),
            coverage_pixels=int(route.get("route_covered_target_area_pixels", 0) or 0),
            length_px=float(route.get("route_execution_length_px", 0.0) or 0.0),
            feasible=True,
            pose_source=source,
        )
    )
    return nodes


def _candidate_terminals(obj, route: Dict[str, object]):
    """Entry/exit poses of one candidate object's own traversal."""

    polylines = []
    if obj is not None:
        for polyline in getattr(obj, "path_polylines", None) or []:
            points = [
                [float(point[0]), float(point[1])] for point in (polyline or [])
            ]
            if points:
                polylines.append(points)
        if not polylines:
            for segment in getattr(obj, "segments", None) or []:
                points = [
                    [float(point[0]), float(point[1])]
                    for point in (segment.get("action_points_xy") or [])
                ]
                if points:
                    polylines.append(points)
        if not polylines:
            anchors = [
                [float(point[0]), float(point[1])]
                for point in (getattr(obj, "anchor_points", None) or [])
            ]
            if anchors:
                polylines.append(anchors)
    if not polylines:
        # Defensive only: an object without geometry falls back to the exported
        # route, and the source string makes that visible in the audit.
        route_polylines, source = _route_polylines_for_terms(route)
        if not route_polylines:
            pose = TerminalPose(x_px=0.0, y_px=0.0, heading_rad=None)
            return pose, pose, "missing_geometry"
        return (
            TerminalPose(
                x_px=float(route_polylines[0][0][0]),
                y_px=float(route_polylines[0][0][1]),
                heading_rad=polyline_heading(route_polylines[0], from_start=True),
            ),
            TerminalPose(
                x_px=float(route_polylines[-1][-1][0]),
                y_px=float(route_polylines[-1][-1][1]),
                heading_rad=polyline_heading(route_polylines[-1], from_start=False),
            ),
            "route_fallback",
        )
    return (
        TerminalPose(
            x_px=float(polylines[0][0][0]),
            y_px=float(polylines[0][0][1]),
            heading_rad=polyline_heading(polylines[0], from_start=True),
        ),
        TerminalPose(
            x_px=float(polylines[-1][-1][0]),
            y_px=float(polylines[-1][-1][1]),
            heading_rad=polyline_heading(polylines[-1], from_start=False),
        ),
        "candidate_traversal",
    )


def _route_polylines_for_terms(route: Dict[str, object]):
    for key in ("planned_sweep_segments", "segments"):
        raw = route.get(key) or []
        polylines = []
        for item in raw:
            points = item.get("action_points_xy") if isinstance(item, dict) else item
            if points:
                polylines.append(
                    [[float(point[0]), float(point[1])] for point in points]
                )
        if polylines:
            return polylines, key
    points = route.get("points") or []
    if points:
        return [[[float(point[0]), float(point[1])] for point in points]], "points"
    return [], "none"


def build_decision_problem(
    routes: Sequence[Dict[str, object]],
    model,
    *,
    gate_by_region: Optional[Mapping[int, Sequence[int]]] = None,
    depot_pose: Optional[TerminalPose] = None,
    scene_id: str = "",
    turn_threshold_deg: Optional[float] = None,
) -> DecisionProblem:
    """Build the candidate-level GTSP instance from a plan's routes.

    ``gate_by_region`` maps ``region_index`` to the pool indices that pass the
    coverage gate; omitting it treats every pool member as feasible (used by
    tests and by arms with a single candidate). ``model`` is the frozen
    execution cost model -- the only object that turns geometry into time, so
    the problem cannot price a transfer with a second set of constants.

    A cluster whose every candidate is infeasible is *not* repaired here: this
    function raises, because dropping the target would silently plan a basin
    without one of its stains, and adding a candidate the gate rejected would
    silently overrule the decision rules.
    """

    nodes: List[CandidateNode] = []
    for cluster_id, route in enumerate(routes):
        region = int(route.get("region_index", -1))
        feasible = None if gate_by_region is None else gate_by_region.get(region)
        members = candidate_nodes(
            route, cluster_id=cluster_id, feasible_pool_indices=feasible
        )
        feasible_members = [node for node in members if node.feasible]
        if not feasible_members:
            raise DecisionProblemError(
                f"cluster {cluster_id} (region {region}) has no feasible candidate; "
                f"pool size {len(members)}. The decision problem cannot represent a "
                "visit with no legal option."
            )
        nodes.extend(feasible_members)

    if not nodes:
        raise DecisionProblemError("no candidate survives the coverage gate")

    # Contiguous cluster ids, in route order.
    cluster_ids = sorted({node.cluster_id for node in nodes})
    remap = {cluster: index for index, cluster in enumerate(cluster_ids)}
    nodes = [
        CandidateNode(
            candidate_id=node.candidate_id,
            cluster_id=remap[node.cluster_id],
            region_index=node.region_index,
            pool_index=node.pool_index,
            candidate_type=node.candidate_type,
            entry_pose=node.entry_pose,
            exit_pose=node.exit_pose,
            sweep_length_px=node.sweep_length_px,
            transfer_length_px=node.transfer_length_px,
            turn_count=node.turn_count,
            contact_switch_count=node.contact_switch_count,
            coverage_pixels=node.coverage_pixels,
            length_px=node.length_px,
            feasible=node.feasible,
            pose_source=node.pose_source,
        )
        for node in nodes
    ]

    entries = [node.entry_pose for node in nodes]
    exits = [node.exit_pose for node in nodes]
    internal = np.array(
        [
            model.time_s(
                sweep_length_px=node.sweep_length_px,
                transfer_length_px=node.transfer_length_px,
                turn_count=node.turn_count,
                contact_switch_count=node.contact_switch_count,
            )
            for node in nodes
        ],
        dtype=np.float64,
    )
    kwargs = (
        {}
        if turn_threshold_deg is None
        else {"turn_threshold_deg": float(turn_threshold_deg)}
    )
    return DecisionProblem.from_terminals(
        candidate_ids=[node.candidate_id for node in nodes],
        cluster_ids=[node.cluster_id for node in nodes],
        entry_poses=entries,
        exit_poses=exits,
        internal_time_s=internal,
        model=model,
        depot_pose=depot_pose,
        scene_id=scene_id,
        metadata={
            "candidate_count": len(nodes),
            "cluster_count": len(cluster_ids),
            "regions": [int(node.region_index) for node in _first_per_cluster(nodes)],
        },
        **kwargs,
    )


def _first_per_cluster(nodes: Sequence[CandidateNode]) -> List[CandidateNode]:
    seen: Dict[int, CandidateNode] = {}
    for node in nodes:
        seen.setdefault(int(node.cluster_id), node)
    return [seen[cluster] for cluster in sorted(seen)]


# ---------------------------------------------------------------------------
# Small conversion helpers
# ---------------------------------------------------------------------------


def _shaped(value, shape: Tuple[int, ...], name: str) -> np.ndarray:
    """``value`` as a float array of exactly ``shape``, or an error.

    ``np.reshape`` would happily reinterpret a flattened wrong-length array as
    the right shape; a decision problem whose matrices were silently
    reinterpreted is worse than a failure to build one.
    """

    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        raise DecisionProblemError(
            f"{name} has shape {array.shape}, expected {shape}"
        )
    return array


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _nan_to_none(array: np.ndarray) -> np.ndarray:
    output = np.asarray(array, dtype=object).copy()
    output[np.isnan(np.asarray(array, dtype=np.float64))] = None
    return output


def _none_to_nan(array: np.ndarray) -> np.ndarray:
    output = np.full(array.shape, np.nan, dtype=np.float64)
    for index in np.ndindex(array.shape):
        value = array[index]
        if value is not None:
            output[index] = float(value)
    return output


def _pose_from_dict(payload: Mapping[str, object]) -> TerminalPose:
    heading = payload.get("heading_rad")
    return TerminalPose(
        x_px=float(payload["x_px"]),
        y_px=float(payload["y_px"]),
        heading_rad=None if heading is None else float(heading),
    )
