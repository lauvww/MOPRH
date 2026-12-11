"""Cluster-constrained decoding of the learned ordering policy (GTSP decoding).

The trained policy emits a sequence of nodes. On a candidate-level decision
problem the constraint is not "visit every node once" -- it is "visit exactly
one candidate of every cluster once". That is a generalized TSP, and the
masking rule is what turns the plain decoder into a GTSP decoder:

* choosing a candidate masks the *whole* cluster it belongs to, so a second
  candidate of the same target can never be appended;
* a candidate whose entry cannot be reached from the current exit
  (``transition_feasible`` false) is masked too, so an unusable move is never
  proposed;
* the episode ends when every cluster has been served; nothing is appended
  afterwards, no return leg is invented (the path is open, as the cost model
  defines it).

The encoder and the pointer are the trained ones, unchanged. Nothing here adds
a parameter, so nothing here needs training -- and nothing here may claim to
have been trained. What the decoder does with the trained weights is
constraint handling; what it does *not* do is learn.

Two failure modes are refused rather than papered over:

* a cluster with no valid candidate -> ``InfeasibleInstanceError``. Falling
  back to the unconstrained tour would emit an order that visits a target twice
  or not at all while looking successful;
* a step where every remaining candidate is masked -> ``InfeasibleInstanceError``
  with the set of clusters still unserved, because that is a genuine instance
  infeasibility (or a mask bug) and a partial order would be a lie.

Because the arguments of the pointer are masked with ``-inf`` and the choice is
``argmax``, decoding is deterministic: identical inputs give identical tours,
which is what makes a cost comparison reproducible.
"""

from __future__ import annotations

import numpy as np
import torch

from .decision_problem import DecisionProblem, DecisionProblemError
from .ordering_policy import OrderingPolicy


class InfeasibleInstanceError(DecisionProblemError):
    """No legal cluster-constrained tour exists for this instance."""


def decode_gtsp(
    problem: DecisionProblem,
    policy: OrderingPolicy,
    *,
    seed: int = 0,
    start: int = 0,
) -> List[int]:
    """Decode a cluster-constrained tour over ``problem``.

    ``start`` must be a real candidate index and is emitted first; the decoder
    then appends one candidate per cluster until all clusters are served.
    Returns the candidate indices in visit order, so
    ``problem.total_time_s(sequence)`` scores exactly what was decoded.

    Coordinates come from the problem's own ``coords_mm``: the same array the
    matrices were built from, so the encoder's spatial feature and the
    transition costs cannot disagree about where the nodes are.
    """

    candidates = problem.num_candidates
    clusters = problem.num_clusters
    if candidates == 0:
        raise InfeasibleInstanceError("the decision problem has no candidates")
    if not 0 <= int(start) < candidates:
        raise InfeasibleInstanceError(
            f"start {start} is outside the {candidates} candidates"
        )
    if problem.empty_clusters():
        raise InfeasibleInstanceError(
            f"clusters {problem.empty_clusters()} have no candidate; a tour "
            "cannot serve them"
        )

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    encoded = policy.encode(problem.time_s, problem.coords_mm, generator=generator)

    members = problem.cluster_member_mask()  # (clusters, candidates)
    cluster_of = np.asarray(problem.cluster_ids, dtype=np.int64)

    served = np.zeros(clusters, dtype=bool)
    available = np.ones(candidates, dtype=bool)
    reachable = np.asarray(problem.transition_feasible, dtype=bool)

    first = int(start)
    served[cluster_of[first]] = True
    available[members[cluster_of[first]]] = False
    sequence = [first]
    current = first

    while not bool(served.all()):
        step = len(sequence) - 1
        mask = available & reachable[current]
        if not bool(mask.any()):
            remaining = sorted(
                int(cluster) for cluster in np.nonzero(~served)[0].tolist()
            )
            raise InfeasibleInstanceError(
                "no candidate is both unvisited and reachable from candidate "
                f"{current} (cluster {int(cluster_of[current])}); unserved "
                f"clusters: {remaining}. Either the instance is infeasible or a "
                "transition was masked incorrectly -- decoding refuses to emit a "
                "partial order."
            )
        mask_tensor = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
        logits = policy.step_logits(
            encoded,
            mask_tensor,
            first=first,
            current=current,
            step=step,
        )
        chosen = int(torch.argmax(logits, dim=-1).item())
        if not bool(mask[chosen]):
            # argmax over a -inf row cannot pick a masked node; if it somehow
            # does, the masking contract was violated and emitting the node
            # would produce a tour that visits a served cluster twice.
            raise InfeasibleInstanceError(
                f"decoder selected candidate {chosen}, which the constraint mask "
                "marked unavailable"
            )
        cluster = int(cluster_of[chosen])
        served[cluster] = True
        available[members[cluster]] = False
        sequence.append(chosen)
        current = chosen
    return sequence


def build_target_level_problem(
    decisions: Sequence[object],
    decision,
    settings,
) -> DecisionProblem:
    """The target-level instance: one candidate per target, the arbiter's choice.

    Two uses:

    * sequencing an already-arbitrated plan (``order_targets_with_gtsp``);
    * a *shared yardstick* for comparing ordering arms, because a target-level
      arm and a candidate-level arm can only be compared on the same node set.

    The chosen candidate of each target is a given here; this builder never
    re-decides it.
    """

    from .plan import _decision_model, decision_transition_matrices, internal_time

    model = _decision_model(decision, settings)
    matrices = decision_transition_matrices(decisions, decision, settings)
    internal = np.array(
        [internal_time(item, model) for item in decisions], dtype=np.float64
    )
    return DecisionProblem.from_terminals(
        candidate_ids=[f"r{item.region_index}:c{item.chosen}" for item in decisions],
        cluster_ids=list(range(len(decisions))),
        entry_poses=matrices.entry_poses,
        exit_poses=matrices.exit_poses,
        internal_time_s=internal,
        model=model,
        metadata={
            "mode": "one_candidate_per_cluster",
            "mm_per_px": float(model.mm_per_px),
        },
    )


def order_targets_with_gtsp(
    decisions,
    decision,
    *,
    checkpoint_path,
    settings,
    seed: int = 0,
) -> list:
    """Sequence already-arbitrated targets with cluster-constrained decoding.

    Each target becomes a one-candidate cluster: the arbiter has already chosen
    its pool member, so the remaining freedom is the order. Going through the
    same decoder keeps the cluster contract identical to the candidate-level
    case, so the two differ only in how many candidates each cluster offers.

    Returns ``TargetDecision`` objects in visit order. The chosen candidate of
    each target is a *given*, not something this function re-decides.
    """

    if not decisions:
        return []
    problem = build_target_level_problem(decisions, decision, settings)
    policy = OrderingPolicy.from_checkpoint(checkpoint_path)
    sequence = decode_gtsp(problem, policy, seed=seed)
    return [decisions[index] for index in sequence]


def decode_problem_file(
    problem_path,
    checkpoint_path,
    *,
    seed: int = 0,
) -> List[int]:
    """Convenience wrapper: load a serialised problem, decode it, return the order."""

    problem = DecisionProblem.load_npz(problem_path)
    policy = OrderingPolicy.from_checkpoint(checkpoint_path)
    return decode_gtsp(problem, policy, seed=seed)
