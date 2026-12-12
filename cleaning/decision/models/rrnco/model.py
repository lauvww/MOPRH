"""RRNCO decision model: the contract, without a faked network.

This class exists so the pipeline has one named place where a learned joint
planner plugs in. It intentionally contains no encoder, no decoder and no
weights loading: writing those now would mean shipping an untrained network
behind a real model id, which is worse than an honest gap.

Next stage's required contract (not yet implemented):

* ``encoder(problem) -> embeddings`` must consume a ``DecisionProblem``
  directly (plan groups, per-slot variants, directed transition matrix,
  initial pose) and must not re-derive geometry from masks;
* ``decoder(embeddings, problem) -> selection`` must emit a plan id per group,
  then one variant per geometry slot of each chosen plan, i.e. exactly the
  structure ``validate_decision`` checks;
* ``solve()`` must return a ``DecisionResult`` whose ``execution_order`` is a
  valid open path under ``transition_feasible``;
* training and weights stay outside this repository; only the verified
  checkpoint in ``checkpoints/ATSP/epoch_199.ckpt`` may be read, through
  ``checkpoint_loader.load_checkpoint_metadata``.
"""

from __future__ import annotations

from ...contracts.decision_result import DecisionResult
from ...model_interface import DecisionModel


class RrncoDecisionModel(DecisionModel):
    model_id = "rrnco/not-implemented"

    def __init__(self, *, checkpoint_root=None) -> None:
        self._checkpoint_root = checkpoint_root

    def solve(self, problem) -> DecisionResult:
        raise NotImplementedError(
            "RrncoDecisionModel.solve is not implemented in this stage. The joint "
            "plan-selection + variant-selection + open-route decoder is the next "
            "stage's work; see the class docstring for the required contract and "
            "checkpoint_loader for the verified weights."
        )
