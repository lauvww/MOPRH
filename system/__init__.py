"""PRISM execution system layer (plan sections 2.1-2.3).

This package sits ABOVE ``PRISM.utils``: it consumes the planner's route
dicts and the frozen execution cost model, and provides the machinery the
research plan adds on top of planning -- the unified action representation
and its expander, the independent evaluator, external baseline adapters,
and (later) the execution state ledger and feedback controller.

Hard boundaries, mirroring the planning package's contract:

* this layer only ever imports ``PRISM.utils``; the reverse never happens;
* it contains no copy of planning logic -- candidate generation, costing
  and selection stay in ``PRISM.utils``;
* the frozen execution cost model is read from the same resolved settings
  the planner used, never re-declared here.
"""
