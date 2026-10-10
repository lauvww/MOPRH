"""External baseline adapters (research plan section 4.2).

Baselines that cannot be expressed as a settings override of the PRISM
planner live here as external adapters. Each adapter consumes the same input
the planner would see, emits routes in exactly the planner's route-dict
shape, and is scored by the shared system-layer evaluator, so an external
method is compared like with like under one action representation and one
cost model.

Adapters never import anything but ``PRISM.utils`` (the layer boundary runs
one way only) and never copy planning logic: candidate generation, costing
and selection stay in the planning package. The only shared code is the
motion-breakdown vocabulary, which exists precisely so that every trajectory
-- planned or external -- is priced by the same four components.
"""
