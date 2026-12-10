"""PRISM decision layer.

This package sits ABOVE ``PRISM.utils``. The representation layer answers "which
executable motions exist for this target"; this layer answers "which one to
run, in what order, and did it work".

It owns:

* the unified execution cost model (``cost``) -- the single source of the
  controller constants;
* candidate arbitration (``selection``, ``joint``) with the coverage hard gate;
* whole-basin planning: arbitration, sequencing, cross-target absorption
  (``plan``);
* decision-preference configuration (``decision_settings``), kept separate from
  the representation parameters;
* the learned ordering policy consumed as *weights only*
  (``policy_weights``, ``ordering_policy``);
* the unified action representation and expander (``actions``, ``expand``), the
  independent evaluator (``evaluate``), the 2D decontamination model and
  closed-loop feedback (``decon``, ``ledger``, ``feedback``, ``loop_corpus``),
  and external baseline adapters (``baselines``).

Hard boundaries:

* this layer imports ``PRISM.utils``; the reverse never happens;
* it never duplicates representation geometry: candidate footprints, tool
  coverage and polylines come from ``PRISM.utils.workspace``;
* it never imports the retired training project that produced the ordering
  weights -- the checkpoint is read as data.
"""
