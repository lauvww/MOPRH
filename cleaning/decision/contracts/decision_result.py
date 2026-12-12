from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class DecisionResult:
    """What the decision model chose: plans, variants and one open route.

    ``selected_plan_ids`` is the plan choice, ``selected_unit_ids`` the full
    unit set implied by it, ``selected_variant_ids`` the direction choice per
    executed unit. The three are kept separate so a validator can check each
    constraint level independently instead of trusting one flattening.
    """

    task_id: str
    selected_plan_ids: List[str]
    selected_unit_ids: List[str]
    selected_variant_ids: Dict[str, str]
    execution_order: List[str]
    coverage_status: Dict[str, dict] = field(default_factory=dict)
    cost_breakdown: Dict[str, float] = field(default_factory=dict)
    legal: Optional[bool] = None
    failure_reasons: List[str] = field(default_factory=list)
    model_id: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.selected_plan_ids = [str(plan_id) for plan_id in self.selected_plan_ids]
        if len(self.selected_plan_ids) != len(set(self.selected_plan_ids)):
            raise ValueError("selected_plan_ids must be unique")
        if len(self.selected_unit_ids) != len(set(self.selected_unit_ids)):
            raise ValueError("selected_unit_ids must be unique")
        if len(self.execution_order) != len(set(self.execution_order)):
            raise ValueError("execution_order must not repeat a unit")
