# AGENTS.md — PRISM 双论文代码架构

本规则覆盖 `/070054/PRISM` 全仓。当前主架构由双论文边界定义，代码只有一套主流程。

## 主流程与论文边界

```text
最终二值 mask + 工具标定
  → cleaning.representation + cleaning.primitives
  → CandidateTaskSet（targets → MotionPlan → MotionUnit）
  → cleaning.decision
  → DecisionResult
  → cleaning.trajectory 整盆路线
```

- **论文一：视觉引导的清洁任务表示与候选清洁原语构建。** 输出目标、完整覆盖方案 MotionPlan、MotionUnit 几何、拓扑描述、覆盖几何与可行性；禁止输出成本、评分、选择、顺序或最终路线。
- **论文二：基于单一决策模型的多区域清洁任务联合规划。** 消费 CandidateTaskSet，联合表达 plan 互斥、单元必执行、方向变体唯一、覆盖约束、内部成本、有向转移成本与可选初始位姿，输出 DecisionResult。
- CandidateTaskSet 是两篇论文唯一数据接口。决策只读候选几何，不能反向依赖表示层。

## 模块职责

| 路径 | 唯一职责 |
|---|---|
| `cleaning/contracts/` | Pose、geometry、MotionUnit、**MotionPlan**、CandidateTaskSet、GeometryValidity、enums |
| `cleaning/representation/` | 最终 mask、区域、拓扑与几何描述；`pipeline.build_candidate_task_set` 是入口 |
| `cleaning/primitives/` | 把冻结内核的每个 candidate 拆成 MotionPlan + 逐条扫掠带的 MotionUnit、方向变体、几何可行性 |
| `cleaning/interfaces/` | CandidateTaskSet JSON 元数据 + NPZ 几何序列化 |
| `cleaning/decision/contracts/` | DecisionProblem（含 PlanGroup）/ DecisionResult |
| `cleaning/decision/problem_builder.py` | CandidateTaskSet → DecisionProblem，纯数据映射，不复制几何 |
| `cleaning/decision/candidate_evaluator.py` | 只读候选声明（descriptors / coverage），不重新栅格化 |
| `cleaning/decision/coverage_constraints.py` | 覆盖约束的构建与判定（按 origin 对齐） |
| `cleaning/decision/transition_model.py` | 真实 entry/exit 的有向转移与初始位姿代价 |
| `cleaning/decision/constraint_manager.py` | 五类判定的唯一实现：必执行、替代互斥、变体唯一、路线完整性、覆盖；`PlanCatalog`/`PlanStructure`/`JointState`/`allowed_mask` 供解码器、搜索与 validator 共用 |
| `cleaning/decision/motion_constraints.py` | `constraint_manager` 的稳定导出路径（不再有自己的第二份判定） |
| `cleaning/decision/cost_model.py` | 全流程唯一执行成本实现 |
| `cleaning/decision/joint_solver.py` | 同一套 `allowed_mask` 上的成本感知 beam 搜索（`JointSearchSettings`、`NoFeasibleDecisionError`、`solve_joint`） |
| `cleaning/decision/route_refinement.py` | 只改已选集合的顺序：插入邻域 + 连续性/可行性检查 + 同一 `action_cost`；不重选 |
| `cleaning/decision/validator.py` / `evaluator.py` | 纯判官汇总结论 / 独立成本复算 |
| `cleaning/decision/model_interface.py` | 唯一模型调用点 `DecisionModel.solve` |
| `cleaning/decision/models/rrnco/` | 真实联合决策模型：`weights` 受限反序列化 → `loader` 严格键对齐 → `encoder`/`decoder`（冻结权重）+ `adapter`（新参数）→ `network` 自回归解码 → `model` 输出 DecisionResult |
| `cleaning/decision/training/` | 无专家标签的 adapter 策略改进：`dataset`（只读 `data/task_sets` 缓存 + MANIFEST 校验）、`group_split`（按 scene group 70/15/15，禁止同一组跨 split）、`rollout_sampler`（一份编码采 K 个合法解）、`reward`（`J_ref=JointCostBaseline`，相对奖励 + 组内标准化优势，零方差组跳过）、`policy_gradient`（只优化 `adapter.*`，冻结守卫）、`trainer`（epoch 循环、早停、指标落盘）、`validation`（greedy 解码 + 10 项指标）、`checkpoint`（只存 adapter）、`metrics`（CSV/JSON）。入口 `main.py train` |
| `cleaning/decision/baselines/declared_geometry.py` | 结构对照：覆盖硬闸 → 声明顺序第一个；`is_formal_decision_model=False` |
| `cleaning/decision/baselines/joint_cost.py` | 成本对照：与神经模型同一搜索、无神经提议 |
| `cleaning/trajectory/` | 按决策结果只读组装/导出；不重新选择 |
| `configs/` | 唯一配置来源；`base.yaml` 内联全部工具/数据标定，其它 yaml 只 `extends: base.yaml` |
| `utils/` | 冻结几何内核（被 `cleaning` 引用）；不改几何语义 |
| `data/` `results/` `logs/` `checkpoints/` | 历史数据与权重，不是代码 |
| `tests/` | 窄集单元与接口测试 |
| `scripts/` | 数据准备与报告（不属于主流程）：`build_training_task_sets`（mask → `data/task_sets/`）、`compact_training_corpus`（掩码紧裁剪 + 等价性证明）、`refresh_corpus_manifest` / `finalize_problem_cache`（清单哈希）、`build_problem_cache`（DecisionProblem 落盘）、`precompute_reference_costs`（`J_ref` 预算）、`evaluate_training_run`（三臂评价）、`training_report`（报告聚合） |

## MotionPlan 的三层约束

必执行、互斥、变体是三个独立层级，不得压平：

1. **plan 内全部必执行**：一个 plan 就是一套完整覆盖组织方案，`motion_units` 全部 `execution_role=required`；选中 plan 即执行其所有单元。
2. **plan 间互斥**：同一 `alternative_group_id` 的 plan 恰好选 1 个（`PlanGroup.select_count=1`）。单一 plan 的目标直接是 `required`，不构造只有一项的组。
3. **同一几何槽方向变体唯一**：同一 `(plan_id, geometry_unit_id)` 的 forward/reverse 变体恰选 1 个；变体共享 `geometry_unit_id`，覆盖几何与正向逐像素相同。

`validate_decision` 必须逐条报明确失败原因，不静默回退。

## 冻结参数与实现边界

- 30 mm 工具、0.2 mm/px、有效覆盖直径 150 px；最小可执行面积 8 mm² 对应 200 px。
- 候选采样与相邻目标聚类间距 120 px；轨迹段合并距离为 2 个工具半径，即 150 px。两个参数语义不同，不得混用。
- 三族候选几何不得改义。`utils/workspace.py` 是足迹/覆盖几何单一实现；`utils/planner.py` 只保留 `candidate_pools_for_mask` 及其依赖。
- 任何几何改动必须用 12 张 `golden_00c1387` 逐字段验证，不得重生成 fixture。黄金测试锚定**候选几何**（候选行、目标面积、bbox），不再锚定已删除的旧导出结构。
- 禁止 import Ground_SAM、RRNCO、rl4co、tensordict 或训练源码。RRNCO 的网络在 `cleaning/decision/models/rrnco/` 内用 `torch.nn` 原语独立复现，只读 `checkpoints/` 张量。
- **训练只允许更新 `adapter.*`**（22,530 个参数）。预训练 encoder/decoder（3,379,495）冻结，每 epoch 校验 `max|Δ|` 严格为 0 且梯度恒 0；非 0 直接抛错终止。只落 adapter checkpoint（`last_adapter.ckpt` / `best_adapter.ckpt`），不写、不覆盖、不重生成 `checkpoints/ATSP/epoch_199.ckpt`（sha256 必须为 `0775f27a…1cd3`）。奖励参考是同一 problem 上的 `JointCostBaseline`，不做模仿学习。
- 神经模型缺失/校验失败时必须显式报错，不得静默退回 `DeclaredGeometryBaseline`。
- 禁止 `PRISM.` 前缀导入。仓库根是 PEP 420 命名空间包（无 `__init__.py`）：外部仍可 `import PRISM.utils`，但 `import PRISM.cleaning` 会被 `cleaning/__init__.py` 的守卫拒绝。

## 环境、安全、入口

- 一律用仓内 `./.conda/bin/python`。
- 规划输入仅最终二值 mask + 工具标定；不做检测分割、draft/allowed_region 相交、机器人坐标映射或仿真。
- 不覆盖/删除 `results/`、CSV、mask 数据、checkpoint 与 fixture。不运行 200 图或六图批量实验。训练只按 `configs/training.yaml` 跑 adapter 训练，并且只写 `results/rrnco_training/` 下的产物（`data/task_sets/` 缓存已在 `.gitignore`）。
- 主入口 `main.py`：
  ```bash
  ./.conda/bin/python main.py represent --input mask.png --output task_set.json
  ./.conda/bin/python main.py plan --input task_set.json --output route.json
  ```
  `represent` 不调用决策模型；`plan` 不重新生成表示与运动单元；NPZ 自动派生为同 stem 的 `.npz`。
  `plan` 的默认模型是 `rrnco`（`cleaning/decision/models/rrnco/`），需要 `checkpoints/ATSP/epoch_199.ckpt`；缺权重或缺 torch 会显式报错，不会静默退回基线。`--model declared_geometry` / `--model joint_cost` 是两个对照臂。
  训练出的 adapter 通过 `plan --adapter <ckpt>` 挂到同一冻结网络上；base sha256 不符直接报错。adapter 只对 `--model rrnco` 有效。
  ```bash
  ./.conda/bin/python main.py train --config configs/training.yaml
  ./.conda/bin/python main.py plan --input task_set.json --output route.json \
    --adapter results/rrnco_training/best_adapter.ckpt
  ```

## 必要验证

```bash
./.conda/bin/python -m pytest -q tests
```

只跑新接口与冻结几何测试，不跑批量数据集实验。测试输出是证据数值，不是业务 go/no-go 判决。
