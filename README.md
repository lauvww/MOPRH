# MORPH

**MORPH — Multi-region Optimization and Robotic Path-planning for Hygiene**
面向清洁任务的多区域运动组织与路径联合规划算法

项目定位：机器人自主清洁任务表示与运动联合决策算法。

MORPH 的当前代码主线对应两篇论文，并通过一个数据合同连接：

1. **任务表示与候选原语构建**：最终二值 mask + 工具标定 → 清洁目标、完整覆盖方案 `MotionPlan`、逐条扫掠带 `MotionUnit`、几何描述、覆盖几何与可行性。
2. **多区域联合规划**：CandidateTaskSet（含 `planning_domain`）→ DecisionProblem → 单一 RRNCO 联合策略 → DecisionResult → 整盆路线。

第一篇不做成本、评分、选择或顺序；第二篇由同一个策略联合决定运动组织、原语、离散几何参数、方向与执行顺序，几何经确定性几何服务即时实例化；trajectory 只按决策结果组装最终几何与顺序。

## 当前入口

仓库主入口是 `main.py`，有三个子命令：

```bash
# 最终 mask → CandidateTaskSet.json + CandidateTaskSet.npz（同 stem 自动派生）
./.conda/bin/python main.py represent --input data/mask_64B/val/001-20260526.png \
  --output /tmp/morph-task/scene-001.json

# CandidateTaskSet → 单一 RRNCO 联合策略（组织/原语/几何/方向/顺序）→ 统一路线数据
./.conda/bin/python main.py plan --input /tmp/morph-task/scene-001.json \
  --output /tmp/morph-task/scene-001-route.json

# 挂上训练好的 adapter（只加载 morph/joint-motion-policy/1 新格式；base sha256 不符直接报错）
./.conda/bin/python main.py plan --input scene-001.json --output route.json \
  --adapter results/morph_joint_motion/best_adapter.ckpt

# 训练 adapter（冻结 encoder/decoder，只落 adapter checkpoint）
./.conda/bin/python main.py train --config configs/training.yaml
./.conda/bin/python main.py train --config configs/training.yaml --smoke
./.conda/bin/python main.py train --config configs/training.yaml --resume results/morph_joint_motion/last_adapter.ckpt

# 可选初始位姿（开放路径起点）
./.conda/bin/python main.py plan --input scene-001.json --output route.json \
  --initial-pose 0 0 0
```

固定几何对照臂不再是 `main.py plan` 的模型：旧 beam 搜索由独立脚本
`scripts/evaluate_fixed_geometry_baseline.py` 读取 `configs/baseline_fixed_geometry.yaml` 运行。

`represent` 不调用任何决策模型；`plan` 只运行同一个联合策略 rollout（贪心），
不重新生成表示；`train` 只更新 `adapter.*` 参数，预训练 encoder/decoder 冻结。
输出 JSON 只含有限数值（写入时 `allow_nan=False`）。

## Python API

包名是 `cleaning`，仓内统一 `cleaning.*`、`utils.*`：

```python
from cleaning.configuration import load_representation_settings
from cleaning.representation.pipeline import build_candidate_task_set
from cleaning import plan_candidate_task_set

settings = load_representation_settings()
task_set = build_candidate_task_set(mask, settings, task_id="scene-001")
problem, result, route = plan_candidate_task_set(task_set)  # 默认 rrnco 联合策略
```

仓库根是 PEP 420 命名空间包（没有 `__init__.py`）；取消 `MORPH.utils` 的接口承诺，
不保留别名/转发模块。包内统一 `import cleaning.*` / `import utils.*`。

## 目录

```text
cleaning/           主流程：contracts / representation / primitives（含 parametric）/
                    interfaces / decision（含 action_space、models/rrnco、training）/
                    trajectory
utils/              冻结几何内核（被 cleaning 引用，不改几何语义）
configs/            唯一配置来源；base.yaml 内联全部标定
scripts/            数据准备与报告（不进主流程）
data/ results/ logs/ checkpoints/   历史数据与权重（不是代码）
tests/              contracts / representation / primitives / decision / trajectory
```

## 目录树

```text
cleaning/contracts/          Pose、MotionUnit、MotionPlan、CandidateTaskSet、PlanningDomain
cleaning/representation/     mask → target（pipeline.build_candidate_task_set）+ domain_builder
cleaning/primitives/         候选 → MotionPlan / MotionUnit
  └── parametric/            轴/起始侧/条带序/起点/绕向/分解/合并 + program.py 确定性几何服务
cleaning/interfaces/         JSON 元数据 + NPZ 几何（含 planning_domain）
cleaning/decision/           problem_builder、constraint_manager、cost_model、
                             transition_model、coverage_constraints、validator、
                             evaluator、planning_context
  ├── contracts/             DecisionProblem / DecisionResult / MotionProgram
  ├── action_space/          五类动作、合法枚举、mask、apply_action 状态推进、状态/局部关系编码
  ├── models/rrnco/          weights → loader → encoder/decoder（冻结）
  │                          + local_motion_encoder / action_decoder / network / model
  ├── training/              dataset / group_split / rollout_sampler / reward /
  │                          policy_gradient / trainer / validation / checkpoint / metrics
  └── baselines/             joint_cost（固定几何对照，独立脚本调用）
cleaning/trajectory/         route_assembler、action_sequence、route_exporter
utils/                       workspace（足迹唯一实现）、candidates、skeleton、
                             consolidation、planner、settings
configs/                     base / representation / primitives / decision /
                             training / trajectory / baseline_fixed_geometry
```

## 实现细节

### 数据结构

`CandidateTaskSet`（schema `candidate-task-set/2.1`）是一棵树
`targets → motion_plans → motion_units`，并携带明确类型的 `planning_domain`：

- `PlanningDomain`：原目标 mask/origin 引用、分支几何、可用原语与离散参数记录
  （含被拒记录及原因）、分解描述、邻接/合并候选。纯数据，无模型、无成本、无回调。
- `MotionUnit`：一条扫掠带，带 `geometry`、`entry_pose`/`exit_pose`、`coverage_geometry`、
  `raw_descriptors`（扫掠长度、转向数、覆盖率、`pass_id`、`fragment_index`）。
- `MotionPlan`：一套完整覆盖方案；决策层通过确定性几何服务即时实例化。

### 单一实现（改这些才有唯一权威）

| 概念 | 位置 |
|---|---|
| 工具足迹与覆盖几何 | `utils/workspace.py` |
| 执行成本 | `cleaning/decision/cost_model.py` |
| 业务约束（必执行/方向唯一/组织互斥/路线/覆盖） | `cleaning/decision/constraint_manager.py` |
| 确定性几何服务 | `cleaning/primitives/parametric/program.py` |
| 标定数值 | `configs/base.yaml` |

### 成本口径

`internal_cost_s = sweep_time + in-pass turn_time`，不含转移与接触切换；跳跃成本由
`transition_model` 单独定价。续接片段（同 plan、同 pass、同方向、相邻 fragment、端点
重合）零价。拆分同一物理轨迹不改变总成本。重复覆盖照常计入时间，并单独输出重叠指标。

### 单一联合策略

`cleaning/decision/models/rrnco/`：冻结 encoder/decoder（3,379,495 参数）+ 可训练
`adapter.*`。一次 rollout 依次决定：目标组织（整目标/分解/合并）、各组成区域原语、
完整离散几何参数、运动单元方向与执行顺序。采样几何后立即经 `apply_action` 调用几何
服务、注册真实运动单元并推进覆盖/位姿/成本。

五类动作：`SELECT_ORGANIZATION`、`SELECT_PRIMITIVE`、`SELECT_GEOMETRY`、
`SELECT_NEXT_UNIT`、`FINISH`。草稿自动提交不是随机动作；唯一合法选项直接执行，log-prob
与熵均为 0。

新增 `adapter.local_motion_encoder`（128 维、两层有向关系消息传递）、
`adapter.gated_fusion`（全局/局部可训练 sigmoid 门控）、
`adapter.state_query_projection`（真实位姿/最近单元/剩余覆盖/草稿/累计成本状态查询
residual 加入 decoder query）、`adapter.action_embedding` 与 `adapter.score_projection`。
状态通过 query 与动作表示的点积改变相对概率，不再给整组 logits 加同一标量。

### 训练

`cleaning/decision/training/`：组内相对优势直接使用完整路线成本 `J`：

```text
A_k = (mean(J_group) - J_k) / (std(J_group, unbiased=False) + eps)
loss = mean(-stop_gradient(A_k) * sum_log_probability_k) - beta * mean_per_decision_step_entropy
```

收益不再依赖固定几何参考解；固定参考成本与相对改进率移到独立实验报告。只优化
`adapter.*`，冻结正确性用一次真实更新后的参数比对证明。切分按
`data/mask_64B/scene_groups.json` 场景组整体分配。

### 配置

`configs/base.yaml` 是标定唯一来源（30 mm 工具、0.2 mm/px、150 px 覆盖直径、
120 px 采样间距、150 px 合并距离）。`configs/baseline_fixed_geometry.yaml` 只被
`scripts/evaluate_fixed_geometry_baseline.py` 读取。

## 当前状态

- 测试以精简后的套件运行；黄金 fixture 12 张逐字段锚定，未重生成。
- 预训练权重 3,379,495 参数冻结；可训练 adapter 参数由当前模块计算。
- 训练结果（`results/morph_joint_motion/` 未生成）：本次任务未运行训练，不声称任何性能数字。
- 固定几何对照（`fixed_geometry`）只经独立脚本运行。

## 验证

```bash
./.conda/bin/python -m pytest -q tests
```
