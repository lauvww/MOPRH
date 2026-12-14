# MORPH

**MORPH — Multi-region Optimization and Robotic Path-planning for Hygiene**
面向清洁任务的多区域运动组织与路径联合规划算法

项目定位：机器人自主清洁任务表示与运动联合决策算法。

MORPH 的当前代码主线对应两篇论文，并通过一个数据合同连接：

1. **任务表示与候选原语构建**：最终二值 mask + 工具标定 → 清洁目标、完整覆盖方案 `MotionPlan`、逐条扫掠带 `MotionUnit`、几何描述、覆盖几何与可行性。
2. **多区域联合规划**：CandidateTaskSet → DecisionProblem → 单一决策模型接口 → DecisionResult → 整盆路线。

第一篇不做成本、评分、选择或顺序；第二篇只消费候选数据，不重写候选几何；trajectory 只按决策结果组装路线。

## 当前入口

仓库主入口是 `main.py`，有三个子命令：

```bash
# 最终 mask → CandidateTaskSet.json + CandidateTaskSet.npz（同 stem 自动派生）
./.conda/bin/python main.py represent --input data/mask_64B/val/001-20260526.png \
  --output /tmp/prism-task/scene-001.json

# CandidateTaskSet → 决策 + 统一路线数据（默认模型：rrnco 联合决策）
./.conda/bin/python main.py plan --input /tmp/prism-task/scene-001.json \
  --output /tmp/prism-task/scene-001-route.json

# 对照臂：声明顺序基线 / 无神经提议的成本搜索
./.conda/bin/python main.py plan --input scene-001.json --output route.json \
  --model declared_geometry
./.conda/bin/python main.py plan --input scene-001.json --output route.json \
  --model joint_cost

# 挂上训练好的 adapter（只对 rrnco 有效；base sha256 不符直接报错）
./.conda/bin/python main.py plan --input scene-001.json --output route.json \
  --adapter results/rrnco_training/best_adapter.ckpt

# 训练 adapter（冻结 encoder/decoder，只落 adapter checkpoint）
./.conda/bin/python main.py train --config configs/training.yaml
./.conda/bin/python main.py train --config configs/training.yaml --smoke
./.conda/bin/python main.py train --config configs/training.yaml --resume results/rrnco_training/last_adapter.ckpt

# 可选初始位姿（开放路径起点）
./.conda/bin/python main.py plan --input scene-001.json --output route.json \
  --initial-pose 0 0 0
```

`represent` 不调用任何决策模型；`plan` 不重新生成表示与运动单元；`train` 只更新 `adapter.*`
（当前 49,539 参数 = legacy 22,530 + 参数化几何 27,009），预训练 encoder/decoder 冻结并在每 epoch
校验 `max|Δ|` 严格为 0，只写 adapter checkpoint。输出 JSON 只含有限数值（写入时 `allow_nan=False`）。

## Python API

包名是 `cleaning`（不是 `MORPH.cleaning`）：

```python
from cleaning.configuration import load_representation_settings
from cleaning.representation.pipeline import build_candidate_task_set
from cleaning import plan_candidate_task_set

settings = load_representation_settings()
task_set = build_candidate_task_set(mask, settings, task_id="scene-001")
problem, result, route = plan_candidate_task_set(task_set)  # 默认 rrnco 联合决策
```

仓库根是 PEP 420 命名空间包（没有 `__init__.py`），所以外部项目仍可 `import MORPH.utils` 使用冻结几何内核；但 `import MORPH.cleaning` 会被守卫直接拒绝——同一个包两个模块名会产生重复类对象。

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
cleaning/contracts/          Pose、MotionUnit、MotionPlan、CandidateTaskSet
cleaning/representation/     mask → target（pipeline.build_candidate_task_set）
cleaning/primitives/         候选 → MotionPlan / MotionUnit
  └── parametric/            参数化几何：轴/起始侧/条带序/起点/绕向/分解/合并
cleaning/interfaces/         JSON 元数据 + NPZ 几何
cleaning/decision/           problem_builder、constraint_manager、cost_model、
                             transition_model、coverage_constraints、
                             validator、evaluator、joint_solver、route_refinement、
                             geometry_bundle
  ├── contracts/             DecisionProblem / DecisionResult
  ├── action_space/          9 种动作、合法枚举、mask、几何候选、状态编码
  ├── models/rrnco/          weights → loader → encoder/decoder（冻结）+ adapter
  │                          → network → model
  ├── training/              dataset / group_split / rollout_sampler / reward /
  │                          policy_gradient / trainer / validation / checkpoint / metrics
  └── baselines/             declared_geometry（结构对照）、joint_cost（成本对照）
cleaning/trajectory/         route_assembler、action_sequence、route_exporter
utils/                       workspace（足迹唯一实现）、candidates、skeleton、
                             consolidation、planner、settings
configs/                     base / representation / primitives / decision /
                             training / trajectory
```

## 实现细节

### 数据结构

`CandidateTaskSet` 是一棵树：`targets → motion_plans → motion_units`。val/001 实测 21 个目标 / 45 个 plan / 315 个 unit。

- `MotionUnit`：一条扫掠带。带 `geometry`（折线）、`entry_pose`/`exit_pose`（真实出入口与朝向）、`coverage_geometry`（工具足迹）、`raw_descriptors`（扫掠长度、转向数、覆盖率、`pass_id`、`fragment_index`）。
- `MotionPlan`：一套完整覆盖方案，`motion_units` 全部必执行；同一目标的多套方案互斥。
- `DecisionResult`：选中的 plan、unit、变体、执行顺序，以及几何记录与审计。

### 单一实现（改这些才有唯一权威）

| 概念 | 位置 |
|---|---|
| 工具足迹与覆盖几何 | `utils/workspace.py` |
| 执行成本 | `cleaning/decision/cost_model.py` |
| 五类约束判定 | `cleaning/decision/constraint_manager.py` |
| 标定数值 | `configs/base.yaml` |

### 成本口径

`internal_cost_s = sweep_time + in-pass turn_time`，不含转移与接触切换；跳跃成本由 `transition_model` 单独定价。续接片段（同 plan、同 pass、同方向、相邻 fragment、端点重合）零价，其他前驱仍按真实行程计费。单元拆分不改变物理路线总成本（`tests/primitives/test_split_cost_invariance.py`）。

### 神经决策模型

`cleaning/decision/models/rrnco/`：`weights`（受限反序列化，只读张量）→ `loader`（严格键对齐）→ `encoder`/`decoder`（冻结，3,379,495 参数）→ `adapter`（特征投影、成本偏置、动作类型与几何编码）→ `network`（自回归解码，非法动作 `-inf`）→ `model`（输出 DecisionResult）。

adapter 当前 49,539 参数：legacy 22,530（22 列节点特征）+ 参数化几何 27,009。新增分支输出层置零，扩展初始化时是精确 no-op；旧 adapter 以 `adapter_format: legacy` 原样加载。

### 参数化几何

`cleaning/primitives/parametric/` 把离散参数实例化成 `MotionPlan`：

- Area：离散轴（PCA 长/短轴各 ±30°）、起始侧、沿轴方向、条带序（serpentine / boustrophedon / longest_first）。
- Contour：环路起点、绕向、访问顺序。
- Branch：起始分支、遍历方向、入端。
- 分解：缩颈分解与凹陷分解，子区域并集逐像素等于原区域。
- 合并：间距门槛 + `allowed_region` 校验，与独立方案互斥。

默认参数逐点复现 `utils.candidates` 的三族候选（`tests/decision/test_parametric_geometry.py`）。

### 训练

`cleaning/decision/training/`：奖励 `R = (J_ref − J)/max(J_ref, ε)`，`J_ref` 为同一 problem 的 `JointCostBaseline`；组内标准化优势、零方差组跳过；只优化 `adapter.*`，每 epoch 断言预训练参数 `max|Δ| = 0`。切分按 `data/mask_64B/scene_groups.json` 的场景组整体分配，同组不跨 split。

### 配置

`configs/base.yaml` 是标定唯一来源（30 mm 工具、0.2 mm/px、150 px 覆盖直径、120 px 采样间距、150 px 合并距离）。其余 yaml 只 `extends: base.yaml`。

## 当前状态

- 测试 233 项全绿；黄金 fixture 12 张逐字段锚定，未重生成。
- 预训练权重 3,379,495 参数冻结；可训练 adapter 49,539。
- 训练结果（`results/rrnco_training/`）：验证 115.24 → 110.58 s，测试 96.93 → 95.03 s，仍劣于 `joint_cost`（验证 +2.72 s，测试 +3.39 s）。`optimality_proven=false`。
- 参数化几何动作尚未接入策略采样：同一实例的 K 个 rollout 共享一套几何，`log_probability` 只累计结构动作。在补上这一步之前，不能声称模型联合决定了几何。

## 验证

```bash
./.conda/bin/python -m pytest -q tests
```
