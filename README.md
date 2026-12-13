# PRISM

**Primitive Representation and Intelligent Selection for Manipulation**
面向机器人操作的清洁任务表示与联合路线规划框架

PRISM 的当前代码主线对应两篇论文，并通过一个数据合同连接：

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

# 可选初始位姿（开放路径起点）
./.conda/bin/python main.py plan --input scene-001.json --output route.json \
  --initial-pose 0 0 0

# 只用 adapter 的无标签策略改进（冻结 encoder/decoder）
./.conda/bin/python main.py train --config configs/training.yaml
./.conda/bin/python main.py train --config configs/training.yaml --smoke
./.conda/bin/python main.py train --config configs/training.yaml --resume results/rrnco_training/last_adapter.ckpt
```

`represent` 不调用任何决策模型；`plan` 不重新生成表示与运动单元；`train` 只更新 `adapter.*`（22,530 参数），
预训练 encoder/decoder 冻结并在每 epoch 校验 `max|Δ|` 严格为 0，只写 adapter checkpoint。
输出 JSON 只含有限数值（写入时 `allow_nan=False`）。

## Python API

包名是 `cleaning`（不是 `PRISM.cleaning`）：

```python
from cleaning.configuration import load_representation_settings
from cleaning.representation.pipeline import build_candidate_task_set
from cleaning import plan_candidate_task_set

settings = load_representation_settings()
task_set = build_candidate_task_set(mask, settings, task_id="scene-001")
problem, result, route = plan_candidate_task_set(task_set)  # 默认 rrnco 联合决策
```

仓库根是 PEP 420 命名空间包（没有 `__init__.py`），所以外部项目仍可 `import PRISM.utils` 使用冻结几何内核；但 `import PRISM.cleaning` 会被守卫直接拒绝——同一个包两个模块名会产生重复类对象。

## 目录

```text
cleaning/           主流程：contracts / representation / primitives / interfaces /
                    decision / trajectory
utils/              冻结几何内核（被 cleaning 引用，不改几何语义）
configs/            唯一配置来源；base.yaml 内联全部标定
data/ results/ logs/ checkpoints/   历史数据与权重（不是代码）
tests/              contracts / representation / primitives / decision / trajectory
```

## 验证

```bash
./.conda/bin/python -m pytest -q tests
```
