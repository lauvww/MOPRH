# AGENTS.md — MORPH

本规则覆盖 MORPH 仓库全仓。

## 论文边界

- 论文一（`cleaning/representation` + `cleaning/primitives`）：只输出目标、完整覆盖方案、运动单元几何、覆盖几何与可行性。禁止输出成本、评分、选择、顺序或最终路线。
- 论文二（`cleaning/decision`）：只消费 CandidateTaskSet，输出 DecisionResult。
- CandidateTaskSet 是两篇论文唯一数据接口。决策只读候选几何，不反向依赖表示层。
- `cleaning/trajectory` 只按 DecisionResult 组装导出，不重新选择。

## MotionPlan 三层约束

不得压平：

1. 选中 plan 的全部 unit 必须执行。
2. 同一 `alternative_group_id` 恰选 1 个 plan。
3. 同一 `(plan_id, geometry_unit_id)` 的方向变体恰选 1 个，覆盖几何逐像素相同。

`validate_decision` 逐条报失败原因，不静默回退。

## 冻结参数

- 30 mm 工具、0.2 mm/px、有效覆盖直径 150 px；最小可执行面积 8 mm² 对应 200 px。
- 候选采样与相邻目标聚类间距 120 px；轨迹段合并距离 2 个工具半径即 150 px。两者语义不同，不得混用。
- `configs/base.yaml` 是标定的唯一来源，任何层不得写第二份。
- `utils/workspace.py` 是足迹/覆盖几何单一实现；`cleaning/decision/cost_model.py` 是唯一执行成本实现；`cleaning/decision/constraint_manager.py` 是五类判定（必执行、替代互斥、变体唯一、路线完整性、覆盖）的唯一实现。
- 任何几何改动必须用 12 张 `golden_00c1387` 逐字段验证，不得重生成 fixture。

## 禁止事项

- 禁止 import Ground_SAM、RRNCO、rl4co、tensordict 或训练源码。外部权重只作为数据读取。
- 禁止 `MORPH.` 前缀导入（同一包两个模块名会产生重复类对象）。
- 禁止用 if/else 规则路由替代统一成本比较。
- 禁止用大惩罚数代替硬约束；不可行动作必须 mask 掉。
- 禁止放宽覆盖阈值或牺牲覆盖换取时间。
- 训练只允许更新 adapter 参数；预训练权重冻结，只落 adapter checkpoint，不改 `checkpoints/` 下的原始权重。
- 禁止覆盖/删除 `results/`、CSV、mask 数据、checkpoint 与 fixture。
- 规划输入仅最终二值 mask + 工具标定；不做检测分割、allowed_region 相交、机器人坐标映射或仿真。

## 环境与入口

- 一律用仓内 `./.conda/bin/python`。
- 入口 `main.py`：

```bash
./.conda/bin/python main.py represent --input mask.png --output task_set.json
./.conda/bin/python main.py plan --input task_set.json --output route.json
./.conda/bin/python main.py train --config configs/training.yaml
```

## 验证

```bash
./.conda/bin/python -m pytest -q tests
```

测试输出是证据数值，不是业务 go/no-go 判决。
