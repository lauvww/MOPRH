# AGENTS.md — MORPH

本规则覆盖 MORPH 仓库全仓。

## 论文边界

- 论文一（`cleaning/representation` + `cleaning/primitives`）：只输出目标、完整覆盖方案、运动单元几何、参数域、候选/参数域描述、工具足迹、几何可行性与上游声明的连接可行性。禁止输出成本、评分、选择、顺序或最终路线。
- 论文二（`cleaning/decision`）：只消费 CandidateTaskSet（含 `planning_domain`），由同一个 RRNCO 策略联合决定目标组织、原语、离散几何参数、方向与执行顺序，输出 DecisionResult。几何参数化实例化通过确定性几何服务（`cleaning.primitives.parametric.program`）完成并经 `apply_action` 注册真实运动单元；不调用表示流水线，不重新识别或分割污渍。
- CandidateTaskSet 是两篇论文唯一数据接口，`planning_domain` 是其明确类型字段之一。
- `cleaning/trajectory` 只按 DecisionResult 组装导出最终选中的实际几何与顺序，不重新选择、不重调几何生成器。

## 单一联合策略

- 同一个 RRNCO 策略在一次完整 rollout 中依次决定：`SELECT_ORGANIZATION`、`SELECT_PRIMITIVE`、`SELECT_GEOMETRY`、`SELECT_NEXT_UNIT`、`FINISH` 五类动作。
- 采样几何后立即实例化真实轨迹、足迹与出入口，后续决策读取更新后的事实；清洁几何与执行顺序可交错，不得先固定整幅图几何再只训练排序。
- 冻结原 RRNCO encoder/decoder（3,379,495 参数，只作数据读取）；新增局部关系编码、门控融合、动作嵌入、状态查询全部归入 `adapter.*`，同一个 optimizer 更新。不增加第二个策略/价值网络/训练框架。

## MotionPlan 三层约束

不得压平：

1. 选中 plan 的全部 unit 必须执行。
2. 同一 `alternative_group_id` 恰选 1 个 plan。
3. 同一 `(plan_id, geometry_unit_id)` 的方向变体恰选 1 个，覆盖几何逐像素相同。

`validate_decision` 逐条报失败原因，不静默回退。业务可行性统一由 `constraint_manager.py` 判定，动作生成/mask/validator 不各写一份。

## 冻结参数

- 30 mm 工具、0.2 mm/px、有效覆盖直径 150 px；最小可执行面积 8 mm² 对应 200 px。
- 候选采样与相邻目标聚类间距 120 px；轨迹段合并距离 2 个工具半径即 150 px。两者语义不同，不得混用。
- `configs/base.yaml` 是标定的唯一来源，任何层不得写第二份。
- `utils/workspace.py` 是足迹/覆盖几何单一实现；`cleaning/decision/cost_model.py` 是唯一执行成本实现；`cleaning/decision/constraint_manager.py` 是业务判定（必执行 slot、方向唯一、组织互斥与来源归属、路线完整性、覆盖）的唯一实现。
- 任何几何改动必须用 12 张 `golden_00c1387` 逐字段验证，不得重生成 fixture。

## 禁止事项

- 禁止 import Ground_SAM、RRNCO、rl4co、tensordict 或训练源码。外部权重只作为数据读取。
- 仓内统一 `cleaning.*`、`utils.*` 导入；取消 `MORPH.utils` 接口承诺，不保留别名/转发模块。
- 禁止用 if/else 规则路由替代统一成本比较。
- 禁止用大惩罚数代替硬约束；不可行动作必须 mask 掉。
- 禁止放宽覆盖阈值或牺牲覆盖换取时间。
- 训练只允许更新 `adapter.*` 参数；预训练权重冻结，只落 adapter checkpoint，不改 `checkpoints/` 下的原始权重。旧 adapter 文件保留为历史结果，不迁移加载。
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
