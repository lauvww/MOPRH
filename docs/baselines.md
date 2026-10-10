# Baseline 登记簿（docs/baselines.md）

本文件登记**必须改代码才能表达**的 baseline（AGENTS.md 工程纪律 2 的例外台账），
以及**故意的方法层变更**（会移动基线、需要重跑与留痕的算法行为修改）。
规则：每个条目写清 baseline id、为什么不能用 settings 旋钮表达、改了哪些代码、
默认行为是否保持不变。新增条目在此追加，不改 AGENTS.md。

---

## E05（contour-only）/ E06（area-only）——计划书 I0 单一原语臂

- **为什么不能纯配置表达**：`branch_sweep` 原是常开基底，settings 只有 contour/lawnmower/spiral 三个族开关和总闸 `candidates_enabled`，无法表达"关掉骨架族、只留一个其他族"。
- **改动**：`ActionPointSettings` 新增 `candidate_skeleton_enabled`（默认 True，旧配置行为不变）+ 全族关闭时的加载报错；`planner.py` 按该开关决定骨架候选是否入池（候选池为空时回退骨架走行，原有路径）。E01（skeleton-only）仍由总闸表达，无需新旋钮。
- **默认行为**：不变（E00-E03 与黄金基线逐字段一致）。

## E07（执行时间成本选择）——计划书完整方法的开环规划核心

- **为什么不能纯配置表达**：统一执行成本模型要成为 selection 的一部分（计划 2.1），需要新的成本项与控制器参数，纯 settings 覆盖无法产生"按预测执行时间排序"这一新行为。
- **改动**：`weights.py` 新增 `ExecutionCostModel`（冻结控制器参数，与 `system/` 层评价器共用同一实例）；`selection.py` 的成本函数在 `execution_time` 模式下用预测执行时间项替换长度项（覆盖损失、硬闸、确定性 tie-break 不变）；`candidates.py` 新增运动分解（sweep/transfer/turn/contact-switch）。
- **默认行为**：`normalized_length` 为默认模式，保持 E00-E03 与黄金基线逐字段不变。

## I4（形状规则选择）——计划书 4.1 内部基线

- **为什么不能进算法包**：计划要求"根据验证集确定的形状规则选择原语"，但工程纪律 2 禁止在算法里写规则路由。
- **实现方式**：在 `system/baselines/` 实现为**外部基线适配器**——输入与 PRISM 相同的最终 mask，按验证集定死的规则直接产出一条与 PRISM 同格式的 route dict，交统一执行评价器打分。规则代码不进 `utils/`，算法包零改动；评价口径与 2.1 一致（外部方法同样只经统一动作表示与共同评价器）。

---

## 故意的方法层变更（移动基线，需重跑与留痕）

### M1：动作复杂度项退出选择成本（权重默认 0.2 → 0.0）

- **依据**：计划 2.1"原语编码点数保留为表示规模指标，不作为主要执行复杂度指标"。
- **原因**：冻结执行成本模型按 sweep/transfer/turn/contact-switch 计时，没有点数项；编码点数按原语族系统性分化（骨架 waypoint 数百个 vs 面积 sweep 1 个锚点），该项实质是按编码稀疏度奖励原语，不是按执行难度。按参考量归一（如按清扫长度）不改变这个方向——计数差异是真实的，定价它就是把编码差异当执行成本。
- **改动**：`utils/settings.py` 与 `utils/weights.py` 的默认权重改为 0.0（解析器改读 dataclass 默认，消掉重复字面量）；`selection.py` 继续计算并在审计行报告该项，只是不参与成本。旋钮保留，设 >0 即可跑"编码驱动变体"消融。
- **影响**：E00-E03 全量重跑；黄金 fixture 重生成（差异仅 cost 字段与设置回显，几何/选择/计数不变——12 张 fixture 与 200 张全量均已复核）。
- **日期**：2026-10-09。

### M2：执行成本分解统一到程序基（sweep+transfer == planned）

- **依据**：审查发现的几何基不一致——骨架路线的行走折线、可执行程序（motion_primitives）、覆盖记账几何（planned_sweep_segments 按 mask 重切）三个长度相差 4-8%，导致候选成本用一种基、路线记录用另一种基，H1（预测 vs 实际一致性）带系统偏差。
- **改动**：路线级分解与骨架候选分解的长度分量统一按程序基计算（transfer = 返程腿 + 段间转移；sweep = planned − transfer），保证 `sweep + transfer == planned_path_length_px` 精确成立；`system/expand.py` 优先消费路线持久化分解（与分割方式无关的单一事实来源），外部路线才走几何展开。转向计数按工具半径跑长计量（光栅锯齿不再计为转向）。
- **影响**：只动 E07 的成本输入与记录口径；E00 的 `path_length_px` 公式未变，200 张全量与归档逐指标一致。
- **日期**：2026-10-09。
