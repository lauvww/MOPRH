# 排序输入表示修正 + GTSP 候选级结构（2026-12-09）

本文件是本次改动的完整记录。范围只有决策层的排序输入与候选级结构，
表示层（`utils/` 的候选生成）零改动。所有数字都是本地实测值，跑法与产物路径在文末。

---

## 1. 结论先行

### 1.1 时间矩阵 T 是否真的进入模型前向计算？

必须分两句话回答，因为它们不同：

**训练时：没有。本次改动之后的推理时：进入（作为"代价矩阵"槽位）。**

事实部分：

- checkpoint 是 `checkpoints/ATSP/epoch_199.ckpt`，SHA256 在改动前后均为
  `0775f27aeb2abfb80ca19cd6365ce887fb71c2f925da247988f171b1fcff1cd3`。
- 读出的 state_dict 共 468 个张量；`[k for k in sd if 'dur' in k.lower()]` 为空。
  训练时 `use_duration_matrix=False`，**时间矩阵从未作为独立输入参与训练**。
- 本次没有训练、没有改 checkpoint、没有新增参数。`OrderingPolicy.state_dict()`
  的键集合与 checkpoint 的 `policy.*` 键集合逐项相等（有测试断言）。

推理时的实际数据流（`decode_gtsp` / `tour`）：

```python
encoded = policy.encode(problem.time_s, problem.coords_mm)   # 代价矩阵 + 坐标
```

也就是说，**T 确实被喂进了 encoder + pointer**，占用的是训练时那张"代价矩阵"的
同一个参数槽位。所以不能说"T 只用于评价器"。

但"进入前向计算"不等于"模型学会了时间"：

- 权重里没有任何与时长相关的参数，训练目标里也没有时长项。模型学到的是
  「给定一张代价矩阵和节点坐标，输出次序」，与那张矩阵是距离还是时间是无关的。
- `T[i,j] = distance_mm[i,j]/transfer_speed + turn_time·turn_ij + contact_switch_time`，
  `turn_ij ∈ {0,1}`。所以每条**非对角边**上 T 是 D（毫米）的仿射函数：
  `T_off = a·D_off + b`，`a = 1/transfer_speed_mm_s`（0.00833 s/mm），
  `b = contact_switch_time_s`（0.25 s），可计费转向再加 `turn_time_s`；
  对角线两者都置 0（「不移动」不是转移）。
- 关键细节：编码前做逐实例 min-max 归一化，而**最小值都来自那条为 0 的对角线**
  （两边都是 0）。于是（无可计费转向时）`T̂ = α·D̂ + β`，
  `α = a·maxD/(a·maxD + b)`，`β = b/(a·maxD + b) = 1 − α`，两者都是实例级常数。
  也就是说：**T̂ 是 D̂ 的正仿射变换**，不含任何 D 之外的几何信息。
  实测 val/200（0 条可计费转向）上 `max|T̂ − D̂| = 0.129`，差异正是这层压缩。
- 对任何对代价矩阵单调的模型，正仿射都不改变最优顺序；但神经网络不耐受尺度与偏移，
  所以喂 T 与喂 D 会给出不同顺序 —— 那是**刻度差异**，不是"模型理解了时间"。
  `b`（接触切换）与 `turn_time` 都是控制器常数，可计费转向再多也只是常数项。
- 六图上可计费转向只占全部非对角对的 **0.168%（30 / 17894）**。
- 因此：喂 T 是否比喂 D 更好，**本次做了实测，结论是"会改变顺序，但收益可忽略"**：

  | 喂给代价矩阵槽位 | 六图合计总时间 | 相对 |
  |---|---:|---:|
  | T（冻结模型定价） | 791.612 s | — |
  | D（纯几何距离） | 793.165 s | +0.20% |

  但**六张图的解码顺序全部不同**。也就是说 T 确实在改变输出（不是被忽略），
  只是落在总成本上只有 0.2%。原因是 T 与 D 只差一个常数偏移（加上 0.168% 的
  转向边），归一化把它变成对比度差异；解码器看到的是同一个几何的两种刻度。

  这条实测的意义：**T 不是装饰**（改了顺序就变），但**也不能被称为模型的输入能力**
  （差异来自控制器常数与转向边，不是模型对时间的理解）。

**这意味着什么**（不许粉饰）：

- 不能声称「模型已经学会时间代价」。任何以此为前提的表述都是错的。
- 也不能声称「模型已经学会用真实坐标」。它训练时看的是圆心布局的伪坐标。本次把
  真实坐标喂进去，是让输入**语义正确**，不是让模型**学会了什么新东西**；方向特征
  分支在新输入上的行为是外推，无性能保证。
- 本次所有对比只报告「输出是否合法」与「成本是多少」，不报告性能优越性。
- 若要让 T 真正参与学习，只能重新训练（本次明确不做）。相关局限见第 13 节。

### 1.2 排序输入改了什么

| 项目 | 旧 | 新 |
|---|---|---|
| 节点位置 | 目标 bbox 质心（每个目标 1 点，无方向） | 真实 `entry_pose` / `exit_pose`（图像像素，来自导出 sweep 折线） |
| 方向特征 | `arange(n)*2π/n` 圆周伪坐标 | 真实相对布局（毫米，各向同性，`mm_per_px` 固定） |
| 转移距离 | 质心到质心 | `|exit_i → entry_j|`，标注为几何下界 |
| 转移时间 | 直线行程 + 一次接触切换 | 行程 + 转向（超阈值计 1 次）+ 一次接触切换，冻结 `ExecutionCostModel` |
| 转向 | 完全没有 | `DeltaHeading[i,j] = wrap(entry_heading_j − exit_heading_i)` |
| 方位 | 没有 | `Phi[i,j] = atan2(entry_j.y − exit_i.y, entry_j.x − exit_i.x)`，与 DeltaHeading 分开 |
| 目标自身清洁 | 混在 `order_cost` 的目标循环里，语义隐式 | 单列 `internal_time_s`，每次访问只计一次 |
| 路径闭合 | 隐式开口（质心距离本身不含回程），无契约 | 显式开口为默认；`closed=True` 才加一段回程 |

非对称性：D 与 T 都**不**对称化。构造性测试用「i 的出口到 j 的入口 100px，
j 的出口到 i 的入口 √(100²+60²)px」证明两条方向不同；在 val/001 的 21 目标实例上
实测 420 个非对角对里有 148 对的 `time_s[i,j] ≠ time_s[j,i]`。

### 1.3 六图三方对比（第一阶段实验 A）

共用一把尺子：**同一批仲裁后的 21/44/106/27/60/15 个目标，真实端点位姿，
冻结成本模型，每个目标清洁只计一次，开放路径**。三臂唯一的差别是**顺序**。

> **2026-12-10 修正（必读）**：本表初版的总时间系统性偏低，原因是
> `decisions_for_routes` 从**声明载体**（pool index 0）读运动分量，而仲裁可能
> 选了别的成员。在 val/001 的大区域上，声明载体是 26799 px 的骨架走行、
> 实际选中是 103551 px 的面积扫掠过，内部清洁时间被低估约 3 倍。
> 修正后四个臂共用同一份"实际选中候选"的几何，下表是修正后的数字。
> 修正前的 `final` 运行保留在 `results/ordering_representation/final/`，
> 不删除，但它不可用于跨臂比较。

| 图 | 目标 | Greedy+2opt | 旧伪坐标 RRNCO | 新真实坐标 RRNCO | 旧 vs Greedy | 新 vs Greedy |
|---|---:|---:|---:|---:|---:|---:|
| val/001-20260526 | 21 | 492.12 s | 500.32 s | 497.63 s | +1.66% | +1.13% |
| val/017-20260528 | 44 | 481.99 s | 488.88 s | 482.43 s | +1.43% | +0.09% |
| val/018-20260528 | 106 | 450.14 s | 463.83 s | 449.24 s | +3.04% | **−0.20%** |
| val/064-20260604 | 27 | 259.82 s | 263.80 s | 261.93 s | +1.53% | +0.81% |
| val/185-20260811 | 60 | 385.51 s | 393.03 s | 384.13 s | +1.96% | **−0.34%** |
| val/200-20260826 | 15 | 40.35 s | 41.35 s | 40.55 s | +2.48% | +0.50% |
| **合计** | 273 | **2109.83 s** | **2151.07 s** (+1.95%) | **2115.89 s** (+0.29%) | | |

转移成本合计（同一尺子下只算 gap 部分）：

| 臂 | 转移时间合计 |
|---|---:|
| Greedy+2opt | 161.12 s |
| 旧伪坐标 RRNCO | 202.37 s |
| 新真实坐标 RRNCO | 167.19 s |

合法性：三臂 6/6 图全部合法（每 cluster 恰好一个候选、无重复、无不可行转移、
无既不可达又被强选的节点）。

**怎么读这张表**（不盖戳）：

- 修正输入后，学习臂相对 greedy 的差距从 **+1.95% 收窄到 +0.29%**，
  并在 2/6 张图上反超（val/018 好 0.20%，val/185 好 0.34%）。
  这是输入表示修正的效果，不是模型变强。
- 但 **greedy+2opt 在 4/6 张图上仍不劣于学习臂，合计仍略优**。
  不能声称"学习策略更好"；只能说"输入语义修正后，两者基本持平"。
- 学习臂的转移时间（167 s）仍高于 greedy（161 s），它的优势（如果有）
  来自别处，本次不给结论。
- 六张图只是初步验证，不足以支撑泛化结论。

### 1.4 候选级 GTSP（第二阶段）

新增 `system/decision_problem.py`（GTSP 数据结构）与 `system/gtsp_decoder.py`
（cluster-constrained 解码）。候选级实例经过**覆盖硬闸**后构建：每个目标只给
通过闸的池成员（闸的判据就是仲裁器在用的那条，不另写一份）。

> **2026-12-10 修正**：初版候选级实例不过闸（21 目标 45 候选），解码器因此
> 可以选低覆盖短行程候选，在某些区域覆盖率只剩 40%。覆盖是硬约束不是软项，
> 现已强制过闸（同图 37 候选）。过闸前后的候选级数字不可混用。

| 图 | 目标数 | 过闸候选数 | 候选级 GTSP 总时间 | 其中候选内部清洁 | 其中转移 |
|---|---:|---:|---:|---:|---:|
| val/001-20260526 | 21 | 37 | 492.63 s | 480.65 s | 11.98 s |
| val/017-20260528 | 44 | 78 | 494.63 s | 472.75 s | 21.88 s |
| val/018-20260528 | 106 | 181 | 486.55 s | 443.80 s | 42.75 s |
| val/064-20260604 | 27 | 50 | 268.41 s | 253.85 s | 14.56 s |
| val/185-20260811 | 60 | 109 | 378.06 s | 351.98 s | 26.08 s |
| val/200-20260826 | 15 | 28 | 40.13 s | 34.80 s | 5.33 s |
| **合计** | 273 | **483** | **2160.41 s** | 2037.83 s | 122.58 s |

关键现象（必须说清楚，否则这张表会被误读）：

- 候选级臂的**转移**合计 122.58 s，**低于**目标级的 161.12–202.37 s，
  代价是**内部清洁时间更高**（2037.83 s vs 1948.71 s）。
- 总时间比目标级略高（2160.41 s vs 2109.83–2151.07 s，+0.4%~+2.4%）。
- **这个差距不是"GTSP 更差"**，而是解码器的目标函数与评价器不一致：它只吃
  转移矩阵（模型结构决定），看不到候选自身的清洁时间。于是它偏向"转移便宜"
  的候选，而那些候选往往多扫一些重复覆盖。要让两者一致，必须把
  `internal_time_s` 变成每个 cluster 的**选择代价**——这在集束式指针解码器里
  没有天然位置，属于需要新方法（或重新训练）的工作，本次明确不做。
- 覆盖硬闸保证了选中的候选在覆盖上不被牺牲（每个 cluster 内选中的覆盖率
  等于该 cluster 最优；实测 val/001 21/21 满足），所以这里"更贵"是**多扫了**
  而不是**少扫了**。

因此**候选级臂不与三臂并列比较**：`ordering_ablation` 里它被标成
`comparable: False`，`summary.json` 不给它 `relative_to_greedy`。

---

## 2. 代码改动清单

新增：

| 文件 | 作用 |
|---|---|
| `system/ordering_input.py` | 真实端点位姿、D/T/Phi/DeltaHeading 四件套、开放/闭合路径定价 |
| `system/decision_problem.py` | `DecisionProblem` GTSP 实例：构造、校验、padding、JSON/NPZ 序列化、评价 |
| `system/gtsp_decoder.py` | cluster-constrained 解码（复用原 encoder + pointer，只改掩码） |
| `system/ordering_ablation.py` | 三臂对比 + 共用尺子 + 候选级附加臂 |
| `system/ordering_corpus.py` | 六图语料驱动（输出到 `results/ordering_representation/`） |
| `tests/test_input_representation.py` | 81 个用例 |
| `tests/test_gtsp_decoder.py` | 37 个用例 |

修改（最小必要）：

| 文件 | 改动 |
|---|---|
| `system/ordering_policy.py` | 删圆周伪坐标；`tour()` 必须传 `coords`；把编码与逐步打分拆成 `encode()` / `step_logits()` 供 GTSP 复用；`standardize_coords` 仅供复现臂 |
| `system/plan.py` | `TargetDecision` 增加 entry/exit pose 与 pose_source；`order_cost` / `build_transfer_matrix` / `order_with_policy` / `improve_order` 改用真实端点；新增 `internal_time`、`decision_transition_matrices`、`refresh_decision_geometry`、`sequence_decisions`；`plan_joint` 增加 `method=` |
| `tests/test_archive_replay.py` | **重锚**（见第 10 节，逐条说明理由） |
| `docs/baselines.md` | 登记 M8 |
| `AGENTS.md` | 决策层模块表补 5 个新模块 + 复现锚点补一句重锚说明 |

未改：`utils/` 全部（候选生成零改动）、`system/cost.py`、`system/selection.py`、
`system/evaluate.py`、`system/expand.py`、`system/policy_weights.py`、
`checkpoints/**`、`results/` 既有内容。

---

## 3. 删除圆周伪坐标（逐点兑现）

**旧代码**（`ordering_policy._decode`）：

```python
angles = torch.arange(nodes, dtype=torch.float32) * (2 * math.pi / nodes)
locs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).unsqueeze(0)
```

**现状**：该代码已从正常路径删除。`tour()` 的签名改为
`tour(cost_matrix, *, coords, seed=0, start=0, standardize_coords=True)`；
`coords` 是必填参数，缺了直接 `TypeError`。传进来的 `coords` 是
`visit_positions_mm()` 的输出：每个访问的 entry/exit 中点，单位毫米
（`× settings.deployment_mm_per_px`，E00 = 0.2 mm/px，各向同性）。

`encode()` 里对 `coords` 做一次固定标准化（去均值、除标准差），**不是可学习适配**：
没有新增参数，没有训练，`state_dict()` 键集合未变。

圆周布局只剩一处引用：`ordering_ablation._circle_coords()`，专供复现旧管线的
`legacy_pseudo_coords` 臂，并显式传 `standardize_coords=False`。这是对照组的实现，
不是产品路径。

**注意（诚实标注）**：`standardize_coords=True` 是本次引入的**未训练变换**。它在
语义上是必要的（毫米量级直接进网络会落在训练分布之外很远），但它不是模型学到的
归一化。这一条必须在论文里写成「固定的输入标准化」，不能写成「模型适配」。

---

## 4. entry/exit 位姿的提取

`extract_route_terminals(route)`：

1. 优先读 `planned_sweep_segments[*].action_points_xy`（规划器 costed、评价器度量的
   同一份 sweep 几何，已是图像坐标）；
2. 退回 `segments[*].action_points_xy`；
3. 再退回 `points`；
4. 都没有时才用 bbox 质心，并把 `pose_source` 写成 `bbox_centroid_fallback`。

朝向由**相邻点方向**算出（`polyline_heading`）：

- entry：从首点出发，第一个非退化步的方向；
- exit：到达末点的那一步方向，即 `last − previous`（不是 `previous − last`，
  后者会指回路径，是个容易被写错的细节）。

退化处理：

- 零长度步跳过（导出折线常有重复点）；
- 整条折线都是零长度 → `heading_rad = None`（单点目标就是「触碰」而非「清扫」），
  **不猜、不用区域中心代替**；
- `heading_rad = None` 的转移不计转向项，且 `delta_heading` 是 NaN，任何消费者都看得见。

来源字段记在 `TargetDecision.pose_source` 与
`DecisionProblem` 的候选 `pose_source`（`candidate_traversal` / `route_fallback` /
`missing_geometry`）。

---

## 5. D / T / Phi / DeltaHeading 的定义与实测

`build_transition_matrices(entry_poses, exit_poses, model)` 一次算出四个数组：

| 数组 | 定义 | 单位 |
|---|---|---|
| `distance_px[i,j]` | `hypot(entry_j − exit_i)` | 像素 |
| `distance_mm[i,j]` | `distance_px × mm_per_px` | 毫米 |
| `time_s[i,j]` | `distance_mm / transfer_speed + turn_count × turn_time + contact_switch_time` | 秒 |
| `phi_rad[i,j]` | `atan2(entry_j.y − exit_i.y, entry_j.x − exit_i.x)` | 弧度 |
| `delta_heading_rad[i,j]` | `wrap(entry_heading_j − exit_heading_i)`，区间 `(-π, π]` | 弧度 |
| `turn_count[i,j]` | `|delta_heading| ≥ 30°` 计 1 | 次 |

- **距离是几何下界**：`distance_kind = "straight_line_geometric_lower_bound"`，
  写进 `TransitionMatrices.as_dict()`、`DecisionProblem.metadata` 和每个 run 的
  `summary.json` 的 notes。PRISM 没有目标间避障路径规划器，所以这是下界，不是路径长度。
- **转向口径**：与表示层 `polyline_turn_count` 的默认阈值（30°）一致，避免决策层
  自带第二套转向约定。冻结模型只按 `turn_count` 计价，没有角度项，所以一次超阈值
  转向就计一次；角度本身仍保存在 `delta_heading_rad` 里可审计。
- **为什么 Phi 与 DeltaHeading 必须分开**：Phi 是「下一个目标在哪个方向」，
  DeltaHeading 是「工具要转多少」。合并后 180° 掉头和「同方位小转」无法区分。
  有专门测试：同一出口点不同出口朝向，Phi 相同而 DeltaHeading 不同。
- **对角线**：`time_s`、`distance`、`turn_count`、`delta_heading` 置 0，
  `phi_rad` 置 NaN（「不移动」没有方位，写 0 会声称「朝正东」），
  `feasible` 恒 False。
- **对称化禁止**：没有 `(M + M.T)/2`，没有 `min/max`。测试断言
  `not np.allclose(time_s, time_s.T)` 且逐项验证两条方向的解析值。

---

## 6. 局部清洁时间只计一次

拆成两个字段：

- `internal_time_s[c]`：候选自身的 sweep + 内部 transfer + turn + contact-switch，
  由冻结模型定价；
- `time_s[i,j]`：**只有转移**（行程 + 转向 + 一次接触切换）。

`DecisionProblem.total_time_s(sequence)`：

```
Σ internal_time_s[visited]  +  Σ time_s[相邻两跳]   （开放路径）
```

测试断言：

- 把 `internal_time_s` 从 1 s 改成 900 s，`time_s` 矩阵**逐字节不变**
  （局部清洁没有渗进转移）；
- 两目标实例的总时间 = 两段清洁 + 一个 gap，且换序后清洁部分不变；
- 单目标实例总时间 = 它自己的清洁时间（没有虚假 gap）。

`internal_time_s` 被登记为 evaluator-only（见第 8 节），解码器不读它 —— 因为它不是
转移，读它会让一次清洁被计多次。

---

## 7. 开放路径

- `path_time_s(..., closed=False)` 是默认：起点固定（可由 `depot_pose` 给定，缺省时
  就是第一个访问），末尾不加回程。
- `closed=True` 只加**一段**收尾腿：末个 exit → depot（无 depot 则回到首个 entry）。
- `order_cost(..., closed=False)` 与 `DecisionProblem.total_time_s(..., closed=False)`
  默认同口径。
- 测试：单目标不收费；开放路径成本严格等于「清洁 + gap 之和」且**严格小于**
  多算一段回程的数；`closed=True` 必须给 depot + model，否则明确抛错，不猜。

`depot_pose` 默认 `None`：机械臂 home 位姿是下游 Coppeliasim_VLA 的数据，PRISM 不编造。

---

## 8. 输入敏感性：字段存在但 forward 忽略的问题

这是本次任务的硬要求。处理方式是**把每个字段的角色显式登记**，并用测试钉住：

`system/decision_problem.py` 顶部：

```python
POLICY_INPUT_FIELDS = ("time_s", "coords_mm")
EVALUATOR_ONLY_FIELDS = {
    "distance_mm":        "time_s 对同一几何已定价（含逐边转向与接触项）；
                          两路都喂等于同一段行程报两个价，让解码器挑便宜的",
    "phi_rad":            "方位；冻结模型计价的是转向'变化量'，不是方位本身",
    "delta_heading_rad":  "产生 time_s 里转向项的角度，保留以便审计原始角度",
    "internal_time_s":    "候选自身清洁，由确定性评价器计一次；解码器不能读",
}
```

测试（`test_input_representation.py::TestDecisionProblem` /
`test_gtsp_decoder.py::TestInputSensitivity`）：

- 所有被携带的张量必须落在 `POLICY_INPUT_FIELDS ∪ EVALUATOR_ONLY_FIELDS ∪ {feasible}`
  里，任何新加的"看起来该进模型"的字段都会让测试失败；
- 移动 entry → `time_s` 变；移动 exit → 该 exit 出发的整行变（而不是列）；
- 旋转 heading → `turn_count` 从 0 变 1、`time_s` 变；
- 拉长距离 → `distance_mm` 与 `time_s` 同向变；
- **改 `time_s` 里被用到的边 → 解码出的顺序改变**（证明解码器真读矩阵）；
- **改 `coords_mm` → 顺序改变**（证明编码器真读坐标）；
- **改 `internal_time_s` → 顺序不变**（证明它确实只进评价器）；
- **改 `phi_rad` / `delta_heading_rad` → 顺序不变**（证明转向没有被计两次）。

最后两条不是"忽略"，是"已经在 `time_s` 里了，再读一次就是重复计费"，登记理由写在
`EVALUATOR_ONLY_FIELDS` 的注释里。

---

## 9. GTSP 解码契约

`decode_gtsp(problem, policy, seed=0, start=0)`：

1. 起始候选必须真实存在（否则 `InfeasibleInstanceError`）；
2. 每步的可用集合 = `未访问 ∧ 与当前候选的转移可行`；
   `start` 所属 cluster 的**全部**兄弟候选在第一步就被屏蔽；
3. 选中候选后屏蔽其整个 cluster；
4. 全部 cluster 服务完毕即结束，**不追加任何节点**；
5. 无可用候选 → `InfeasibleInstanceError`，消息里列出未服务的 cluster；
6. `argmax` 落在被屏蔽节点上（不可能，除非掩码被破坏）→ 抛错而不是返回部分序列。

拒绝静默回退：**没有任何分支会退化成"普通 TSP 顺序"或"未约束顺序"**。

实现上只复用原 encoder + pointer：`OrderingPolicy.encode()` 与 `step_logits()` 是从原
`_decode` 拆出来的两段（数学完全不变），GTSP 解码器只替换掩码构造。`nan`/`-inf`
的处理与原实现一致（`logits.masked_fill(~mask, -inf)` + `tanh` 裁剪）。

---

## 10. 已有测试的改动（逐条说明理由）

**只改了一个文件的一个常量表：`tests/test_archive_replay.py::_FROZEN`。**

| 图 | 字段 | 旧锚 | 新锚 | 是否变化 |
|---|---|---:|---:|---|
| val/179-20260811 | routes / dirt_px / covered_px | 8 / 1188719 / 1180039 | 同 | 不变 |
| val/179-20260811 | action_points | 5 | 6 | **变** |
| test/050-20260604 | 全部四字段 | 1 / 1 / 6225918 / 6213047 | 同 | 不变 |
| val/001-20260526 | routes / dirt_px / covered_px | 21 / 2549782 / 2510755 | 同 | 不变 |
| val/001-20260526 | action_points | 19 | 2 | **变** |

理由：排序改用真实端点后目标顺序变化，因此跨目标扫掠吸收的结果变化；
`action_points` 是吸收的直接产物（被吸收的 route 会清空几何，不再产生动作点）。
**coverage / routes / dirt_px 三个字段逐字节不变**，"决策层产生覆盖"这一锚点本意
（split 后 coverage 由决策层而非表示层产生）依然被钉住。

我在文件里写明了这一点，并注明如果不一致的是 coverage 而不是 action_points，
就必须改说明而不是改数字。

除此之外：

- `tests/test_execution_cost.py`、`test_decision_arbitration.py`、`test_contract_golden.py`
  等全部 258 个原有测试**未改一行**，全绿（见第 12 节）。
- 特别说明：`test_contract_golden.py` 逐字段比对 12 张 fixture 的表示层几何，
  **未改动、全过** —— 这确认了表示层零改动。

---

## 11. 硬约束核对

| 约束 | 状态 | 证据 |
|---|---|---|
| 不 import `rrnco` / `rl4co` / `tensordict` | 通过 | 源码无引用；`test_gtsp_decoder::test_no_training_package_is_importable` 断言三者均不可导入 |
| checkpoint 不变 | 通过 | SHA256 = `0775f27a...1fcff1cd3`，改动前后一致，测试断言 |
| 不改 `utils/` 候选生成 | 通过 | `git status` 显示 `utils/` 无改动；`test_contract_golden.py` 12/12 通过 |
| 不删 `results/` 任何东西 | 通过 | 只新增 `results/ordering_representation/` |
| 新实验独立 run id | 通过 | `results/ordering_representation/` 下两个独立 run：`final`（现口径）与 `20261209-221914`（早期中间产物，列名/候选计数口径旧，已被 `final` 取代；保留仅为不删既有产物） |
| 不把 GT 输入模型 | 通过 | 规划路径只接 mask；GT / allowed_region 未被任何新代码读取 |
| 不改已有测试断言 | **一处** | 仅 `test_archive_replay._FROZEN`，理由见第 10 节 |

---

## 12. 测试结果

```
./.conda/bin/python -m pytest tests -q
376 passed, 6 skipped in 1120.43s (0:18:40)
```

- 原有：258 passed / 6 skipped；
- 新增：`test_input_representation.py` 81 个、`test_gtsp_decoder.py` 37 个，
  合计 118 个新用例（376 − 258）；
- 6 个 skipped 均为数据集/checkpoint 缺失时的保护跳转，与本次改动无关。

任务书第六节 18 项覆盖对照：

| 项 | 用例位置 |
|---|---|
| entry 由首个 sweep 点算、exit 由末个 sweep 点算 | `TestTerminalPoses::test_entry_and_exit_come_from_the_polyline_not_the_bbox` |
| Phi 由 exit→entry 算，非中心到中心 | `TestTransitionMatrices::test_phi_uses_the_entry_point_not_the_entry_heading` |
| D/T 非对称（构造必然非对称例子） | `test_distance_and_time_are_asymmetric`、`test_time_is_the_documented_pricing...` |
| DeltaHeading 与 Phi 分离 | `test_bearing_and_heading_change_are_separate_and_different` |
| 局部清洁只计一次 | `TestLocalCleaningIsBilledOnce`（两个用例） |
| 每 cluster 恰好一个 | `TestClusterConstrainedDecoding::test_exactly_one_candidate_per_cluster` |
| 不重复 / 不遗漏 | `test_no_candidate_repeats_and_none_is_missed` / `test_no_cluster_is_missed` |
| 不选无效 / 不选不可行转移 | `test_no_infeasible_transition_is_used`、`test_masked_choice_is_never_emitted` |
| 开放路径无虚假返程 | `TestOpenPath`（4 个用例，两文件各一组） |
| 动态候选数 | `TestDynamicSizes`（per_cluster 1/2/3/7，clusters 1/2/3/9） |
| 468 张量映射仍正确 | `TestCheckpointInvariants::test_tensor_mapping_still_has_468_entries` |
| 输入敏感性 | `TestInputSensitivity`（两文件各一组，含"改 T 顺序变 / 改 coords 顺序变 / 改 internal 顺序不变"） |
| 端点朝向由相邻点算 | `test_heading_is_measured_from_adjacent_points` |
| 单点目标无朝向 | `test_single_point_route_has_no_heading_not_zero` |
| 重复点不吞朝向 | `test_duplicate_points_do_not_erase_the_heading` |
| 时间=行程+转向+接触切换 | `test_time_is_the_documented_pricing_of_distance_and_turn` |
| 小角度不计转向 | `test_small_heading_change_is_not_billed_as_a_turn` |
| 距离标注为下界 | `test_distance_is_labelled_a_lower_bound` |
| 序列化往返（JSON/NPZ） | `test_json_roundtrip_*`、`test_npz_roundtrip_*` |
| padding + valid mask | `test_padding_roundtrip_keeps_the_instance`、`test_different_candidate_counts_share_one_pad_width` |
| 候选 ID 唯一性 | `test_duplicate_candidate_ids_are_rejected` |
| T 真的被编码器读到（喂 T / 喂 D 顺序不同） | `TestAblationStructural::test_feeding_time_changes_the_tour_on_a_real_mask` |
| T 不是 D 的可逆重标度（转向项必须存在） | `test_time_matrix_carries_a_turn_term_distance_cannot_express` / `test_without_turns_time_is_an_affine_rescaling_of_distance` |

---

## 13. 未完成 / 局限（不粉饰）

1. **训练时 T 从未进入模型前向计算。** 本次没有训练。推理时 T 被放进"代价矩阵"
   槽位并被编码器读取（这就是第 1.1 节实测：喂 T 与喂 D 六图顺序全不同），
   但权重里没有任何时长参数，训练目标里也没有时长项。要让 T 真正参与**学习**只能
   重训，本次明确不做。所有"模型学会了时间代价"的表述都是错的。
2. **候选级 GTSP 的目标函数与评价器不一致。** 解码器只吃转移矩阵（模型结构决定），
   而评价器把候选自身清洁时间也算进去。过覆盖闸之后它不再选低覆盖候选（覆盖率
   21/21 满足"选中即该 cluster 最优"），但仍偏向转移便宜的成员，导致内部清洁时间
   偏高：转移 122.58 s < 目标级 161–202 s，内部清洁 2037.83 s > 1948.71 s，
   总时间 2160.41 s vs 2109.83–2151.07 s。要让两者一致，需要把
   `internal_time_s` 做成每个 cluster 的**选择代价**（而不是转移代价）——这在
   集束式解码器里没有天然位置，属于需要新方法/新训练的工作，本次未做。
3. **真实坐标分支是外推。** 编码器的方向特征分支训练时只见单位圆，本次喂毫米
   标准化后的真实布局，没有性能保证。第 1.3 节的数字只说明"输入语义修正后，
   在同一把尺子下差距从 +1.95% 收到 +0.29%"，不说明模型学会了空间推理。
4. **greedy+2opt 合计仍略优。** 修正后学习臂在 2/6 图上反超（val/018 −0.20%、
   val/185 −0.34%），但合计仍高 0.29%。这是实测，不做修饰。
5. **距离是几何下界**，没有目标间避障路径规划；跨盆体的可达性、机械臂运动学约束
   都不在 PRISM 内（属 Coppeliasim_VLA）。
6. **转向按 30° 阈值二值化**，与表示层同口径。冻结成本模型没有角度项，所以"转 35°
   与转 175° 同价"。这是既有成本模型的属性，本次没有改它（改了会动所有历史数字）。
7. **六图样本**。三方对比只在指定的 6 张 val 图上做，不构成统计结论；没有区间估计。
8. **`standardize_coords` 是未训练的固定变换**（见第 3 节末），必须在论文里如实写。

---

## 14. 怎么复现

```bash
cd /070054
# 全量测试
PRISM/.conda/bin/python -m pytest PRISM/tests -q

# 第一阶段：六图三方对比（约 10 分钟）
# 候选级臂需要过覆盖闸，闸的判据来自仲裁器；直接调用即可。
PRISM/.conda/bin/python -m PRISM.system.ordering_corpus --run-id myrun
# 产物：PRISM/results/ordering_representation/myrun/{per_image.csv,per_arm.csv,summary.json,provenance.json}
```

`provenance.json` 记录：PRISM commit + dirty 标志、checkpoint 路径与 sha256、
六张输入 mask 的逐文件 sha256、settings 全量快照、各臂合计。

第二阶段解码示例。注意 `gate_by_region` 必须传，否则解码器会在未过覆盖闸的
池里选低覆盖候选；闸的存活集由 `_coverage_gate_by_region` 从仲裁器读出，
不要另写一份判据：

```python
from PRISM.system.ordering_ablation import _coverage_gate_by_region
from PRISM.system.decision_problem import build_decision_problem
from PRISM.system.gtsp_decoder import decode_gtsp
from PRISM.system.ordering_policy import OrderingPolicy
from PRISM.system.cost import default_execution_model
from PRISM.utils.planner import action_routes_for_mask

model = default_execution_model(settings)
routes = action_routes_for_mask(mask, settings)
gate = _coverage_gate_by_region(routes, settings, decision)
problem = build_decision_problem(routes, model, gate_by_region=gate)
policy = OrderingPolicy.from_checkpoint("checkpoints/ATSP/epoch_199.ckpt")
sequence = decode_gtsp(problem, policy)          # 候选索引序列
assert problem.sequence_is_valid(sequence)[0]
print(problem.total_time_s(sequence))
```

---

## 15. 任务书 14 项要求对照

任务书要求报告回答的 14 项，逐条给出位置：

| # | 要求 | 本报告位置 |
|---:|---|---|
| 1 | T 是否真的进入模型前向计算 | 1.1（训练时没有；推理时进入代价矩阵槽位，并给出实测代价） |
| 2 | 圆周伪坐标是否删除 | 3（正常路径已删，仅复现臂保留） |
| 3 | entry/exit 位姿如何提取 | 4 |
| 4 | D 重建方式、是否标注下界 | 5（`straight_line_geometric_lower_bound`） |
| 5 | T 重建是否含内部清洁时间 | 5、6（转移只含行程+转向+接触切换） |
| 6 | Phi 与 DeltaHeading 是否分离 | 5（分开保存，各有测试） |
| 7 | 开放路径与闭环如何区分 | 7 |
| 8 | 实验 A 六图三方对比（总成本/转移成本/路线长度/合法性） | 1.3（逐图表格 + 合计 + 合法性） |
| 9 | GTSP 候选级结构 | 1.4、2（`DecisionProblem`） |
| 10 | 解码掩码规则与失败行为 | 9（每 cluster 一个、不可行转移屏蔽、无法完成时抛错） |
| 11 | 测试结果 | 12（376 passed / 6 skipped + 18 项对照） |
| 12 | 硬约束核对（import、checkpoint、utils、results、GT） | 11 |
| 13 | 已有测试断言改动及理由 | 10（仅 `_FROZEN`，三个字段不变、仅 `action_points` 变） |
| 14 | 未完成项与局限 | 13（8 条，含候选级目标函数不一致这一结构性问题） |

---

## 16. 术语与口径提醒

- **"转移成本"** = `time_s` 的 gap 部分（行程 + 转向 + 接触切换）。不含任何目标自身清洁。
- **"总成本"** = 清洁（每个目标一次）+ 转移（每个 gap 一次）+ 可选的 depot 腿。
- **"路线长度"** = `execution_length_px`，Σ 选中候选的 `length`（候选自己的执行行程）。
  同一批候选下三臂必然相同（419088.76 px），因为它不随顺序变化。
- **"合法性"** = 每 cluster 恰好一个候选、无重复、每条用到的边 `transition_feasible`。
- **`distance_kind`** 一律是 `straight_line_geometric_lower_bound`。
