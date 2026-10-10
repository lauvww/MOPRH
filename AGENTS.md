# AGENTS.md — PRISM

本文件作用域：`/070054/PRISM` 及其全部子目录。

## 项目定位

PRISM = **Primitive Representation and Intelligent Selection for Manipulation**（面向机器人操作的原语表示与智能选择框架）。

PRISM 是一个**自包含**的清洁机器人轨迹规划算法仓库，是硕士学位论文中路径规划研究的独立载体。它的职责边界只有一段：

```
一张最终二值 mask + 工具标定  →  多候选轨迹生成  →  覆盖约束下的统一成本选择  →  可执行运动原语 + 审计
```

核心叙事是四层，不是 route 级别：**task representation → primitive → selection → execution**。

## 硬约束（不可违反）

1. **PRISM 绝不 import 或引用 Ground_SAM 任何代码或运行时数据。** 只允许依赖 `numpy / opencv-contrib-python / scikit-image / PyYAML / Pillow`（见 `requirements.txt`；scikit-image 是骨架后端必需项）。校验：在 `sys.path` 不含 Ground_SAM 仓根时 `import PRISM.utils.export` 必须成功。
2. **算法包 `utils/` 内部一律相对 import**（`from .workspace import ...`），对外命名空间是 `PRISM.utils`。
3. PRISM **不做**：检测/分割模型、训练、mask 评估口径、`draft ∩ allowed_region` 相交。这些属于 Ground_SAM 或上层任务规划。机械臂、盆体几何、像素→机器人坐标转换与 CoppeliaSim 仿真接入不在本仓，由下游 Coppeliasim_VLA 承担；PRISM 只交付路线与统一动作表示，两边只交换数据（路线 dict / 执行日志 / 残留 mask）。PRISM 的 `system/` 可含 2D 几何去污模型（像素足迹扣除），仅用于 CoppeliaSim 接入前的闭环机制原型，不作为正式实验结果。
4. **运行时契约**：真实工作条件下 PRISM 的规划输入只有最终 mask + 工具标定，规划器从不知道原始 draft、allowed_region 及路由原因。这是接口契约，不是开发期禁令：开发期审计与离线评价（GT 覆盖率、外溢、最终残留、验收统计）允许查看和使用上游信息，但必须以只读数据副本进入（`data/` 下独立目录，provenance 记逐文件 sha256），用途仅限审计与指标复算，不得进入规划路径——选择算法永远只认输入 mask 的几何。

## 三条工程纪律（防止把 Ground_SAM 的病带过来）

1. **只有一个 runner。** 入口永远是 `main.py`（`run` / `compare` 两个 mode）。新增 baseline = 新增一份 `config/config-<id>-*.yaml`，或 compare 时多传一个 id。**不新增脚本、不建实验目录、不复制 runner。**
2. **实验即数据，差异只能是 settings 覆盖。** 每个 baseline 一份配置，`extends: base.yaml`，只写与默认不同的 `settings` 键（dataset 层覆盖如 `path`/`splits` 同理，须在配置注释与 provenance 留痕）。**禁止为某个 baseline 在算法里写 `if/else` 分支或规则路由**（例如 `if area > threshold: spiral`）。无法用配置表达的 baseline，只能通过两种方式实现并登记：给算法加一个 `ActionPointSettings` 旋钮（默认值保持旧行为），或在 `system/baselines/` 实现为外部基线适配器。登记簿见 `docs/baselines.md`，不在此文件展开。
3. **程序只计算、只落数字，不产判决。** 程序不输出 go/no-go、不盖 pass/fail/WARN。一次 run 是否算数由分析者（agent/人）读产物决定。跑不动的输入直接报错（路径不存在、配置解析失败、哈希不符）——这是错误，不是判决。`compare` 出点估计、配对差值与按独立场景分组重采样的区间估计，不盖戳。
   - 注意区分：`selection` 里的**覆盖硬闸**是算法的一部分（方法机制），不是 run 级判决，保留。
   - 同类区分：验收通过率、错误完成率等计划 6.1 指标是**按预注册阈值计算的指标列**（数字），不是 run 级判决，允许落盘；解释权在分析者。

## 目录结构

```
config/          声明层（git 跟踪，唯一事实来源）
  base.yaml                 共享默认 settings + dataset
  config-Exx-*.yaml         一个 baseline 一份自包含配置
data/            重资产层（不进 git）；输入 mask 副本，data/mask_<上游实验名>/；
                 允许清洁区域只读副本 data/allowed_region_<来源>/（X4 输入与
                 评价层外溢口径用，不进规划路径）；离线审计产物（如
                 scene_groups.json 场景分组）随数据集落盘、自带 provenance
                 （方法/阈值/来源 sha256），仅用于评价与统计
utils/           算法包（十模块，单向依赖，PRISM.utils.*）
runtime/         薄编排层：config_loader / runner / compare（不含规划逻辑）
system/          执行系统层（计划书 2.1-2.3）：统一动作表示与展开、冻结执行
                 成本模型消费、2D 去污模型（闭环机制原型）、状态账本、反馈
                 修正、独立评价器、外部基线适配（I4/X1-X4 在此实现，utils/
                 零改动）。只 import PRISM.utils，反向不依赖；不含规划逻辑副本。
                 机械臂/盆面几何/CoppeliaSim 接入在外层 Coppeliasim_VLA
main.py          唯一入口：run | compare
results/<exp>/runs/<run_id>/   记录层，4 产物（不进 git）
  config.yaml  provenance.json  per_image.csv  summary.json
logs/            运行日志（不进 git）
tests/           契约黄金基线 + 单元测试
docs/            方法章素材、口径说明（论文正文留 Ground_SAM/docx）
```

顶层五类：声明 `config/`、数据 `data/`、代码 `utils/`+`runtime/`+`system/`、产物 `results/`、日志 `logs/`。

## 算法包十模块（单向依赖，无环）

```
settings → workspace → skeleton → candidates/consolidation → selection → planner → export
primitives 被 candidates/selection/planner 共用（export 不 import primitives，只读 route dict）；weights（成本权重值类型）是叶子模块，被 settings/selection 共同 import；contracts 只被 export 调
```

| 模块 | 职责 |
|---|---|
| `settings` | 配置解析 → `ActionPointSettings`；唯一配置入口 |
| `contracts` | `normalize_action_points_xy` 导出硬校验；唯一边界守卫 |
| `workspace` | 足迹/覆盖/折线/bbox helper；唯一实现 |
| `primitives` | primitive schema + `globalize_primitive_geometry`；坐标帧唯一出口 |
| `skeleton` | 骨架提取/行走/采样/投影/吸附 |
| `consolidation` | 工具尺度清理/按 mask 切分/safe mask/段合并 |
| `candidates` | 三族候选：contour / lawnmower / spiral |
| `selection` | 归一化成本 + 覆盖硬闸 + 确定性选择 |
| `planner` | 目标循环 + 单目标规划（内部三 seam：规划上下文 / 候选仲裁 / 记账与重组） |
| `export` | VLA 几何组装（instances / bbox_from_mask_xyxy / action_points_xy / 原语 / 审计），返回 dict 不写盘 |

## 复现锚点

- 黄金基线：`tests/fixtures/golden_00c1387/`（源自 Ground_SAM commit `00c1387`，12 张代表性 mask 的 instances 几何）。任何算法改动后 `tests/test_contract_golden.py` 必须仍 12/12 逐字段相等，除非是**故意**的行为变更——那时必须显式重生成 fixture 并说明差异。
- 每个 run 的 `provenance.json` 记录 PRISM commit + 输入逐文件 sha256 + 产物 sha256 + settings 全量快照，实验可回溯不靠人记。

## 与 Ground_SAM 的接口

Ground_SAM 做完 `draft ∩ allowed_region` 得到最终 mask → 调 `PRISM.utils.export`（返回内存 dict：instances/bbox/action_points/原语/审计）→ Ground_SAM 把 dict 填进自己的生产 VLA JSON、补上游审计字段、落盘。PRISM 只交几何、不碰磁盘、运行时不知道上游。开发期审计与离线评价例外：允许以只读副本形式引入上游产物（最终 mask、人工 GT、由 allowed_region 派生的评价区域），provenance 记逐文件 sha256，用途仅限审计与指标复算，不进规划路径。

与 Coppeliasim_VLA 的接口：PRISM 输出路线 dict → Coppeliasim_VLA 做盆面映射、机械臂执行与 CoppeliaSim 仿真 → 回传执行日志与残留 mask → PRISM 的 `system/` 层按残留规划后续动作。两边只交换数据，PRISM 不含仿真与机械臂代码。

## 产物口径定义（reader 必读）

- `per_image.csv` 的 `coverage` = runner 用 `planned_sweep_segments` **独立复算**的「工具足迹 ∩ 脏污」并集比例。它与 planner 内部自报的 `route_covered_target_area_pixels` **不是同一个数**：物理足迹会扫到邻近目标，复算值 ≥ 自报值。两个口径回答不同问题，不可直接互比；A/B 两侧用同一复算口径，差值表内部一致。
- `route_internal_breaks` = 每条 route 的导出运动被切成几段后少 1 的总和，即「同一 route 内连续运动被打断的次数」，**不是**目标之间的工具抬起移动次数。
- `execution_length_px` 累加 `planned_path_length_px`（选中轨迹的完整执行行程：清扫 + 返程 + 段间转移）。

## 评估口径

PRISM 报告覆盖率、动作点数、执行长度、重定位次数、候选选择分布等**度量**，不定义业务容差、不做 pass/fail。覆盖率是“工具足迹 ∩ 脏污”的比例，是度量不是达标线。开发期可用只读 GT 副本做离线几何评价（GT 覆盖率、外溢、最终残留比例，计划 6.3），与生产运行口径分开记录、不相混。
