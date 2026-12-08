# ARC-AGI-3 金牌区研发计划 v6

**制定日期**: 2026-09-07  
**阶段**: 仅规划。本文件是当前唯一 North Star 文档；不上传 Kaggle、不正式提交、不启动大规模 GPU 训练。  
**权威来源优先级**: Kaggle 官方规则/Overview > ARC Prize 官方文档与技术报告 > Kaggle API 实测 > Discussion/社区榜 > 本地历史计划。不确定处一律标 **UNVERIFIED**，禁止猜测当事实。  
**前置文档**: `duck-gold/PLAN_GOLD_MEDAL_2026_V5.md`（2026-08-07，部分过时）、`duck-gold/EXPERIMENTS.md`、`duck-gold/RUNBOOK.md`

---

## 0. 执行摘要：必须先改掉的错误目标

### 0.1 North Star（不可降低）

最终 **Private Leaderboard 尽可能高分并进入稳定金牌区**，同时满足：

1. 极高的未见任务 / 未见机制泛化
2. 极低过拟合与 Public→Private 坍塌风险
3. 高 RHAE / 高 Action 效率
4. 完整满血实现与稳定运行

**不允许**把 Public LB 短期分数、公开 25 局分数、训练集分数、单次验证、旧分数 1.00、或“保底回退”当成最终目标。

### 0.2 2026-09-07 必须立即校正的事实

| 项目 | 2026-08-07 v5 认知 | 2026-09-07 实测 / 官方 | 决策含义 |
| --- | --- | --- | --- |
| 金牌分数门槛 | ≈1.54，目标 1.60+ | **1.60 已过时**。当前 Public #1=**7.63**，#11 Tufa=**4.71** | 1.60 连稳定金牌都不够 |
| 金牌名次门槛 | 未更新 | Kaggle Featured、1000+ 队：Gold = **Top 10 + 0.2%**。2846 队 ≈ **前 16 名** | 必须进入约 top-16，不是 top-10% |
| 当前金牌线（Public 代理） | 1.54 | 约 **4.3+**（#16≈4.33，#20=4.24） | 作战目标改为 **Private ≥5.0，冲刺 6.5–7.5+** |
| 我方位置 | rank 410 / 1957，最佳 1.00 | **rank 927 / 2846**，最佳仍是 07-22 的 **1.00**，此后无有效提交 | 相对退步一个月 |
| 队伍规模 | 1957 | **2846 队 / 3075 人 / 13624 报名 / 30799 次提交** | 每周不涨分 = 掉名 |
| Milestone 2 | 距 54 天 | **2026-09-30，距今 23 天** | M2 奖金是可选窗口，不能牺牲 Private 泛化去刷公开快照 |
| GPU | 周六重置 | 用户确认周额度已耗尽 | 本阶段 CPU / 研究 / 架构先行 |

Kaggle API 2026-09-07 实测 Public 前排：

```
7.63  Daniel Franzen
7.51  mostik.ai
6.43  Third Intelligence
5.49  jinbo wang1
5.43  Fususu
5.05  Youssef Nader @ Aurelic
4.99  Lord Han Solo
4.90  Kyutai
4.84  Son Pham & Mark Barney
4.74  Shuhan Yang
4.71  Tufa Labs
```

我方历史最佳 hidden Public 分：`1.00`（v7 S8，2026-07-22）。最近一次提交 2026-07-28 = `0.74`。今日剩余提交 1 次，**本阶段不使用**。

### 0.3 一句话战略

这场比赛评的不是“更强的语言模型”，而是一个系统在**完全陌生交互环境**里，用最少高价值 Action 完成：观察 → 主动获取信息 → 形成并证伪机制假设 → 建立可执行世界模型 → 发现目标过程 → 规划执行。  
社区无限算力榜已被 **Executable World Model + Retrodict + 模型内规划** 屠榜（Tycho 100%、Retrodict 99.9%，均为 Public Demo 自报）。Kaggle 隐藏集上同一范式被 9h / 断网 / 单卡严重压缩。  
我方已有 Duck 血统 + P/W/G 层代码，但 **从未在隐藏集上证明 fullstack 有效**；v20/R1 因 token 爆炸公开仅 0.31/0.135。v5 把杠杆押在“给 27B 更多顾问工具”上，这被后续实验部分证伪。v6 路线改为：

> **认证世界模型驾驶已知区域，LLM 只负责未知机制与目标发现；探索按信息增益计费；一切以 mechanism-held-out 泛化门控，而不是公开集调参。**

---

## 1. 官方规则、评测与环境（已交叉核验）

检索日期：2026-09-07。来源：Kaggle Overview/Rules、Kaggle API、`docs.arcprize.org`、`arcprize.org`。

### 1.1 比赛身份与时间线

- 名称：ARC Prize 2026 - ARC-AGI-3（Featured Code Competition）
- 主办：ARC Prize Foundation
- 开始：2026-03-25
- Milestone 1：2026-06-30（已结束；官方博客确认 Tufa Duck 第 1、Reki 第 2、forge 第 3）
- **Milestone 2：2026-09-30 23:59 UTC**（需按期公开开源 notebook 才有奖金资格）
- 报名/组队截止：2026-10-26
- **终交：2026-11-02 23:59 UTC**
- 论文赛道：2026-11-08
- 公布：2026-12-04
- 另有并行赛：ARC-AGI-2、Paper Track

### 1.2 奖金（以 Kaggle Rules 为准）

Kaggle Rules 绑定条款：

- Final LB：1st $40k / 2nd $15k / 3rd $10k / 4th $5k / 5th $5k
- Milestone 1/2 各：$25k / $7.5k / $5k
- Grand Prize：若有队伍达到 100%，额外 $700k 分给达到 100% 的 Top 5

**不一致项**：`arcprize.org/competitions/2026/arc-agi-3` 将 Milestone 写成 $25k / $10k / $2.5k。以 **Kaggle Rules** 为法律文本。ARC Prize 页部分措辞仍像赛前（“硬件限制将公布”），该页部分内容过时。

获奖必须开源。ARC Prize 精神要求 **拿到 private 分之前** 开源自有代码（CC0 / MIT-0 等极宽松许可）；Kaggle 获奖许可为 **CC-BY 4.0**，且须满足 OSI Open Source AI checklist（系统/模型/权重）。第三方依赖至少要允许公开分享。

### 1.3 提交、团队、运行环境

| 项 | 已核验值 | 来源 |
| --- | --- | --- |
| 提交方式 | Notebook only；`submission.parquet` 自动生成 | Kaggle Overview + 官方 Starter |
| 每日提交 | **1 次/天** | Kaggle Rules + API `submission-limits` |
| 终选 | **2 个** | Kaggle Rules |
| 历史上限曾误设为 5 | 官方帖 705405 已纠正；期间提交被处理过 | Discussion 官方帖 |
| 团队 | 最多 **8** 人；禁止多账号；禁止队外私享代码 | Kaggle Rules |
| 运行时 | CPU/GPU Notebook **≤ 9 小时** | Kaggle Overview |
| Internet | **评测期断网**；RTX 会话强制断网 | Overview |
| 外部数据 | 免费、对全体同等可获得的公开数据/预训练模型允许 | Overview + Rules 2.6 |
| 加速器 | `cpu` / T4×2 / P100 / **RTX 6000 (`g4-standard-48`)** | Overview + docs.arcprize.org/arc-prize-2026 |
| RTX 限制 | 仅本比赛可用；挪作他用可导致封号 | Overview |
| Python | 官方 Starter：**3.12**（`arc-agi` 要求） | docs |
| 两阶段运行 | Save & Run All 验证执行 → Submit 后对 **hidden game set** 重跑计分 | docs.arcprize.org/arc-prize-2026 |

我方 RUNBOOK 内部软截止 8h15m / 29700s 仍应保留。GPU 类型必须在上传后立即确认 RTX PRO 6000 / compute 12.0，不匹配立即停。

### 1.4 评测：RHAE

官方方法论：https://docs.arcprize.org/methodology

1. **Action 定义**：改变环境状态的提交才计 Action。推理、工具调用、重试 **不计**。
2. **Human baseline**：每关多名**首玩**人类，取 **upper median**（动作最少方向）。偶数人取两个中位数里偏上者。官方当前页未写死“10 人”；v5 写“10 名”视为 **UNVERIFIED**。
3. **单关分数**：`level_score = (human_actions / ai_actions)^2`
4. **单关上限**：方法论为 **1.15×**。Kaggle Overview 则写“总分 cap 100%”。两者不一致。实现与内部评估以 **methodology 的 1.15 + 关权重封顶** 为准，同时接受 Kaggle 展示分可能按百分数呈现。
5. **单局聚合**：按 **1-index 关号加权**。未通关终关则最大分被完成关权重封顶。例：5 关只过前 4，上限 10/15=66.7%。
6. **总分**：所有 game score 的平均，0–100%。
7. **Kaggle 展示**：当前 LB 为 7.63 这种小数，语义上等价于百分数的 RHAE 均值（7.63%），与我方历史 1.00 同一量纲。

**v5 所称“超过 5× 人类基线该关 0 分”**：2026-09-07 官方 methodology **未出现**。标 **UNVERIFIED**，不得写入正式评分器，除非后续官方文本确认。平方项本身已极严厉地惩罚无效探索。

**覆盖率是一阶项**：1.15 cap 意味着“比人类再快”收益很小；**多过关、尤其后关** 才是分数主体。未完成 = 该关 0，并压低整局上限。

### 1.5 交互环境

官方确认：

- 网格最大 **64×64**，细胞值 **0–15**，原点左上，`(x,y)`
- 状态：`NOT_PLAYED` / `NOT_FINISHED` / `WIN` / `GAME_OVER`
- Action：`RESET` + `ACTION1–7`
  - 1–4 语义映射为上/下/左/右
  - 5 为交互/选择/旋转等
  - **6 需要 x,y ∈ [0,63]**，**不提供可点坐标**
  - 7 为 undo
- 每帧返回 `available_actions`；只允许当前可用子集
- `GAME_OVER` 后只有 `RESET` 合法，其他返回 400

**Competition Mode（Kaggle 强制）**（`docs.arcprize.org/toolkit/competition_mode`）：

- 只能对每个 environment **`make()` 一次**
- 只允许 **Level Reset**，Game Reset 被降为 Level Reset
- 只能开一张 Scorecard
- 不能读取进行中 scorecard
- 即使不玩某局，该局仍计入总分（0 分）

这直接否决“多 pass / 重开整局取 max(runs)”作为 Kaggle 隐藏集策略。v6 EXPERIMENTS 已记录此校正。本地 TAAF 多 pass **不能**外推到 hidden。

### 1.6 公开 / 隐藏任务

- 本地 `E:\Kaggle\arc-prize-2026-arc-agi-3\environment_files` **确认 25 个公开游戏**完整源码。
- Kaggle 正式分来自 **hidden game set**（Starter 文档）。
- 官方技术报告立场：Public set **不是** AGI 进度的有效度量；可被特化到 100%。
- 2026-03 技术报告：人类 100%，当时 frontier AI 在私有集 **<1%**。2026-09 Public LB 已到 7.63，说明隐藏集可被部分攻克，但仍远低于人类。
- v5 所称“135 = 25 公开 + 55 半私有 + 55 全私有”：社区与旧调研常用，**今日官方页未再次给出精确拆分**。内部继续按“25 公开可本地实例化 + 隐藏集不可本地实例化”设计。隐藏引擎不可下载是已知约束（离线搜隐藏引擎 = 死路）。

### 1.7 作弊 / 泄漏 / 合规红线

已核验：

- 禁止多账号、队外私享、对验证/测试手标
- 外部数据必须对全体合理可及
- 评测断网，禁止 GPT/Claude API
- 获奖须可复现开源

社区/官方补充（非 Rules 正文，但必须遵守）：

- Greg Kamradt：**按“哪局表现好”事后切换模型/策略 = 注入人类信息，成绩无效**
- 讨论 705405：有人曾用公开游戏 `.py` 源码；官方随后做了混淆，**未追溯取消这些分**。我方 **禁止**任何公开源码特化、game_id 硬编码、坐标/颜色规则硬编码
- 讨论 739186：mostik.ai 被质疑超过 8 人队限。我方保持 ≤8，不碰擦边

### 1.8 ARC-AGI-3 官方四能力（架构必须对齐）

来源：`arcprize.org/competitions/2026/arc-agi-3`

1. **Exploration**：信息不会被动给齐，必须用 Action 去拿
2. **Modeling**：把观察变成可泛化世界模型，预测未来状态
3. **Goal-setting**：无说明书，自己发现“什么算赢”
4. **Planning and Execution**：从当前状态规划到目标，并在反馈下改道

这四条就是模块划分的第一性原理，不是“分类/模板匹配/记忆公开游戏”。

---

## 2. 当前格局、Discussion 与高分方案比较

### 2.1 Public→Private 才是主风险

Discussion `736578` / `732854` 及社区综合：

| 报告者 | 公开 25 局 | Hidden/LB | 倍数 |
| --- | --- | --- | --- |
| 我方历史配对 | 1.40–2.06 | 0.45–1.00 | 约 0.45–0.65× |
| Nick Pellegrin | 5.0–5.4 | 1.4–1.8 | ≈0.3× |
| 另有报告 | 6.8 local | 1.19 LB | ≈0.18× |
| mikelou1 | 2.8 | 2.4 | 较稳 |
| Fususu | — | 噪声带 0.8–1.8，1.5×–2× | 高方差 |
| 某 4.29 public scorecard | — | 0.22 hidden | 灾难性过拟合 |

**结论**：公开分 **不能**预测 hidden 分。v5 用“公开 25 局 ≥1.8 才提交”作为主门槛，现在必须降级为**基建健康度量**，主门槛改为 mechanism-held-out / 代理隐藏集 + 方差。

Milestone 奖金看的是当时 Public LB 快照（社区说法）。M2 冲奖金与 Private 金牌 **目标不完全重合**。默认优先 Private。

### 2.2 社区无限算力榜 vs Kaggle 约束榜

社区 Public Demo（自报，官方声明未独立验证）：

| 方案 | 自报分 | 核心 | 对 Kaggle 的可迁移点 | 缺陷 |
| --- | --- | --- | --- | --- |
| Tycho | 100% | 可执行 WM + 证伪 + actor 主动请求建模 | Retrodict + 给能力不给死循环 | 高成本；Kaggle 9h 不能照搬 |
| Retrodict | 99.9% | 先解释全部历史再花真 Action | **W 层认证门的源头** | 同上 |
| baseline1 / EWM | 99% | LLM 写 Python step_fn + 规划 | 双通道模型 | 需要强 coding agent |
| NOOA | 85.1% | CodeAct + 可复用 NumPy helpers + markdown memory | 可见记忆 | 持续学习权重有泄漏风险 |
| OPINE-World | 78.4% | 对象类型规则 + CEGIS + ontology error | 类型级规则、探索优先级 | 双 agent 贵 |
| DreamTeam | 38.1% / $18k | 六角色编排 | 证明多 agent 不是充分条件 | 贵且更弱 |
| occam | **57.6% / $0** | 纯符号：连通域 + 转移表 + 六策略 fallback | **P 层免费底座** | **8/25 公开局 0 分**；hidden 泛化未证明 |
| VISTA | 公开 100/100 且比人类少 56% 动作（研究页） | 极简 harness + 无损视觉记忆 | 记忆形态：原始细节可召回 | 研究设置 ≠ Kaggle 27B |

Kaggle 可运行高分谱系：

| 谱系 | 代表 | 已验证贡献 | 泛化风险 |
| --- | --- | --- | --- |
| Duck / TAAF | Tufa M1 冠军；现 LB 4.71 | REPL + 多模态 + 轻 harness；手写专用工具有害 | 27B 天花板；公开配方被大量 fork，分数已内卷 |
| Gemma-4-31B JSON policy | Reki M1 第 2、forge M1 第 3 | 看图出 JSON；反思记忆；可开关启发式 | forge 作者：**本地公开局不是可靠 LB 代理**；最高分 profile 关掉了额外机器 |
| StochasticGoose | 预览赛冠军，官方 Sample | 帧变化预测 + 去重 | 无 LLM，上限在目标过程型游戏 |
| 公开 notebook 投票榜 | Duck forks、Qwen3.8-27B | 工程可复现 | 多数是 7 月分数，已被 4–7 分区甩开 |

**真正贡献分数的不是模型品牌，而是：**

1. 能否把机制变成**可执行、可回放认证**的模型
2. 认证前少花 Action，认证后在模型里规划（零环境成本）
3. 目标过程发现
4. 吞吐：同样 9h 内有效决策次数
5. 不把公开游戏模板写进策略

### 2.3 Milestone 1 官方结论（必须吸收）

来源：Greg Kamradt，2026-07-06 官方博客

- Duck：模型写代码；手写工具反而有害；收益来自多模态与基座，不是专用工具
- Reki：VLM→JSON；小物体/稀有色点击启发 + dead-signature
- forge：同一骨架的配置框架；**关掉额外机器的 profile 反而最高**
- 共同教训：**极简胜过复杂编排**

这与我方铁律 1/6、VISTA、Tycho 消融（actor 请求建模 > 自动修复循环）一致。

---

## 3. 第一性原理：陌生任务里一个系统到底该怎么走

核心问题：系统完全没见过测试任务时，从第一帧 Observation 开始，如何用最少高价值 Action 完成任务？

### 3.1 闭环（必须完整，禁止砍核心）

```
Observation
  → State Representation / Hash / Objects
  → Uncertainty + Hypothesis Graph
  → Epistemic Action（信息增益实验）或 Goal Action
  → Transition Evidence
  → Retrodict / Certify / Revise
  → World Model（可执行）
  → Goal Hypothesis（过程，不是标签）
  → Planner（仅在认证覆盖区内）
  → Execution Monitor + Failure Diagnosis
  → Memory Compilation（机制/技能，不是轨迹堆）
  → Budget Manager
  → 下一 Action
```

模块关系：**闭环，不是管道**。Hypothesis、World Model、Planner、Memory 必须互相约束。任何一层单独“堆工具”而不进入闭环，都会重演 v20 的 token 膨胀。

### 3.2 每一步的决策标准

从第一帧开始，每个 Action 只允许属于三类之一，并显式记账：

1. **Epistemic Action**：最大作用是区分假设 / 揭示转移 / 降低目标不确定性
2. **Goal Action**：在已认证模型上，沿已发现目标过程前进
3. **Recovery Action**：监测到模型破裂、循环、GAME_OVER 后的受控回退

禁止第四类：无记账的随机走动。StochasticGoose / occam / Retrodict 的共同点是消灭第四类。

### 3.3 State 不能再等于 grid hash

A5 真实引擎 25 局已证伪：`grid hash` **不是**完整状态。同一画面在隐藏计时器、动画相位、生成阶段下，同动作结果不同。`known no-op` 声明 47 次中 38 次被违反。

v6 状态身份最低要求：

- grid + available_actions + level + 最近 N 个真实转移
- 可选：对象轨迹、分数/level-up 计数器、动画相位代理
- **禁止**再对“同一 grid = 同一状态”做自动禁手

`graph_exploration.py` 已用 last-5-actions 进入 hash（R12）。必须推广到 P 层转移表，否则 P 层会系统性说假话。

### 3.4 假设驱动，而不是搜索驱动

同时维护多个机制假设。每个假设记录：支持证据、反例、预测、验证 Action、失败条件、适用范围。  
更新方式优先：

- 硬约束：全历史 retrodict 逐帧匹配（禁止 likelihood hacking）
- 软排序：MDL / 最短程序作并列决胜
- 探测：假设分歧最大的 Action（EIG / BoxingGym / DPT 后验采样）

过早锁定单一 LLM 偏好 = 搜索爆炸或错误机制锁死。

### 3.5 Planner 选择不是默认 BFS

| 条件 | Planner |
| --- | --- |
| 转移已认证且目标状态可检验 | 模型内 BFS / A*（零环境成本） |
| 目标是过程（“先开门再推箱子”） | 分层 / 技能宏 |
| 模型部分认证（仅部分 action 类型） | 差分规划：只在已认证类型上搜 |
| 模型未认证 | 禁止规划器开车；只允许 epistemic 探测 |
| ACTION6 连续坐标 | 对象/显著性提案，禁止 64×64 穷举 |
| 随机性 / 隐藏计时器 | 信念规划或再探测，不用确定性 BFS |

“先学规则再规划”与“边探索边规划”的切换条件必须是 **认证覆盖率 + 目标置信度 + 剩余预算**，而不是步数阈值拍脑袋。

### 3.6 Memory 的正确形态

禁止把 trajectory dump 叫 memory。需要四层：

| 层 | 存什么 | 跨任务？ |
| --- | --- | --- |
| Episodic | 本局帧档案，按需无损召回（VISTA） | 否 |
| Semantic | 本局机制假设与证据 | 否（跨局只允许抽象算子，不允许游戏先验） |
| Procedural | 已认证 step_fn / 技能宏 | 仅当通过 retrodict |
| Meta | 失败模式类型（循环、无效应、目标不明） | 可以，必须游戏无关 |

跨局统计先验（CGIT）已实测有害。跨任务迁移只允许 **算子级**（“连通域”、“碰撞”、“计数”），不允许“这个颜色是墙”。

---

## 4. E:\Kaggle 资产审计

### 4.1 目录角色

| 路径 | 判断 | v6 角色 |
| --- | --- | --- |
| `duck-gold/` | 现役主工程；代码量大，fullstack 未在 hidden 证明 | 可复用基建与模块，**不自动等于最终架构** |
| `duck-gold/gold-baseline-dataset/stage/src/ARC3-Inference` | 权威运行树 | 实现落点 |
| `duck-gold/bundle` | 7 月冻结纯 Duck | 血统对照，不是终点 |
| `occam/` | MIT 纯符号，公开 57.6% | S 分支参考实现；**先代理评测再生杀** |
| `arc-prize-2026-arc-agi-3/environment_files` | 25 公开真实引擎 | 本地评测主资产 |
| `arc-prize-2026-arc-agi-3/code-gen-agent` | 历史死分支 | 不复活 |
| `.research/gemma_recipes` | Reki/forge/ko0kip notebook | Gemma 契约提取，不动主线直到门控 |
| `working/` | 几乎空 | 无生产价值 |
| `kernel_logs_v20/v24/r1` | 高价值失败证据 | 保留分析，可删 vLLM site-packages 缓存 |
| 大量 `notebook-v*` | 历史产物 | 保留元数据；重复构建物可清理 |

**旧代码投入量不是保留理由。** 若闭环证明当前 tool_agent 4000+ 行无法承载认证规划，允许推倒重写，只保留：TAAF/Duck 接口、preflight、submission parquet、环境适配。

### 4.2 已实现且仍然有价值

- P 层：对象分割/跟踪、转移表、frontier、对象 diff（顾问）
- W 层：`certify_model` / `run_backtest` / 转移表 step_fn
- M 层：`frame_archive` + `inspect_frame`
- E 层：turn token budget / tool round cap（v20 肥尾的药）
- V 层：host retrodict gate（修过空 history bug）
- L1 graph archive + last-N action hash
- 四阶段 preflight、递归 dataset 上传、GPU attestation
- 11 条铁律（测量支撑，不是信仰）

### 4.3 已证伪或高风险

1. prompt/行为层干预 < 纯 Duck（0.68/0.75 < 0.98）
2. 确定性引擎替代 LLM 决策（v6 auto-exec 0.57/0.74）
3. 基建旋钮乱拧（0.45）
4. CGIT 跨局先验（0.47）
5. Gemma-26B × 破损 fork（0.00 / 0.21）
6. 全 flag 开 = token 灾难（公开 0.31 / 0.135）
7. n-gram 投机解码在并发下炸引擎（v23）
8. `TOOL_STEPS=0` 无限工具轮
9. grid-keyed no-op 守卫
10. CLI 1.7.4.5 不传 `machine_shape` → 错 GPU
11. kaggle-cli 默认不递归上传 `src/`
12. 本地多 pass 不适用于 Competition Mode

### 4.4 当前真实瓶颈（不是“缺几个工具”）

按对 Private 分的阻塞程度：

1. **目标过程发现失败**（OpenWorld 墙；Opus 5 官方归因 orient）→ 零分局池
2. **认证模型不被用来开车** → 有 W 层却仍在环境里穷举
3. **状态哈希不完整** → 错误记忆、错误 no-op、错误规划
4. **探索无信息增益目标** → Action 平方惩罚
5. **token / 并发 / 超时** → 9h 内决策次数不够（Tufa 4.71 的隐形杠杆是吞吐）
6. **27B 能力天花板** → 只靠 prompt 加层无效；Gemma-4-31B 是未验证但证据更强的基座
7. **公开集调参幻觉** → 1.91 公开可以对应 0.98 hidden
8. **假设空间过窄且更新不可靠** → 锁死错误机制

### 4.5 可删候选（删除前必须确认无依赖）

暂不自动删除。确认无依赖后优先清：

- `kernel_logs_v20/vllm-site-packages/**`（巨大、可再装）
- 重复 `notebook-v*` 中与 dataset 重复的构建物
- 已废弃 scientist 线测试（EXPERIMENTS 已排除 14 个）
- `code-gen-agent` 若无引用

禁止删：`environment_files`、`EXPERIMENTS.md`、kernel logs 的 summary/transcript、preflight 审计、occam、公开游戏源码。

---

## 5. 跨领域研究：只迁移能加速“陌生环境即时学习”的思想

下列均按 Research Gate 筛选：理论能打瓶颈 → 有文献 → 符合 ARC-AGI-3 → 可能提升 OOD/Private → 成本可控 → 可 CPU 验证。

### 5.1 高优先级迁移（进入架构）

| 思想 | 来源 | 迁到哪 |
| --- | --- | --- |
| Retrodict / CEGIS：先解释历史再行动 | Retrodict, Tycho, WorldCoder, OPINE | W 认证门，硬约束 |
| 可执行程序世界模型 | Tycho arXiv:2607.28287, Twin arXiv:2608.14490, WorldCoder | W step_fn |
| 对象中心动力学 | AXIOM, OPINE, occam CC | P 对象 + 类型级规则 |
| Go-Explore：档案 / 先返回再探索 / 确定性回放 | Ecoffet et al. | P 转移表 + 模型内返回 |
| EIG / 假设分歧动作 | BoxingGym, Bayesian experimental design, DPT | G/探索器 |
| MDL 最短规则 | CompressARC, occam | 多模型并列决胜 |
| 无损记忆召回 | VISTA | frame_archive |
| 给能力不给流程 | Tycho 消融, Tufa 手写工具有害 | 禁止失配即自动修 |
| 重置-回放 BFS | Rudakov et al. arXiv:2512.24156；occam Replay BFS | S/规划，受 Competition Mode 限制：只能 Level Reset |
| Transductive 假设消除 | SYNTRA NeurIPS 2025 | 用下一观察消除程序假设 |

### 5.2 中优先级（CPU 原型后决定）

- DreamCoder 风格 library learning：只学习**算子**，不学习游戏
- EMPA：贝叶斯程序归纳 + 理论驱动探索
- AlphaGeometry2 SKEST：并行假设共享反例
- WorMI：测试时组合世界模型（跨域植入，需极谨慎防公开集污染）
- Active Inference / epistemic action
- Causal discovery 轻量版：干预 = Action6/5 探测

### 5.3 本阶段不做（Gate 未过）

- TTT / 在线微调 / LoRA（讨论 739047 有人开源 STaR；Kaggle 断网+额度+过拟合三重风险）
- DreamerV3 / JEPA 主线训练（无 GPU，OOD 证据不足）
- 多模型集成 / 多 agent MCTS（9h 单卡）
- 公开游戏源码特化、DSL 进化（holdout 过拟合史）
- 按局切换策略
- 依赖 baseline_actions
- 最短路径超过 1.15 cap 的过度优化

---

## 6. 候选创新方向与 Research Gate

评分：理论 / 证据 / ARC 契合 / OOD / 成本 / 可验证。只列建议进入下一阶段的。

### A. Mechanism Hypothesis Graph + Evidence-Bound Experience（主创新）

- 内容：假设是图节点，观察与 Action 是带证据的边；反例全局共享（SKEST）。
- 为何可能：直接打“锁死错误机制”和“探索无记账”。
- 证据：Tycho/Retrodict/SYNTRA/DPT。
- 风险：实现成又一套 prompt 工具则必输。必须 **host 侧图**，LLM 只读写节点。
- CPU 验证：用 3 个公开局 + 2 个 occam 失败局，看假设数、首次正确机制步数、无效 Action。

### B. Information-Gain Action Selection（主创新）

- 内容：当 ≥2 假设仍与历史一致，只执行预测分歧最大的 Action。
- 证据：BoxingGym、主动学习、实验设计。
- 关键：EIG **必须 host 计算**（ZendoWorld 教训：让 LLM 估信息增益不可靠）。
- 与 RHAE：这是把探索从“动作数”改成“每动作减少的假设熵”。

### C. Certified Model-Based Planning（主工程杠杆）

- 内容：认证覆盖区内，planner 出动作序列，LLM 不再逐步点菜。
- 这 **不违反** 铁律 2：铁律 2 否决的是**未认证确定性驾驶**。认证后的模型内 BFS 是免费且可回放的。
- 证据：社区榜 4×99%、Schema +56pp、occam Replay BFS。
- Competition Mode：不能靠 Game Reset 做 replay tree；replay 必须发生在 **认证模型副本** 或 **Level Reset 预算内**。

### D. Object-centric / Type-level Rules

- 内容：规则绑在对象类型，不绑像素；ontology error 优先探测。
- 证据：OPINE、AXIOM、occam CC。
- 风险：非对象型游戏。必须保留 cell 通道。

### E. Goal-as-Procedure

- 内容：目标是可检验的过程程序，不是“赢”标签。
- 证据：OpenWorld、官方四能力第 3 条、Opus 5 orient 失败。
- 这是 31B/27B 必须打赢的唯一仗。

### F. Skill Library Learning（跨局仅算子）

- 内容：成功经验编译成可组合宏（“走到对象”“切换开关”）。
- Gate：跨公开游戏迁移时，宏必须在新游戏上重新认证；失败即丢弃。
- 若变成游戏词典 = 过拟合，立即杀。

### G. Gemma-4-31B 契约平移（模型分支，不是创新）

- 证据：M1 第 2/3 名 + 现网仍有高分 fork。
- 门槛：公开健康 + tool/JSON 稳 + 不低于 Duck 27B 同期；**hidden 代理不崩**。
- 不过门即弃，不争基座信仰。

未过 Gate、禁止优先消耗资源：更大模型、更花的多 agent、公开集 LoRA、视觉 JEPA 训练、按游戏专家系统。

---

## 7. 最终技术路线：Adaptive Agent v6

### 7.1 架构原则

1. 纯 Duck / 纯 Gemma 配方是地板，全 flag 可关
2. **未认证组件永不驾驶**；认证覆盖区可以由 planner 驾驶
3. 工具文档极短、顾问性；调用率 <5% 的层关闭
4. 零 game_id / 坐标 / 颜色 / 规则硬编码
5. 任何依赖 LLM 的杠杆，必须有不依赖 LLM 的确定性备份
6. 极简胜复杂：新层必须先证明“关掉它会掉核心能力”
7. 公开集只做健康检查，不做调参神谕

### 7.2 运行时分层

```
Host (CPU, 零/低 token)
  P  Perception: objects, tracks, complete-state key
  E  Epistemics: hypothesis graph, EIG, frontier
  W  World model store: certify / MDL / type rules
  M  Memory: frame archive, compiled skills
  B  Budget: tokens, actions vs human-like cap, time
  R  Planner: BFS/A*/hierarchical on certified region

LLM (27B 或 31B)
  只做：提出 step_fn / goal procedure / 在 UNKNOWN 区选择探测
  不做：每步盲目选 Action；不写隐藏记忆；不估计 EIG
```

### 7.3 单局策略状态机

1. **Orient**（预算小）：可用动作探测、对象枚举、找出“什么东西像可控”
2. **Identify**：对每个未知 (state, action-type) 做最少 EIG 实验
3. **Certify**：step_fn 或转移表通过全历史硬回放
4. **Goal**：从 level-up 前后差异与过程程序中提目标
5. **Exploit**：模型内规划，按 1.15 效率即停该关
6. **Revise**：mismatch → 反例入库 → 全假设共享 → 回到 2
7. **Abandon-level** 仅在预算将使后续关更亏时；禁止情绪化重开

### 7.4 与旧 P/W/G 的关系

- **保留** P1–P4 查询接口、W 认证、M 帧档案、E token 守卫
- **重写** 状态键（完整状态，不再纯 grid）
- **升级** frontier → EIG frontier（假设分歧优先于“没走过”）
- **接通** 认证成功后的自动规划通道（这是 v5 没打通的主杠杆）
- **隔离** occam 式 S 分支：仅当 re-arc-3 / 自建 OOD 代理过门才允许部分驾驶
- **删除或永关** 任何增加系统提示 9k+ 字符却不被调用的工具文档

### 7.5 模型选择

优先级（证据，不是信仰）：

1. **Gemma-4-31B**（M1 第 2/3；Apache-2.0；现成 notebook 契约）
2. **Qwen3.8/3.6-27B-FP8**（Duck 血统；Tufa 现 4.71；我方最熟）
3. 其他模型：仅当 1/2 的 harness 已健康且仍明显吃天花板

主线在 GPU 恢复前 **不切换权重**。先把 host 闭环在 CPU 上用 mock LLM + 真实引擎跑对。

---

## 8. 内部评估体系（预测 Private 的指标）

优先级：Private 潜力 > 未见机制泛化 > RHAE/效率 > Public→Private 稳定性 > 跨任务稳定 > 跨 seed 稳定 > 单次验证 > Public 短期分。

### 8.1 必测指标

- task success / levels completed / weighted completion
- RHAE（官方公式复现）
- actions / human_baseline
- first-level-up actions
- hypothesis efficiency：首次提出最终被认证机制的步数
- exploration efficiency：改变状态的动作比例；EIG 动作占比
- certified-coverage：已认证 (state, action-type) 比例
- planner-use rate：由认证规划器发出的成功动作比例
- OOD success：held-out mechanism / held-out composition
- failure recovery：mismatch 后是否修订而非死循环
- memory contamination：跨局是否泄漏 game 先验
- token/action、tool rounds、超时、崩溃
- 跨 seed 方差（至少 3 seed，报告均值与 CVaR）

### 8.2 验证分层（实现任何重要方案之前）

1. 单元测试：flag 全关 = 纯基线 diff
2. 25 公开真实引擎：健康，不当神谕
3. **Mechanism-held-out**：按机制族划分，不按随机 game split
4. occam 失败 8 局（BP35, G50T, LF52, R11L, SB26, SC25, SU15, TR87）作为目标过程压力集
5. 合成 OOD：改颜色、改布局、改物体数、改关长、改动作需求
6. 若本地有 re-arc-3 / 非公开合成游戏：作为 hidden 代理；**没有则先造 20 个机制组合游戏，禁止空转**
7. 静态 grep：无硬编码
8. Competition Mode 模拟：每环境一次 `make()`，禁止 game reset 取 max

**Validation gain 必须回答**：这是 generalization 还是 validation leakage？

### 8.3 提交门槛（比 v5 更严）

正式 Submit 必须同时满足：

1. 本地电池全绿
2. save-and-run 零格式错误、正确 GPU、预算健康
3. 代理 hidden / mechanism-held-out **不崩且不低于公开的 40%**
4. 跨 seed 方差可接受
5. 预估 Private **≥4.5** 才值得花每日提交；冲金牌目标 **≥5.0**
6. 有明确单变量假设，禁止盲抽
7. 开源合规文本已准备（若冲 M2）

公开 25 局均值只作为健康项，**不再**单独构成提交理由。

---

## 9. 十七阶段执行计划（可执行）

**当前日期 2026-09-07。GPU 额度耗尽。M2=09-30。终交=11-02。**

### 阶段 1–2：官方与数据（本文件已完成主体，仍需补丁）

- [x] Overview / Rules / methodology / Competition Mode / Actions / Schema
- [x] Kaggle API：LB、提交史、limits、topics
- [ ] 精读技术报告 PDF 全文（今日仅确认立场，未逐页抽取）
- [ ] 用 API 拉完 Discussion 后几页 + 金牌区近 14 天帖
- [ ] 确认金牌公式页原文截图（Featured 1000+ = Top 10 + 0.2%）

### 阶段 3：Discussion / Notebook / 金牌方案（本周 CPU）

- 结构化比较 Daniel Franzen / mostik / Third Intelligence **公开可核验部分**，禁止抄不可见私货
- 提取 Gemma-4-31B 与当前 Duck 的 **操作契约差**（帧渲染、JSON schema、记忆可见性、超时）
- 记录哪些 fork 仍停在 0.8–2.0，避免重复死路

### 阶段 4–5：ARC + 跨领域文献（本周，与 3 并行）

必读并做一页卡片（假设/方法/可迁移/不可迁移）：

- ARC-AGI-3 Technical Report
- Tycho 2607.28287
- Twin 2608.14490
- OPINE 2607.01531
- WorldCoder
- Rudakov 2512.24156
- SYNTRA 2509.17393
- SOAR 2507.14172（仅思想，不做 TTT）
- Go-Explore
- VISTA
- Tufa Duck write-up
- occam README + 失败 8 局分析

### 阶段 6：本地资产深读（本周）

- 逐文件：`tool_agent.py` 主循环、sandbox、world_model、p_layer、graph_exploration、goal_inference
- 标注：死代码、重复 world_model import、永不调用的工具、状态键 bug
- 决定：**在现树上接通认证规划** vs **抽薄核重写 agent loop**。决策标准：能否在 7 天内让 mock LLM + 真实引擎出现“认证后 0 token 通关简单导航局”。不能则重写循环，保留模块。

### 阶段 7–8：瓶颈地图与方向池

本文件 §3–§6 为初版。阶段 6 结束后用代码证据修订，删除纸上模块。

### 阶段 9：Research Gate 评审会（一天，书面）

每个候选填：Hypothesis / Expected Gain / Validation / Success / Failure / Cost / Private-LB / Generalization Risk / 为何现在做。  
未过 Gate 的不得写正式代码。

### 阶段 10：CPU / 仿真验证（GPU 恢复前的主战场）

顺序固定：

1. 完整状态键 + 单元测试（复现 A5 的 8 局 no-op 反例必须全过）
2. Hypothesis graph + EIG 选择器，mock 假设，真实引擎
3. 认证成功 → 模型内 BFS 开车，在 ls20/sk48/s5i5 等 occam 已解导航局上，**动作数接近 occam**
4. 在 occam 0 分 8 局上只评：是否比随机少浪费、是否提出过程目标，不要求当时通关
5. S 分支 occam 复现：公开 25 局是否接近 57% 量级；再跑 OOD 代理。不过门删除驾驶代码，保留 P 查询

### 阶段 11：最终架构冻结

输出：一张模块图、一张状态机、一份 flag 表、一份“满血不可删清单”。此后实现对照清单，禁止悄悄砍 W/E/G。

### 阶段 12：满血实现（仍尽量 CPU）

实现顺序：状态键 → 认证规划接通 → EIG → 目标过程 → 记忆编译 → Gemma 契约对齐。  
每步 flag 默认 OFF，diff = 基线。

### 阶段 13：测试电池（GPU 前必须全绿）

单元 / 集成 / OOD / mechanism-held-out / composition / action-efficiency / memory contamination / failure recovery / 长时程 / Competition Mode。

### 阶段 14：GPU 恢复后的高价值实验

每次启动前 9 项必须写进 `EXPERIMENTS.md`。建议第一枪：

- **EXP-G1**：Qwen27B 或 Gemma31B + **仅** E 守卫 + 认证规划接通 + 完整状态键。  
  预期：tok/action ≤800，公开健康，planner-use >0，无超时。  
  失败：二分 flag，禁止再开一堆层。

第二枪才允许加 EIG 或换基座，单变量。

### 阶段 15：Kaggle 环境测试

只 save-and-run，不 submit。检查 GPU 类型、依赖、断网、parquet、9h、随机性。

### 阶段 16：正式提交

仅当 §8.3 全过。M2 前若未过 Gate，**放弃奖金窗口**，保 Private。

### 阶段 17：事后更新

用 Public、CV、任务级错误更新 Private 判断。禁止因一次 Public 上涨锁定过拟合方案。失败先分清：理论错 vs 实现错 vs 预算不足 vs 评测 bug。

---

## 10. 资源分配

### 10.1 现在（GPU 额度 0）

| 资源 | 用途 | 禁止 |
| --- | --- | --- |
| 人/研究时间 | 阶段 3–11 | 刷 Public notebook |
| CPU / WSL | 状态键、EIG、认证规划、occam 代理 | 下载无关大模型 |
| 磁盘 E: | 日志、计划、小规模轨迹 | 复制大型权重到 C: |
| Kaggle API | 只读：LB、topics、kernels、limits | 不 push、不 submit |
| 每日提交 | **留着** | 测未研究想法 |

### 10.2 GPU 恢复后

- 每周 ≤2 次全量 save-and-run
- 每次必须是决定性测量
- 不为“恢复地板”单独烧额度
- RTX 6000 错型立即停
- 产出 24h 内回收进 EXPERIMENTS.md

### 10.3 效率优化（不许伤算法）

优先：状态去重、转移缓存、认证区内零环境搜索、早期终止、无效 Action 抑制（仅完整状态键）、并行本地环境、增量回放。  
禁止：为省 token 删除认证、EIG、目标过程或测试。

---

## 11. 风险登记

| 风险 | 可能 | 影响 | 缓解 |
| --- | --- | --- | --- |
| 金牌线继续从 4.3 涨到 6+ | 高 | 必须更高覆盖率 | 目标 5.0–7.5，不为 1.6 自我安慰 |
| 公开 57% 的 occam hidden 崩 | 中高 | S 驾驶不可用 | 代理门控；P 层只查询 |
| 31B 同样过不了 goal wall | 高 | 上限在 4–6 | 认证规划 + 覆盖率仍可涨分；接受 G 为押注 |
| 再一次 token 爆炸 | 中 | 公开<0.3 | E 守卫默认进入任何 GPU 实验 |
| 错 GPU / dataset 丢 src | 中 | 浪费整周额度 | preflight + 15 分钟 attestation |
| Public 涨、Private 崩 | 高 | 金牌假象 | mechanism-held-out 一票否决 |
| M2 诱惑导致开源未成熟方案或特化 | 中 | 长期分受损 | M2 默认放弃，除非 Gate 全过 |
| 队伍违规被挤兑名次 | 低 | 名次空窗 | 只靠自己分 |
| 5× 截断若官方其实存在 | 低 | 评分器偏差 | 评分器可配置；未证实前不当硬约束 |

---

## 12. 不做清单

- 本阶段不上传、不提交、不训大模型
- 不把 1.60 当金牌目标
- 不把公开 25 局当 Private oracle
- 不复活 code-gen-agent / scientist 主线
- 不写 game_id/坐标/颜色/规则
- 不按单局事后切策略
- 不让未认证符号引擎驾驶
- 不加长系统提示堆工具
- 不在 C 盘堆权重
- 不在文档或仓库写 API token（聊天中出现过的 token 视为已暴露，应在 Kaggle 设置里轮换）

---

## 13. 成功判据

- 底线：Hidden ≥ Tufa 地板量级且稳定运行（历史 0.98–1.21 **已不够保名**，只够证明血统未毁）
- 铜/银区：随榜变化，不作目标
- **稳定金牌：Private 进入约 top-16，当前代理约 ≥4.3，作战目标 ≥5.0**
- 冲刺：≥6.5，挑战 7.5+
- 泛化：mechanism-held-out ≥ 公开健康分的 40%，且无硬编码
- 效率：认证区内导航局动作接近符号基线，而不是 LLM 漫游

回滚是风控不是目标。回滚阶梯：关新层 → 纯 Duck/Gemma 配方 → 已测 1.00 工件。目标永远是更高的 **Private + 泛化**。

---

## 14. 本周（GPU 前）具体待办

1. 写完技术报告 PDF 卡片与金牌公式页截图归档
2. 深读 `tool_agent` 主循环，做出“接通 vs 重写”裁决书
3. 实现/修复完整状态键 + A5 反例回归（CPU）
4. 设计 20 个 mechanism-held-out 小游戏或定位已有 re-arc-3
5. occam 公开 25 局复现实验（CPU），记录 8 个 0 分局失败模式
6. 抽出 Hypothesis Graph + EIG 的最小接口，不接 LLM
7. 更新 EXPERIMENTS.md：登记上述 CPU 实验假设
8. 轮换已在聊天暴露的 Kaggle token，只保留环境变量/Secrets

---

## 附录 A. 关键来源（2026-09-07）

- https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3
- https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/rules
- https://docs.arcprize.org/methodology
- https://docs.arcprize.org/actions
- https://docs.arcprize.org/game-schema
- https://docs.arcprize.org/toolkit/competition_mode
- https://docs.arcprize.org/arc-prize-2026
- https://docs.arcprize.org/llms.txt
- https://arcprize.org/competitions/2026
- https://arcprize.org/competitions/2026/arc-agi-3
- https://arcprize.org/blog/arc-prize-2026-milestone-1
- https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf
- https://www.kaggle.com/progression/competitions
- Kaggle API：competitions list / leaderboard / submissions / submission-limits / topics
- Discussion: 736578, 732854, 705405, 697944, 739186, 738766, 734677
- arXiv: 2607.28287, 2608.14490, 2607.01531, 2605.09650, 2512.24156, 2509.17393, 2507.14172
- 本地：`duck-gold/PLAN_GOLD_MEDAL_2026_V5.md`, `EXPERIMENTS.md`, `RUNBOOK.md`, `occam/README.md`

## 附录 B. 明确未证实项

- 隐藏集约数是否仍是 110 / 135 拆分
- 人类基线是否固定 10 人
- 是否存在 5× 人类动作硬截断
- Kaggle Overview 100% cap 与 methodology 1.15 如何在评分器落地
- 当前 Private 与 Public 是否同一 hidden 子集（Kaggle 常规是 Public 为测试子集，最终以 Private 为准）
- mostik.ai 是否合规
- occam 57.6% 在隐藏集上的真实泛化
- Schema 99% 公开的独立复现
- 精确金牌名次是否含团队合并后的动态变化

---

**v6 相对 v5 的本质变化**：目标从 1.65 改为 5.0–7.5；提交门槛从公开 1.8 改为机制泛化；主杠杆从“给 LLM 更多顾问工具”改为“认证模型驾驶 + EIG 探索 + 目标过程”；承认 fullstack 工具堆叠已被 v20/R1 证伪；Competition Mode 单次 make 写入铁律。
