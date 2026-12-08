# ARC Prize 2026 · ARC-AGI-3 —— 金牌区方案 V9

**日期**：2026-09-11
**North Star**：最终 Private Leaderboard 金牌区（约前 15–16 名）
**权威来源优先级**：Kaggle Rules/Overview/Prizes > docs.arcprize.org > `arc_agi` 官方包源码（本地实测）> Kaggle API 实测 > Discussion
**状态**：**不上传、不提交**。Kaggle GPU 周额度已耗尽。本机只做 CPU 可判定的事。
**本版相对 V8 的实质变化**：用官方源码逐字确认了评分公式并据此推出可计算的**放弃/投注控制律**；用真实回放数据把"瓶颈"**实测**为 **深度 ≫ 调度 ≫ 效率**（§1.5）；落地了**逐请求确定性种子**（反 Shake-up 的第一根桩）与**分数分解工具**。

---

## 0. 今天的硬事实（2026-09-11 实测，可复现）

### 0.1 Kaggle API 实测（`e:/Kaggle/_lb/arc-prize-2026-arc-agi-3.zip`，`e:/Kaggle/_fetch_kaggle_corpus.py`）

| 项 | 实测值 |
| --- | --- |
| 竞赛 | ARC Prize 2026 - ARC-AGI-3，Featured，Code Competition（`isKernelsSubmissionsOnly=true`） |
| 截止 | **2026-11-02 23:59 UTC**；合并截止 2026-10-26 23:59 UTC；新参赛截止 2026-10-26 11:59 UTC |
| 队伍数 | **2955**（快照 2026-09-11T00:54:20） |
| 提交限制 | **1 次/天**；终选 2 个；最多 8 人/队 |
| 奖金池 | 850,000 USD；评测指标名 `ARC-AGI-3 Metric` |
| 排行榜密度 | ≥8 分 **2** 队；≥7 **4**；≥6 **5**；≥5.5 **11**；≥5 **18**；≥4.5 **27**；≥4 **70**；≥3 **373**；>0 **2803**；**=0 152** |
| 头部 | #1 Tufa Labs **11.04**（134 次提交）· #2 Third Intelligence 8.21 · #3 Daniel Franzen 7.63 · #4 mostik.ai 7.51 · #5 NVARC3 6.17（**仅 5 次提交**）· #6 Kyutai 5.84 |
| 金牌线 | 官方奖牌规则 = **Top 10 + 0.2%**（"每多 500 队多一枚金牌"）→ 第 **15–16 名**；当前第 15/16/17 名 = **5.07 / 5.05 / 5.05** |

推论：**≥5 分只有 18 队**。分值在 4–8 之间的名次由噪声主导；要"稳进金牌"，真实均值必须显著高于 5。

### 0.2 官方澄清（Discussion 原文级，已核）

| 问题 | 官方回答 | 来源 |
| --- | --- | --- |
| 终选的 2 个提交是否会重跑？ | **不会**。Private 分在**该次提交原始运行时**就算好了 | Greg，729985 |
| 一次提交跑多少局？ | **全部 110 局**；只有其中 **50%** 显示在 Public 榜 | Greg，729985 / 684852 |
| 环境是否每局同一种子？ | "每一局都用了种子，种子是稳定的" | Greg，694153 |
| Kaggle 是否施加 5× 人类动作上限？ | **不施加**。那是 Verified 榜为了控制成本的运营上限 | 官方，713921 |
| notebook 墙钟上限 | **9 小时**（不是 12h；12h 是 Verified 政策页） | 官方，697944 |
| GPU | RTX Pro 6000（96 GB），评测**断网**；官方建议早期不要用它（更烧额度） | docs/697720 |
| 比赛模式 | **Competition Mode 强制**：每环境只能 `make()` 一次；Game Reset 降级为 Level Reset；**只允许一个 Scorecard**；不玩也算分 | docs `toolkit/competition_mode` |

### 0.3 评分公式——逐字来自官方包 `arc_agi/scorecard.py`（本地 `e:/Kaggle/tools/uv-cache/.../arc_agi/scorecard.py` 实测）

```
单关（已完成）:  s_k = min( 115.0 , (h_k / a_k)^2 * 100 )      # h_k=人类上中位动作数, a_k=本关动作数
单关（未完成）:  s_k = 0
单局:            score_g = min( Σ_{k=1..L_g} k·s_k / Σ_{k=1..L_g} k ,  (Σ_{k∈C_g} k / Σ_{k=1..L_g} k)·100 )
总分:            score   = mean_{g=1..110} score_g
```

对照 V8：**V8 写的公式是对的，V9 补的是三条被忽略的推论。**

> 关键实现细节（`_calculate_score` L475-491）：循环**遍历该游戏的全部关卡**（`range(len(env_info.baseline_actions))`），未触及的关卡记 `completed=False → s_k=0`，并把"最后一次转移之后的所有剩余动作"全塞进第一个未完成关。权重用 `level_index = level_idx + 1`（**1 基**）。

**三条推论（决定策略）**

1. **未完成关卡上烧掉的动作，不计入任何分数。** 只有"两次关卡转移之间"的动作才进入某个已通关的 `a_k`。→ *失败的探索在分数上是免费的，代价只有墙钟。*
2. **已通关卡的动作数是二次惩罚。** 2× 人类动作 → 25 分，不是 50 分。
3. **cap 由"完成关卡的权重占比"决定**，权重 = 关号。→ **深度的边际价值随关号递增**（6 关游戏：通第 3 关值 3/21=14.3%，通第 6 关值 28.6%）。

**目标函数（唯一要最大化的东西）**

```
score = (1/110) · Σ_g  Σ_{k∈C_g} [ k/Σ_{k'≤L_g} k' · min(115, 100·(h_{g,k}/a_{g,k})²) ]     （再被 cap 截断）
```

两种资源正交且不可互换：

* **动作 `a`**：只通过**已通关卡**影响分数，**二次**。
* **墙钟 `T`**：只决定**能尝试/完成多少关**（覆盖与深度）。

### 0.4 社区实测的方差（Shake-up 的量化，全部来自公开 discussion）

| 观察 | 数值 | 来源 |
| --- | --- | --- |
| 同一 notebook 11 次官方提交 | `1.29, 1.05, 0.71, 0.73, 0.68, 0.75, 0.55, 1.11, 1.17, 0.90, 0.94`（**2.3× 极差**） | yw8837，731522 |
| 同配置两次公开 25 局 | **2.85 vs 4.75**（单次运行内部！） | 739801 |
| 本地 11.04 → LB **2.71** | 纯 harness 改动 + Qwen3.8-Flash-Next-NVFP4 | 732854 |
| 本地 25 局 17.34（2 胜）→ LB **5.19** | | 732854 |
| 本地 5.0–5.4 → LB **1.4–1.8** | | 736578 |
| 本地 6.8 → LB **1.19** | | 732854 |
| Tufa 自报 | 公开 25 局 **1.6002 ± 0.4475**；LB 0.7–1.3 抖动 | 717133 |
| 同一代码不同次 | **2.5–5.5**「像彩票」 | 735590 / 736578 |

**结论：本赛的 Shake-up 比典型表格赛更凶。** Public 就是 50%；分值稀疏双峰；同一代码方差以整分计。**终选绝不能按 Public 最高分挑。**

---

## 1. 第一性原理：瓶颈重判

### 1.1 V8 的瓶颈是什么，错在哪

V8 的答案：DR-JMGI（决策相关的机制–目标联合识别）。**方向对，但不是最大瓶颈，而且把目标函数写宽了。**

反证（来自 0.3 的推论 1）：**失败的探索在分数上免费。** 所以"识别不完整"本身不直接扣分；扣分的只有"已通关卡花了太多动作"，而不完成关卡扣的是**墙钟机会成本**。

再看实测：公开 notebook 25 局均值 ~5.8、**0 局通关**、**51% 的回合零动作**、**每局都撞墙钟上限**。若瓶颈真是"决策区未闭合"，那 51% 的零动作回合应当表现为"因为没有识别所以不动"——但事实是**时间全烧在思考上，不是动作上**。

### 1.2 V9 的瓶颈

> **在 9 小时 / 单卡 / 110 局一次跑完的硬约束下，系统无法把有限的墙钟转化为"足够多的、动作效率接近人类基线的已通关卡"。**

一句话：**瓶颈是「墙钟→已通关卡」的转化率，而不是"理解得多深"。**

拆成三个可测量的因子：

```
score_g  ≈  (完成的关卡权重占比)  ×  100·(h/a)²
             ↑ 由墙钟决定            ↑ 由动作纪律决定

score ≈ 110局平均 [ 覆盖(墙钟) × 效率(动作纪律) ]
```

**两个因子各自最致命的地方：**

* **覆盖**：110 局 / 28 并发 ≈ 4 波 × 2.2h。任何一局占着 worker 不放（budget 模式没有 per-game 墙钟），后面整波的游戏直接 0 分。公开 notebook 每回合墙钟 **~140 s**（TTFT 117 s 是排队），每局只有 **~57 个 LLM 回合**，其中 **51% 不产生动作** → 有效决策回合只有 ~28。
* **效率**：盲刷的动作不会进入别人的分数，但**一旦刷着刷着通关了，该关 `a_k` 巨大 → `(h/a)²≈0`**。sp80 L1 312 动作、tn36 L1 416 动作，皆未通关（等于 0，但白烧墙钟）。

### 1.3 由目标函数直接推出的控制律（本版的核心新贡献）

因为 `s_k ∝ 1/a_k²`，**继续在一个关卡上投入动作的边际收益按 1/a² 衰减，而放弃的边际收益是"把墙钟还给别的游戏"**。

设某游戏共 L 关、权重和 `W=Σk`，当前在第 k 关、已花 `a` 动作、人类基线约 `h`：

```
继续投注 n 个动作的期望分  ≈  P(在 n 内解出) · (k/W) · 100·(h/(a+n))²
放弃并把该墙钟给另一局第 1 关  ≈  (1/W') · 100·(h'/a')²   （通常 ≈ 4.8，若干净解出）
```

数值感受（6 关游戏，W=21，第 3 关，h₃≈30）：

| 选择 | 结果 |
| --- | --- |
| 现在花 50 动作解出 | 3·100·(30/50)²/21 = **5.14** |
| 再花 100 动作才解出 | 3·100·(30/150)²/21 = **0.57**（多 100 动作 + ~40 回合，只换来 0.57 → 极差） |
| 放弃，用这 ~40 回合解另一局第 1 关 | ≈ **4.76** |

→ **结论：把墙钟从"大概率解不出的关"转移到"能干净解出的第 1 关"，收益高一个数量级。**

这条控制律是**可计算的**，且完全游戏无关（只用关号、已花动作、进度事件、墙钟余额）。它把 V8 的"决策区闭合"降级为一个**子判据**（用于决定"有没有具体计划"），把主判据升级为**资源分配**。

### 1.4 与 DR-JMGI 的关系（不推翻，降级）

DR-JMGI 仍然是**降低 `a_k`** 的最强手段——但它是**手段**，不是目标。V9 把它放进 BCEA 控制律的 `P(在 n 内解出)` 项里：

* `P(在 n 内解出)` 高 ⟺ 已有具体可执行计划 ⟺ 决策区已闭合。
* 决策区没闭合时，**允许花的是"便宜的诊断动作"**（1 次动作换最大信息），不是"继续漫游"。

### 1.5 实测裁决（2026-09-11，`testbed/score_decomposition.py`）

把上面全部假设丢给真实数据判：用 3 个已有回放 run 的 `benchmark.json`（含官方 `base_actions_per_level` 与 `actions_per_level`）逐关分解。

| run | mean | mean cap | 实现率 | 深度损失 | 效率损失 | 撞墙钟局数 |
| --- | --- | --- | --- | --- | --- | --- |
| `replay25_budget2` | **5.35** | 6.64 | 80.5% | **93.36** | **1.29** | 25/25 |
| `replay25_shadow2` | 5.39 | 6.64 | 81.2% | 93.36 | 1.25 | 25/25 |
| `replay25_budget`（调度修复前） | **2.81** | 3.14 | 89.5% | 96.86 | 0.33 | 25/25 |

**反事实（同 25 局）**

| 只改一件事 | 结果 mean | 增益 |
| --- | --- | --- |
| A) 效率完美、关数不变 | 6.64 | **+1.25** |
| B) **每局多通 1 关**、效率不变 | **11.29** | **+5.94** |

**逐关动作比 `a_k/h_k`（1.00 = 与人类持平）**——这是全表最有信息量的一列：

| 游戏 | 通关 | `a_k/h_k` 逐关 |
| --- | --- | --- |
| ft09 | 3/6 | **0.35  0.58  0.74** |
| lp85 | 3/8 | **0.59  0.29  0.58** |
| cn04 / m0r0 / r11l | 1/6 | **0.48 / 0.73 / 0.45** |
| sb26 / sk48 | 1/8 | **0.61 / 0.69** |
| su15 / ka59 / lf52 | 1/9,1/7,1/10 | **1.00 / 0.71 / 0.81** |
| ar25 | 2/8 | 0.59 → **2.48** |
| sc25 | 2/6 | 1.69 → 0.83 |
| vc33 | 3/7 | 1.43  1.50  0.89 |
| dc22 / bp35 / ls20 / sp80 | 1/6,1/9,1/7,1/6 | **2.36 / 2.48 / 4.86 / 7.13** |

**三条硬结论（推翻/修正 V9 早期判断，保留 V8 的核心）**

1. **第 1 关基本已经打赢了。** 11 局的第一关 `a_k/h_k ≤ 1.0`，`s_1` 直接吃满 115 上限；`ft09` 三关全部优于人类。→ **效率不是主要缺口，DR-JMGI 的价值不在第 1 关。**
2. **损失集中在"第 2 关之后"。** 平均只通 1.5/7 关；`+1 关` 值 **+5.94**，`效率完美` 只值 **+1.25**。→ **深度是第一杠杆，效率是第四杠杆。**
3. **调度本身值 +2.5 分。** `replay25_budget`（调度修复前）有 12 局**一关未通**（mean 2.81），修复后 25 局全部至少拿到 grant（mean 5.35）。→ **"每一局都必须拿到墙钟"是零成本的保命线。**

**修正后的杠杆排序（按实测边际收益）**

| 排名 | 杠杆 | 实测/估计收益 | 代价 |
| --- | --- | --- | --- |
| 1 | **跨关认证固化**：L1 学到的机制在新关自动复核后复用，别从零再推一遍 | +5.94（上限） | CPU 可做 + 需 GPU 验证 |
| 2 | **投注/放弃控制律**：`a_k > c·h_k` 且无具体计划 → 弃局还墙钟给别的游戏 | 把"12 局 0 分"变成"12 局至少 4.76" | CPU 可做 |
| 3 | **调度保命线**：保证 110 局每局至少一次 grant，绝不让整波为 0 | **+2.5 已实测** | 已部分落地 |
| 4 | **效率**：只对 `a_k/h_k > 2` 的少数局（sp80/ls20/dc22/bp35）有意义 | +1.25（上限） | 次要 |
| — | 模型换代 / 吞吐 | 未测；Qwen3.8 社区报 ~2× | GPU |

> 诚实标注：`+5.94` 是**线性外推**（假设新增那一关的效率与已通关卡相同），不是已实现收益。它的作用是**排序**，不是承诺分数。

### 1.6 深度到底卡在哪：hazard + 灵敏度（2026-09-11 实测）

`testbed/hazard.py` 用 `runs/req_levels_wuliao0.json`（录制运行的真实请求序列）做 Kaplan-Meier / 分箱 hazard：

| 层级 | 样本 | 完成 | censored | S(预算末) |
| --- | --- | --- | --- | --- |
| 每局第 1 关 | 25 | 23 | 2 | 0.086（即 **91% 会在预算内完成**） |
| 后续关卡 | 37 | 14 | 23 | 0.397（即 **只有 60% 会完成**） |

分箱 hazard（每请求完成概率，后续关卡）：`0-10: 0.0215 · 10-20: 0.0178 · 20-30: 0.0071 · 30-40: 0.0000 · 40-50: 0.0444`。

**关键负结果（必须记住）**：**hazard 在预算尾部并不衰减到 0**（30–50 窗口 0.0111/请求，vs 0–20 窗口 0.0175/请求）。所以"**掐掉卡关游戏的尾巴**"这个直觉是**弱的**——那些尾巴仍在以 ~2/3 的效率产出通关。放弃律只能靠"把预算让给**尚未开始**的游戏（其第 1 关 hazard 高 2–4×）"才有意义，而这只在并发波次受限时成立。

`testbed/depth_model.py` 把 hazard 转成分数灵敏度（每关所需请求数：第 1 关 ~25、后续 ~70；关卡难度按 15%/关爬坡）：

| turns/game | hazard×1.0 | ×1.5 | ×2.0 |
| --- | --- | --- | --- |
| 40 | 3.62 | 5.35 | 7.14 |
| **59（当前）** | **5.25** | 7.86 | 10.57 |
| 90 | 7.97 | 12.32 | 17.01 |
| 120 | 10.80 | 17.16 | 23.79 |
| 160 | 14.88 | 23.70 | 32.91 |

**模型自检**：turns=59、hazard×1 给出 **5.25**，而真实运行是 **5.35 / 5.39** —— 校准可信。
**稳健性**：即使把未测的深关难度爬坡拉到 0.60（很保守），2× 吞吐仍值 **+3.38**。

| 只改一件事 | mean | 增益 |
| --- | --- | --- |
| 2× 吞吐（59 → 118 turns） | 10.72 | **+5.47** |
| 2× 每回合命中率 | 10.60 | **+5.36** |
| 两者都做 | 23.21 | **+17.96** |

### 1.7 杠杆排序（最终，全部有实测/模型支撑）

`turns/game = (9h × 并发) / (110 × 每回合秒数)`。当前实测 **每回合 ~140 s**（TTFT 117 s，其中大头是排队）。

| 排名 | 杠杆 | 量化收益 | 性质 |
| --- | --- | --- | --- |
| **1** | **吞吐**：prefix cache 已开但未钉 `max-num-seqs`；`kv-cache-dtype fp8`；图像/上下文 token 预算 | **+5.47 / 每翻倍** | 纯工程，可控 |
| **2** | **回合生产率**：**54.5% 的回合零动作**（本次实测 804/1475，与 V7 的 51% 一致）→ 把无效回合变成有效请求 | **+5.36 / 命中率翻倍** | Governor 已在做，未测 |
| 3 | 模型换代 Qwen3.8 | 未测（社区 ~2×） | 需 GPU |
| 4 | 跨关认证固化 | 并入 #2 | 已实现，未测 |
| 5 | 效率 | +1.25 上限 | 次要 |

**Governor 的 shadow 剖面（25 局，`shadow_stats.py` on `replay25_shadow2`）**：`requests=726 / requests_without_action=804 / actions=3564 / levels_completed=34 / consolidation_prompts=34 / soft_directives=284 / inline_directives=279 / noact_streak_ge3=87 (ge6=21, ge10=9, ge20=3) / board_revisits=58 / repeat_transitions=63`。

读数：**34 关 / 1475 回合 = 每关 43 个回合**；零动作率 54.5%；Governor 会在每局注入约 **3.5 次**零动作指令 + 约 11 条 inline 指令（占 19% 回合）——**触发是外科手术式的，不是喧哗式**。这是 "#2 杠杆值得做" 的直接证据，也是它**尚未在 active 模式下被测量**的直接证据。


**这条链条把"金牌缺口"变成了一个纯工程问题**：本地 5.35 → 吞吐翻倍 + 回合生产率翻倍 ≈ **15+**，而金牌线只需 ~5 且在隐藏集上会打折。**吞吐是当前唯一"不需要新科学、只需要钉参数并测量"的高价值动作。**

### 1.8 第一次真实 Kaggle 运行：把瓶颈钉死在"每请求生成 3,657 tokens"（2026-09-16 实测）

`taaf-arc3-b-baseline`（Qwen3.8-FP8，25 局，C=12，`EXP_MIN=150`，`xhigh`）**均分 1.79**，全程 7,866 s，日志自报 `scheduler exit: requests_done=424`。

**transcript 逐块实测**（424 次请求，与日志 `requests_done=424` 精确吻合，解析可信；字符→token 用 /3.6）：

| 块 | 中位字符 | ≈tokens | 侧 | 占比 |
| --- | --- | --- | --- | --- |
| SYSTEM PROMPT | 16,112 | 4,475 | 输入（前缀缓存命中） | — |
| USER PROMPT | 5,471 | 1,564 | 输入 | — |
| **THINKING** | **9,846** | **3,152** | **生成** | **88%** |
| ASSISTANT（真正的工具调用代码） | 1,712 | **509** | 生成 | 12% |
| MODEL RESPONSE META | 820 | 232 | 生成 | — |

$$\text{每请求生成} = 3{,}152_{\text{思考 }86\%} + 509_{\text{代码}} + 232 \approx \textbf{3,657 tokens}$$

**86% 的算力花在内心独白上，而不是行动上。** 全程 `generated tokens/sec = 208`（聚合），1,551,437 tokens / 424 请求 = 3,657 ✓ 自洽。

**第一性公式**（并发在分子分母约掉，所以"每局多少个回合"与并发无关，只取决于两项）：

$$\boxed{\ \text{动作/局} \;=\; \frac{\text{墙钟}_s \times \text{聚合 tok/s}}{25 \times \text{每请求 tokens}}\ }$$

由此得到的杠杆表（全部有实测）：

| 排名 | 杠杆 | 倍数 | 成本 | 质量风险 |
| --- | --- | --- | --- | --- |
| **1** | **用满墙钟** 2.2h → 9h | **4.09×** | 额度 9h | **无** |
| **2** | **聚合吞吐** 208 → 293 tok/s（C=12 → C=25，实测曲线） | **1.41×** | 0 | 无 |
| 3 | 每请求 tokens 3,657 → 更低（砍思考） | 最多 3.2× | 0 | **有**（见下） |
| — | 合成 1+2 | **5.8×** → 203 动作/局 | — | — |

**独立标定（两把尺子互校）**：回放运行 `replay25_budget2`（`model=replay-model`，**非实时调用**，故分数不可与实时直接比较，但其动作数可比）为 **142 动作/局 → 5.35**；本次实时为 **35 动作/局 → 1.79**。拟合 $s \propto A^{0.78}$ → 金牌线 5.05 需 **≈132 动作/局**。而"9h + C=25"预测 203 动作/局 → **≈7.2 分**。两条独立路径都指向 **5–7 区间**。

**§1.6 的 2× 速率衰减被证伪为"上下文增长"**：USER PROMPT 首→末仅 **×1.03**，SYSTEM ×1.00（THINKING ×1.35）。衰减来自**纯解码受限**（12 路 × 3,657 tok / 208 tok·s⁻¹ = 211 s/请求，与实测 222 s 吻合）。→ **上下文策略不是瓶颈；decode token 数才是。**

**容量规划（运行自报）揭示一个免费 2×**：

```json
CAPACITY PLAN {"kv_dtype_bytes": 2, "kv_bytes_per_token": 65536, "kv_token_capacity": 905459,
               "concurrency_estimate": 13, "gpu_memory_utilization": 0.9, "weight_bytes": 30890069847}
```

KV 是 **bf16（2 B/token）**。`--kv-cache-dtype fp8` → 1 B → 容量翻倍。代码里**早已为 fp8 预留推演**（`kv_dtype_bytes = 1 if '--kv-cache-dtype' ... 'fp8' ... else 2`），说明这是设计内的旋钮而非 hack。

**社区证据否决了"砍思考"（必须记住）**：

> `[2026-08-17]` In both my local and public LB experiments **'xhigh' is simply better than 'low'**. It helps agents to complete multiple levels in one run.
> `[2026-08-17]` …before 3.8 was 5 level 3s reached in **130 minutes**… 3.8 has taken things to **3.8 locally, regularly >2, and 50% >3**.

即：**`xhigh` 优于 `low`**；且 130 分钟本地 ≈ 2–3.8。我们的 **1.79 / 131 分钟**正落在这个带内 → **实现没有坏，只是跑得太短**。因此**排名 1、2 是零质量风险的，排名 3 有质量风险且已被社区证据降级**。

### 1.8 一个可执行的换算表（`testbed/throughput_budget.py`）

因为 `score ≈ 0.0896 × turns/game`（在 40–200 回合区间，由 §1.6 的模型拟合），整个吞吐杠杆塌缩成一个数字：**每回合秒数**。

| 秒/回合 | C=16 | | C=24 | | **C=28** | | C=32 | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | turns | score | turns | score | turns | score | turns | score |
| **140（今天）** | 34 | 3.0 | 50 | 4.5 | **59** | **5.3** | 67 | 6.0 |
| 110 | 43 | 3.8 | 64 | 5.8 | 75 | 6.7 | 86 | 7.7 |
| 90 | 52 | 4.7 | 79 | 7.0 | 92 | 8.2 | 105 | 9.4 |
| **74（目标）** | 67 | 6.0 | 101 | 9.0 | **118** | **10.6** | 135 | 12.1 |
| 55 | 86 | 7.7 | 129 | 11.5 | 150 | 13.4 | 171 | 15.4 |
| 45 | 105 | 9.4 | 157 | 14.1 | 183 | 16.4 | 209 | 18.8 |

**两行结论**：
* 守住当前基线需要 **60 turns/game（C=28 时 138 s/turn）**；
* **到本地 10.0 需要 112 turns/game（C=28 时 74 s/turn）**。

今天实测 ~140 s/回合，其中 **TTFT ~117 s（排队）**。prefix caching 已开，但 `max-num-seqs` **未钉**。这就是全部余量所在——**不需要新算法，只需要钉参数并测量**。

### 1.9 KV 容量核算：并发其实**不是**瓶颈（2026-09-11）

用 Qwen3.8 的真实架构算（`throughput_budget.py` 的 KV 部分，公式已由 `test_capacity_plan.py` 断言）：

```
VRAM 96 GB × util 0.90 − 权重 30.89 GB − 开销 2 GB = 53.5 GB 给 KV
Qwen3.8 是混合注意力：64 层里只有 16 层全注意力（48 层线性注意力只留常数状态）
  → 16 × 2(K,V) × 4(kv-heads) × 256(head_dim) × 1B(fp8) = 32 KB/token
  → 53.5 GB / 32 KB = 1,753,415 tokens
最坏情况（每序列占满 65,536）：26 并发
典型情况（每序列 ~24,576）：71 并发   ← 按这个规划
```

**三条结论**：
1. **在 C=28 时 KV 完全不是瓶颈**——我们手里大约有 **2.5× 未使用的并发余量**。这直接解释了"TTFT 117 s 全在排队"：不是显存不够，而是 **`--max-num-seqs` 未钉 + 调度器只放 28 个请求**。
2. 把并发从 28 抬到 ~64、并把每回合压到 70–90 s，就是 **112–150 turns/game → 本地 10–13**（对照今天 59 turns → 5.3）。**这就是金牌缺口。**
3. 如果哪天 KV 真的不够，还有两个不损失能力的旋钮：`--kv-cache-dtype fp8`（已算在内）与把 `--max-model-len` 从 65,536 降到 40,960（上限 ×1.6）。但**当前不需要**。

> 反向设计确认：这也是**不选 180B Flash-Next**的量化理由——135 GB 权重下 KV 只剩不到 0 GB 量级，并发会被压到个位数，等于把第一杠杆直接关掉。



---

## 2. 技术路线 V9：四个杠杆（按预期收益排序）

> 判据：每个杠杆都必须能回答"它如何提高「墙钟→已通关卡」的转化率，或降低已通关卡的 `a_k`"。
> **收益排序见 §1.7**（吞吐 ≈ 回合生产率 ≫ 模型 ≫ 固化 ≫ 效率）；下面按机制分组，不按收益排序。

### 杠杆 0｜跨关认证固化（并入 §1.7 排名第 2：提高每回合命中率）

**要解决的问题**：第 1 关打得比人类还好（`a/h` 普遍 0.45–1.0），第 2 关开始 `a/h` 跳到 1.4–7。系统在换关后**把已经证实的机制丢掉、从零重推**。

要做：

1. 每次 `level_completed` 后，用**一个**专用回合让模型把本关机制写成 `step_fn / goal_proc` 代码；
2. 主机用**本关全部 transitions** 做免费回溯校验（CEGIS），只保留通过的部分（Tycho `sk48` 教训：转移回放准 ≠ 目标已锚定）；
3. 新关首帧时主机自动复核：哪些对象/颜色/动作效应仍然成立，注入"已证实 / 已失效"清单；
4. 未通过复核的条目**立即作废**，不允许带着错误的 T 进新关。

**为什么它值第一**：深度是唯一大杠杆；而深度的最大阻力是"每关重新学一遍"。这条同时省动作（`a_k`）和省墙钟（回合数）。全部逻辑游戏无关（只用关号、动作签名、格子差分、进度事件）。

### 杠杆 0.5｜投注/放弃控制律（**降级**：§1.6 的 hazard 显示其上限有限）

`replay25_budget` 有 **12/25 局一关未通**（mean 2.81）。这不是"不会玩"，是**墙钟被无效消耗**。

要做（BCEA，§1.3）：

1. 每关记录 `a_k`、进度事件、墙钟/请求消耗；
2. `a_k > c·h_k`（`h_k` 用该局已通关卡的 `a/h` 外推，或视觉复杂度代理）**且无具体可执行计划** → 整局放弃，grant 归还调度器（保留 parked 语义，不删 session）；
3. 关号 k 越大允许投注越久（`k/W` 越大）——这正是目标函数说的；
4. 连续 N 回合零动作 → 强制注入**一个**判别性动作（已有雏形）。

### 杠杆 1｜模型换代：Qwen3.6-27B → **Qwen3.8-27B-FP8**（已核实 + 已接线）

**2026-09-11 核实结果：Qwen3.8 完整存在于 Kaggle 上，无需下载、无需上传。**

| 资产 | 形式 | 规模 | 完整性（Kaggle API 逐页核对） |
| --- | --- | --- | --- |
| `foysalemonshanto/qwen3-8-27b-fp8-repacked-v1` | **Kaggle Model**（`PyTorch/hf-fp8/1`） | 31 文件 / **30.89 GB** / **16 分片** | `config.json` ✅ `tokenizer.json` ✅ `vocab.json` ✅ `merges.txt` ✅ `model.safetensors.index.json` ✅ `chat_template.jinja` ✅ **无缺失** |
| `saltb0x/qwen3-8-27b-fp8` | Dataset | 81 文件 / 66 分片 | 无缺失 |
| `jakobbrggen/qwen3-8-27b-fp8-hf-snapshot` | Dataset | 80 文件 / 66 分片 | 无缺失 |
| `mustangliu/qwen38-27b-fp8-hf-snapshot` | Dataset | 82 文件 / 66 分片 | 无缺失 |
| `keithtyser/qwen3-8-flash-next-nvfp4` | Kaggle Model | **135.25 GB**，license = *Other* | 太大（96 GB 卡装不下）+ 许可不明 → **不用** |

**选型决定**：用 **`foysalemonshanto/qwen3-8-27b-fp8-repacked-v1`**（Apache-2.0，16 分片比 dataset 的 66 分片挂载/加载更快，且是被大量 fork 的那个公开 notebook 所用的权重）。

**为什么不选 Flash-Next-NVFP4（180B MoE）**：§1.7 已证明回合数是第一杠杆，而 180B 权重占满 96 GB 后 KV 只剩个位数 GB（社区实测 `max-num-seqs 8`）→ 直接杀死吞吐。**27B-FP8（~31 GB）留出 ~60 GB 给 KV，才是"吞吐优先"的正确选择。**

**已落地的接线（本机 CPU 全绿）**：
* `kaggle.py`：新增 `DEFAULT_QWEN38_MODEL_SOURCE` / `DEFAULT_QWEN38_SERVED_MODEL_NAME`、`DuckKaggleVllmConfig.model_source`、`duck_kaggle_model_sources()`、**`resolve_kaggle_model_path()`**（探测 `/kaggle/input/models/<owner>/<slug>/<framework>/<variation>/<version>` 等候选 + glob 兜底）、**`audit_model_attachment()`**（config/tokenizer/index 与分片数一致性，秒级失败而不是白烧一个加载周期）。
* `solver.py`：`kaggle_model_source` 字段 + `kaggle_model_sources` 属性 + 环境变量档位 **`ARC3_KAGGLE_MODEL_PROFILE=qwen3.8`**（不设则行为与现在完全一致，可一键 A/B）。
* `deploy_kaggle.py`：`KaggleTarget.additional_model_sources`、`normalize_model_ref()`（按官方 5 段格式校验，并接受 model URL）、`kernel-metadata.json` 的 `"model_sources"` 由硬编码 `[]` 改为真实注入。
* 防重复挂载：Model 档生效时自动**不再**挂 dataset 形式的同一份权重（省 ~31 GB 与挂载时间）。
* 回归测试：`testbed/test_kaggle_model_profile.py` **22 断言全绿**（含"元数据里确实出现该 ref"与"畸形 ref 在构建期被拒"）。

**Qwen3.8"完全可用"的深度核验（2026-09-11，不烧 GPU 能查的全部查了）**

> **硬证据**：用本机 `e:/Kaggle/_cfg/` 里**真实的 `config.json` + `model.safetensors.index.json`**（早期会话留下的同一份资产）逐项核对，不是依赖网页摘要：
> * `architectures = ['Qwen3_5ForConditionalGeneration']`，`model_type = qwen3_5`
> * `layer_types` 计数 = **48 × `linear_attention` + 16 × `full_attention`**（64 层，`full_attention_interval=4`）→ **§1.9 的 KV 公式是精确的，不是估计**
> * `num_attention_heads=24`、`num_key_value_heads=4`、`head_dim=256`、`hidden_size=5120`、`vocab_size=248320`、`max_position_embeddings=262144`、`mtp_num_hidden_layers=1`
> * 索引 1606 个权重条目 / 66 分片（dataset 形式）；前缀分布 `model:1583 · mtp:22 · lm_head:1`
> * **`model.visual.*` 有 333 个键 → 视觉塔确实在权重里** ✓（我们每回合注入棋盘图像，多模态必须可用）；`language_model_only=false`
> * `quantization_config`：fp8 e4m3 / dynamic / `modules_to_not_convert` 含视觉塔与线性注意力状态（`A_log`/`conv1d`/`dt_bias`）→ 与 §1.9 的"16 层才吃 KV"一致


| 检查项 | 结论 | 证据 |
| --- | --- | --- |
| HF 上游存在 | ✅ `Qwen/Qwen3.8-27B-FP8`，**Apache-2.0**，7.47M 下载 / 781 赞，2026-08-13 发布 | HF API |
| 架构 | **`Qwen3_5ForConditionalGeneration`**（Qwen3.8 建立在 Qwen3.5 架构家族上；多模态 + 混合注意力 + MTP） | config.json |
| **vLLM 0.19.0 支持** | ✅ 该**精确架构名在 v0.19.0 支持列表**（多模态模型表）——正是我们 wheelhouse 钉死的版本 | vLLM v0.19.0 `supported_models.md` |
| 量化 | FP8 e4m3、`weight_block_size [128,128]`、dynamic activation（标准方案，compute capability > 8.9；RTX Pro 6000 是 Blackwell ✓） | config.json |
| chat 模板 | **`enable_thinking` 仍受支持** ✓；**`reasoning_effort` 默认 `xhigh`**（社区实测最优档，我们**自动**就在最优档）；`preserve_thinking` 默认 true（与启动行一致） | chat_template.jinja 逐行核读 |
| 工具调用格式 | `<tool_call><function=..><parameter=..>` —— 与启动行的 **`qwen3_coder`** 解析器精确匹配 ✓ | chat_template.jinja |
| Kaggle 资产完整性 | ✅ 31 文件无缺失（见上表） | Kaggle API 逐页 |
| 社区实证 | 该**同一资产 + 同一 wheelhouse** 被 Duck 系公开 notebook 实际服务并拿到 LB 2.23；大量 fork | Discussion 735662/732854 |

**意外之喜（对第一杠杆的重大利好）**：Qwen3.8 是**混合注意力**——64 层中只有 **16 层全注意力**（每 4 层一组），其余 48 层为线性注意力（常数状态，不吃 KV）。KV 每 token ≈ 16×2×4×256×1B ≈ **32 KB**，约为同规模稠密 64 层模型的 **1/4** → 同样显存可容 **~4× 的 KV token**，并发与上下文都直接受益。**这个模型在架构上就是为高吞吐推理设计的，与我们的第一杠杆完全同向。**

**MTP 决定**：checkpoint 自带 1 层 MTP 头（`mtp.safetensors`）。vLLM 可用 `--num-speculative-tokens` 启用投机解码换吞吐，但社区明确把 MTP 列为**方差来源**之一。**决定：确定性提交档保持 MTP 关闭**；如要测，作为独立 arm 单独测（`--num-speculative-tokens` 会改变逐请求种子的可复现性边界）。

**已接线的采样档**：`LOCAL_ANALYZER_REASONING_EFFORT`（默认空 = 模板默认 xhigh，**不发送该键**；显式设 `low/medium` 才发送）——供未来做"低思考换回合数"的吞吐 arm，并有单测保证"空值绝不静默降档"。

**尚未验证（必须 GPU）**：真实挂载路径解析、Qwen3.8 相对 3.6 的实际增益、KV 实测占用。**接线完成 + 本机可验证部分全绿 ≠ 已证明更强。**

### 杠杆 2｜吞吐：把每回合 140 s 压到 ≤60 s

* 现状：已开 prefix caching，`--max-model-len 65536`；但**未钉 `max-num-seqs`**，KV cache 未显式配置。
* 证据（GPT-OSS-120B 在 RTX 6000 上的健康值，可直接对照）：模型加载 ~74 s、**KV 15.86 GiB = 462k tokens（fp8）**、25 并发下 **~830 tok/s**、agent 回路 **~90% prefix-cache 命中**。
* 要做：`--kv-cache-dtype fp8`、钉 `--max-num-seqs 24~32`、`--gpu-memory-utilization` 显式、图像 upscale 与上下文预算一起定（**每加 token 就是少动作**：实测"每个动作 +17% token → 动作数 -54%"）。
* 期望：每局回合数 57 → 120+，**覆盖与深度同时翻倍**。

### 杠杆 3｜回合生产率：零动作断路 + 每关投注/放弃控制律

* 现状：`governor.py` 已有零动作断路、blind 断路器、host probe、batch cap；`schedule_mode="budget"` 已有请求预算调度（`base=15`，`max=400`，`min=10`）。
* 缺口：**没有"关卡级/整局级放弃"**——目前只有 grant 用尽才 park，等于"时间到了才停"。
* 要做（BCEA，§1.3 的控制律落地）：
  1. 每关记录 `a_k`、进度事件、墙钟消耗；
  2. 若连续 N 回合无动作 → 强制注入**一个**判别性动作（已有雏形）；
  3. 若某关 `a_k` 超过"该关视觉复杂度的期望量级"的 2×，且无具体计划 → **整局放弃**，把 grant 归还调度器（不删 session，保留 parked 语义）；
  4. 关号越高（k 越大）允许越长的投注，因为 `k/W` 越大 —— 这正是目标函数说的。

### 杠杆 4｜确定性：逐请求种子（本版已落地，见 §3）

* 现状：`LOCAL_ANALYZER_TEMPERATURE=0.6, top_p=0.95, top_k=20, SEED=-1` → **完全无种子**。
* 方差来源：未播种采样 + **continuous batching 改变 RNG 消费顺序**。
* 做法：vLLM 支持**逐请求 `seed`**；把它派生自**纯逻辑标识**（游戏 slug、动作号、回合内请求序号、本局已发请求数）→ 与并发/批处理完全解耦。
* 效果：同一 notebook 重跑得到同一轨迹；retry 因计数器前进而拿到新种子（不会自我复读）。
* **为什么这对金牌是直接收益**：终选只能靠"期望值 + 稳定性"挑（Private 分不可见），σ 越小、P(金牌) 越高（在 μ 已高于金牌线的前提下）。

---

## 3. 本次已落地（CPU 可验证）

| 项 | 位置 | 证据 |
| --- | --- | --- |
| 确定性逐请求种子 | `inference/agent/tool_agent.py`：`_stable_seed`、`_LOCAL_ANALYZER_SEED_MODE`、`ToolAgent._resolve_request_seed`、`_chat_completion(request_seed=...)`、`analyze` 调用点 | `testbed/test_reproducible_seed.py` **13 项断言全绿** |
| 三种模式 | `ARC3_ANALYZER_SEED_MODE=off/fixed/deterministic`（提交档默认 `deterministic`） | `off` → payload 里**没有** `seed` 字段，行为与 V8 完全一致（有专门断言） |
| 与调度解耦 | seed 只由 `state_path.stem` 推导，**不读同级文件**（同级文件数会随游戏结束而变） | 测试项 "seed ignores sibling files" |
| 种子真正到达请求体 | 端到端断言：patch `requests.post`，检查 `payload["seed"]` | 测试项 "deterministic seed reaches the request body" |
| 运行档快照 | `inference/framework/kaggle.py` 的 `setup_env` + `run_profile.json` | 嵌入脚本 `compile()` 通过；记录模型/vLLM 参数/seed 模式/采样/视觉/是否 rerun |
| 分数分解工具 | `testbed/score_decomposition.py` | 在 3 个真实 run 上产出 §1.5 的表 |
| 决策目标正确性 | 本地 `taaf/diagnostics.py::_arc_partial_score` 与官方 `arc_agi/scorecard.py` **逐字一致**（含 cap 与未完成关处理） | 源码对照 |
| 回归 | 全部 CPU 单测 | **59 passed**（WSL，Python 3.12 + arcengine） |

**本机可用的 CPU 验证通路（重要基础设施）**：WSL `Ubuntu-22.04` 内已有 `arc3-gold/.venv`（Python 3.12.14 + `arcengine` + `arc_agi`，无 torch/vllm）。
* `_wsl_test.sh` → 全量单测（59 passed）
* `_wsl_decomp.sh RUNDIR...` → 分数分解
* `testbed/replay.py` → 零 GPU 驱动**未修改的** solver（真实离线引擎 + 录制 transcript）

> 未做（明确留给 GPU 期）：跨关认证固化、BCEA 放弃控制律、Qwen3.8 换型、vLLM 参数钉死、animation/vision 标度 A/B。**不假装已经完成。**

---

## 4. 泛化性闸（实现前必过，永久规则 2）

| 闸 | 判据 |
| --- | --- |
| 无游戏身份特征 | 所有新逻辑只允许读：关号、动作号/动作签名、棋盘差分、进度事件、墙钟/请求余额。**禁止** `game_id` 表、颜色常量、坐标模板、公开局轨迹。 |
| 无公开局剧透 | 不把"25 局公开集"的任何统计写入策略或记忆。Chollet 明确：公开 25 局是 **demonstration set，不是 training set**。 |
| 机制留出集 | 用 NVIDIA `dream-team` 的 25 个 Game-Creator 生成局（与官方 `environment_files` 同格式，`e:/Kaggle/arc3-gold/ood/`）做 **只做闸门、不调参** 的 OOD 评估。 |
| 分层评估 | ① 公开 25 局（开发，允许看）；② OOD 25 局（闸门，不调参）；③ Kaggle 隐藏（1 次/天）。任何改动必须在 ① 配对不劣、且 ② 不劣。 |
| 方差纪律 | 主指标是**配对的** per-level 到达数与 `a_k`，不是均值。单次 Public 涨跌 <2 分**不能**判定改动好坏（0.4 的噪声 sd）。 |
| 反污染测试 | 人为注入公开局颜色/布局统计 → OOD 上升即判定为 Shake-up 受害者，否决。 |

**Shake-up 受益者的充分条件**（保留 V8 的正确部分）：
零游戏身份特征 · 识别语言是组合算子 · 每局从通用先验开始 · 硬回放优先于计费动作 · 停止看"有没有具体计划"而不是"T 回放是否 100% 准"（Tycho `sk48`：转移完美、314 动作、0 关）。

---

## 5. 合规红线（新增两条，均为官方原文）

* 禁止多账号、队外私享、手标 hidden；**队伍上限 8 人**（mostik.ai 被质疑 12 人的争议仍在，别碰）。
* **评测断网**：禁止外部 API 系统（GPT/Claude/…）。模型必须本地加载。
* 获奖须**开源完整方案**（不只是权重）：CC0/MIT-0 为首选，第三方组件至少 Apache-2.0/GPLv3。
* Milestone #2 = **2026-09-30**；里程碑名次按**截止时快照**，公开 notebook 会立刻被大量 fork 提交拉低名次 → 若要拿里程碑，最后一两小时再开源。
* 禁用公开游戏源码特化、按"哪局好"事后切模型。
* `environment_files` 只用于**本地公开局**仿真；隐藏局只给 gateway，**没有**本地引擎可 deepcopy（这是 occam 那类纯符号方案无法直接搬的原因）。

---

## 6. GPU 额度恢复后的唯一实验序列（每周额度只够 1–2 次决定性测量）

顺序锁死，不许跳：

1. **Save & Run（不 Submit）**：第一格断言 GPU 是 RTX Pro 6000（历史上被误发过 P100、导致数分钟后不明错误）；审计附件（wheelhouse lock、model `config.json`/`tokenizer.json`/safetensors 分片数）；vLLM `/v1/models` 硬超时 + 一次极小 completion smoke；写 stamp 文件。
2. **吞吐剖面（不 Submit）**：固定模型，扫 `max-num-seqs ∈ {8,16,24,32}`，测 **TTFT / 每回合墙钟 / 每局回合数 / 每动作 token**。目标是"每局回合数最大化"。
3. **EXP-G1（地板）**：Qwen3.6-27B 基线，`seed_mode=off`。
4. **EXP-G2（模型换代）**：Qwen3.8-27B-FP8，其余不变。看公开 25 局的**已通关卡数**与 `a_k`。
5. **EXP-G3（确定性）**：同配置跑两遍，`seed_mode=deterministic`。**必须观察到两次轨迹一致**；若不一致，说明还有非逻辑性随机源，先修再谈提交。
6. **EXP-G4（BCEA 放弃律）**：开/关对照，看"总已通关卡数"与"零动作率"。OOD 25 不劣才留。
7. 只有 3–6 全绿、OOD 不崩、且本地真实均值估算 ≥ 7 量级，才允许花一次 Submit。

**档位与命令（已接线，无需改代码）**

| 想测什么 | 环境变量 |
| --- | --- |
| Qwen3.8 换代（EXP-G2） | `ARC3_KAGGLE_MODEL_PROFILE=qwen3.8`（自动改用 Kaggle Model `foysalemonshanto/qwen3-8-27b-fp8-repacked-v1`，并停挂 Qwen3.6 dataset） |
| 确定性档（EXP-G3） | `ARC3_ANALYZER_SEED_MODE=deterministic`（已是提交档默认）；`off` 回退旧行为 |
| 吞吐钉参（EXP-G1b） | `ARC3_KAGGLE_VLLM_EXTRA_ARGS="--kv-cache-dtype fp8 --max-num-seqs 32 --gpu-memory-utilization 0.92"` |
| Governor active（EXP-G4） | `ARC3_GOV_SHADOW=0`（默认即 active；replay 才用 1） |

**一次 run 里必看的两行日志**：`MODEL AUDIT OK: N indexed shard(s) all present` 与 `RUN PROFILE {...}`（后者含模型、vLLM 参数、seed 模式、是否 rerun），用于事后把分数差异归因到**已知改动**而不是猜测。

**同时必查（一次 run 里顺手打印，零额外成本）**：`environment_info.baseline_actions` 在隐藏局是否可用（Discussion 687655 声称可用、739801 说会为空，**结论未定**）。若可用，只把它当**投注/放弃的预算信号**——绝不用来按关硬编码解法，并先在 OOD 上验证其泛化中性。

---

## 7. 终选策略（Private 唯一目标）

* 终选 2 个提交按 **期望真实均值 + 稳定性** 选，**禁止**按 Public 最高分（那是选择噪声上偏的提交 = Shake-up 受害者）。
* 由于 Private 分在原始运行时就锁死且不可见，两次提交等同于两次独立抽样 → **降 σ 是纯收益**。
* 保留一个"稳"的提交（确定性档、无实验性开关）与一个"冲"的提交（最新模型 + 全部健康开关）。

**成功判据（诚实边界）**

* Private 金牌线预计 ≈ 5.5–6.5（大量队伍 40–100 次提交把 Public 抬到 5 附近，其真实均值只有 3–5）。
* 要有 ≥75% 金牌概率，真实均值需 **≥7**（V7 蒙特卡洛：μ=7→P≈0.76，μ=8→0.83）。
* 当前**没有**任何 live 27B 证据 → **没有**金牌把握 → 按永久规则 3/10，**不上传、不提交**。

---

## 8. 立即执行清单

按 §1.7 的量化优先级排列：

1. [x] 逐请求确定性种子 + 单测（13 断言）+ 接入提交档。
2. [x] 运行档快照 `run_profile.json`（模型 / vLLM / seed 模式 / 采样 / 视觉 / 是否 rerun）。
3. [x] `testbed/score_decomposition.py`：把损失拆成"深度 vs 效率"（§1.5）。
4. [x] `testbed/hazard.py` 复跑 + `testbed/depth_model.py`：把 hazard 转成分数灵敏度（§1.6/§1.7）。
5. [x] WSL CPU 验证通路打通（64 单测全绿；`_wsl_test.sh` / `_wsl_decomp.sh` / `_wsl_py.sh`）。
6. [x] **Qwen3.8 核实与接线**：确认 Kaggle 上已有完整资产（无需下载/上传）；`model_sources` 管线 + `ARC3_KAGGLE_MODEL_PROFILE` 档位 + 模型完整性审计；`test_kaggle_model_profile.py` 22 断言全绿。
7. [ ] **吞吐（排名 1，+5.47）**：在 vLLM 启动行钉 `--kv-cache-dtype fp8`、`--max-num-seqs`、`--gpu-memory-utilization`；用 `throughput_budget.py` 把参数换算成预期回合数与预期分，避免盲调。
8. [ ] **回合生产率（排名 2，+5.36）**：shadow 剖面已测（零动作率 54.5%、Governor 触发外科手术式）；下一步是把 Governor 开成 active 并在真实 trace 上对照。
9. [ ] 提交前自检脚本：GPU 断言、**模型附件审计**、parquet 列名/形状校验、vLLM smoke、soft deadline、`KAGGLE_IS_COMPETITION_RERUN` 分支、**单 Scorecard** 校验。
10. [ ] 清理无用的旧产物。

> 在 GPU 额度恢复前，任何"本地能跑通就跑通"的结论都**不能**当作 Private 金牌证据。这一点 V9 不改。

---

## 9. 2026-09 全球成果的检索、评估与集成（2026-09-14）

### 9.1 检索到的成果（原文级）

| 系统 | 成绩 | 关键机制 |
| --- | --- | --- |
| **GPT-6 Astra · Provider Adapter** | **99.9%**（Semi-Private） | **请求间保留不透明推理状态 + compaction**；在 167 个双方都解出的配对上比 Standard **快 3.66×、少用 49% tokens** |
| GPT-6 Astra · Standard | 62.7% | 只能携带"自己选择保留的笔记" |
| **NVIDIA AVO** | **100%**（25 公开环境） | **持久记忆** + **监督者**（停滞检测→重定向）+ **执行接地验证** |
| **Prime Agent（RLM）** | **95.5%** | 上下文**外置为环境** + 程序化分解 + 递归自调用 |
| RLM 论文 | — | 相对 compaction **+26%**、相对 CodeAct-with-subcalls **+130%**，成本相当 |

**NVIDIA 官方明确声明**：30%→100% **不是**受控消融、**不可**直接比较（模型族同但推理设置/系统/评测口径不同）。已如实记录，不当因果证据。

### 9.2 与我们的实测缺口对齐（这是本节的核心证据）

Astra 官方逐环境数据中 Standard harness 崩塌的环境，**与我们实测卡住的环境完全重合**：

| 环境 | Astra Standard | 我们（录制基线） |
| --- | --- | --- |
| G50T | 0.0% | 1/7 关，2.74 |
| BP35 | 2.2% | 1/9 关，0.36 |
| TU93 | 6.7% | 2/9 关，4.04 |
| LF52 | 10.9% | 1/10 关，1.82 |
| SK48 | 21.1% | 1/8 关，2.78 |
| SU15 | 41.6% | 1/9 关，2.22 |
| SC25 | 47.6% | 2/6 关，12.61 |

**两个独立来源指向同一诊断：瓶颈是 harness 在长时程中丢失已建立的理解，而不是模型看不懂。**

### 9.3 集成：Experiment 8 —— 结构化上下文驱逐（T1+T2）

`tool_agent.py` 原先是**纯按时间截断最旧整块** —— 正是 Astra Standard harness 的行为。改为 CWL 式（arXiv:2606.11213）**按可恢复性驱逐**：

* **T1**：超预算时，先把旧 **tool 载荷**替换为自描述 stub（`{"elided": true, "chars": n, "recover": "...", "excerpt": 前 160 字}`），**保留配对的 assistant `tool_call`** → 请求仍合法、因果链（试过哪些动作、顺序）不丢；然后再退化为丢整块。
* **T2**：把内联窗口参数化（`ARC3_PERSISTENT_HISTORY_TURNS`、`ARC3_TOOL_ELIDE_KEEP_TURNS`）；最近 N 轮（活跃工作集）**永不**触碰。
* 全程**确定性、零 LLM 调用** → 不增 token、不增延迟、不引入摘要幻觉。
* 开关：`ARC3_CONTEXT_POLICY=cwl|legacy`（默认 `cwl`），已烘焙进 setup 并写入 `run_profile.json`。
* 回归测试 `testbed/test_context_policy.py` **16 断言全绿**，锁死四条不变量：API 配对完整、因果链保留、活跃工作集不动、`legacy` 等价旧行为。

### 9.4 集成：命名服务档位（官方 recipe，零手敲参数）

vLLM 官方 recipe 对本架构家族（`recipes.vllm.ai/Qwen/Qwen3.5-27B`，即 Qwen3.8 的架构）给出**明确的延迟/吞吐取舍**：

> 低并发、延迟敏感 → **MTP-1 投机解码**，并**关闭 prefix caching**；高并发 → 开 prefix caching、不用 MTP。

据此新增 `ARC3_VLLM_PROFILE`：

| 档位 | 内容 |
| --- | --- |
| `legacy`（默认） | 历史启动行（prefix caching 开） |
| `low_latency` | `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` + `--max-cudagraph-capture-size 256` + **关闭** prefix caching |
| `throughput` | prefix caching 开、无 MTP |

**为什么 MTP 对我们是高价值**：实测每请求 3.5–6.5k 输出 tokens、~166 s/请求，**延迟几乎全部是解码**；MTP-1 直接压 TPOT。
**为什么加 cudagraph 上限**：官方记录混合（gated-delta-net）checkpoint 会触发 `assert num_cache_lines >= batch`（默认捕获 512 > mamba cache）。
**代价**：MTP 会改变 token 流 → 与"逐请求确定性种子"的边界要重新验证；且投机 token 占 KV、高并发下吞吐退化。**因此它是一个独立实验臂，不是默认。**

### 9.5 其他已评估、暂不实现的项

| 项 | 结论 |
| --- | --- |
| `--language-model-only`（跳过视觉塔） | 官方推荐用于省显存，但我们**每回合注入棋盘图像**，多模态是 Tufa 验证过的主要增益来源 → **不用** |
| 递归自调用（RLM 核心） | 与 Kaggle 9h 预算 + 本地 27B 成本模型冲突；且我们的沙盒已具备"上下文外置"（`history`/`transitions`），T2 是同一思想的廉价形式 |
| AVO 的 supervisor | 我们已有 `Governor.progress_stalled`；AVO 的增量是"重定向到替代策略"，列为下一步候选 |
| 前沿 API 模型路线 | 评测断网 + 规则禁止 → 不可用；其分数不可作为我们的目标值 |

---

## 10. Experiment 10：关卡边界的目标再推导（2026-09-16）

### 10.1 评分公式的硬算术：金牌不可能靠第 1 关达成

由 §1 的官方公式 $\text{score}_g=\min\!\left(\frac{\sum_{k\le m}k\,s_k}{\sum_{k\le L}k},\ \frac{\sum_{k\le m}k}{\sum_{k\le L}k}\cdot100\right)$，**若某局只通第 1 关**，其分数上限即 $100/\sum_{k\le L}k$。用 25 个公开环境的真实关卡数算出的天花板：

| 情形 | 均分天花板 |
| --- | --- |
| **全部 25 局只通第 1 关**（$s_1=100$） | **3.52** |
| 同上，每关都吃满 115 上限 | **4.05** |
| 全部 25 局各通 2 关 | **10.57** |

**金牌线 ≈5.05 > 4.05 ⇒ 深度（第 2 关及以上）是数学上的强制条件，不是优化项。**

### 10.2 实测：算力买来了覆盖，买不来深度

| | Run B (`C=12`) | Run C (`C=25` + fp8 KV) |
| --- | --- | --- |
| 均分 | 1.79 | **2.38** |
| 聚合吞吐 | 208 tok/s | **310 tok/s**（+49%，预测 293 被验证） |
| 通 1 关以上 | 10/25 | **16/25** |
| **通 2 关以上** | **3**（ft09/lp85/tu93） | **3**（ft09/lp85/ar25） |

**+49% 算力把 10 局变成 16 局拿到第 1 关，深度一局未增。** 且 Run C 中 **13 局已推进到第 2 关却解不开**。

### 10.3 根因（代码级、可证伪）

ls20 的第 1 关解出后，模型写下：

```
Cross-level notes (certified mechanics):
- Goal: collect the white 3px key (W), then enter the black box -> level completes.
```

而 `_update_summarized_knowledge_from_step_summary` 在关卡边界**清空了 `goal_model`**，却**按设计保留 `cross_level_notes`**（本意是携带*机制*）。于是**目标**从那个"永不清空"的块里活过了边界，被 harness 在新关卡每一轮重新注入。

**修正一个我自己的误判**：跨关目标迁移并非普遍（ar25/cn04/r11l 照搬，re86/sb26/bp35 会重新推导）。真实失败是**形成了看似合理但无法判别的目标假说**——而 `cross_level_notes` 的保留机制在放大它。

### 10.4 实现（两部分，主机侧、确定性、零额外 LLM 调用）

* **(a) 目标断言剥离**：`_strip_goal_assertions()` 在边界剔除 `cross_level_notes` 中的目标型语句，保留机制型语句；块标签改为 `Cross-level mechanics (goal assertions are removed at a level boundary)`。
* **(b) 再推导协议**：`_goal_rederivation_lines()` 在模型为本关提交新 `Goal model:` 之前，于 world-model 块**之外**注入强制协议——要求 **(1) ≥2 个与当前棋盘一致的候选目标；(2) 每个候选给出"能区分它们的唯一观测/动作"；(3) 本轮就执行该判别观测**。提交新 `Goal model:` 即退役协议；上限 `ARC3_GOAL_REDERIVATION_TURNS=3`，避免永久占用回合预算。
* **开关**：`ARC3_GOAL_REDERIVATION=1|0`（默认 1），已烘焙进 setup 并写入 `run_profile.json`。
* **回归**：`testbed/test_goal_rederivation.py` **32 断言全绿**，含一条结构性断言（协议必须真的被 `_build_user_prompt` 调用）——因为"已实现但未接线"是本项目已踩过的坑。

### 10.5 全量满血校验（推送前）

| 项 | 结果 |
| --- | --- |
| 嵌入 PYSETUP heredoc 编译 | **OK**（22,999 字符） |
| 残留占位符 | **none** |
| 全部旋钮烘焙 | `GOAL_REDERIVATION=1`、`TURNS=3`、`CONTEXT_POLICY=cwl`、`MAX_OUTPUT=8192`、`MAX_CONSECUTIVE_TIMEOUTS=2`、`SMOKE=0`、`SEED_MODE=deterministic` |
| vLLM 启动行 | fp8 KV / max-num-seqs / prefix caching / max-model-len / profile 全覆盖 |
| 全量 CPU 单测 | **86 passed**（78 → 86） |

### 10.6 推送：`taaf-arc3-e-full`

```
Passes: 1; concurrency: 25; waves: 1     ← 单波，无波次截断
Max runtime per game: 520.00 minutes     ← 用满 9h 会话上限
AUTO args: --kv-cache-dtype fp8 --max-num-seqs 32
ARC3_GOAL_REDERIVATION=1 / TURNS=3
```

**为什么不启用 MTP（`low_latency`）**：vLLM 官方 recipe 对本架构家族明确给出取舍——**低并发/延迟敏感 → MTP-1 且关闭 prefix caching；高并发 → 开 prefix caching、不用 MTP**。我们在 C=25（高并发）+ 6k 前缀，recipe 指向后者。且 MTP 会改变 token 流，与"逐请求确定性种子"的边界需重新验证。**故按官方推荐不启用，保留为独立实验臂。**

### 10.7 待裁决

**深度是否随墙钟增长**，是 e-full 运行要回答的唯一问题。上界（独立尝试模型：20 → 90 次第 2 关尝试）与下界（固着模型：B→C 未增深度）相差 2.7 倍，分别对应 **≈5.4（金牌）** 与 **≈3.9（不足）**。预计均分区间 **3.9 – 5.4**。

---

## 11. 三次自我修正 + 满血验证运行（2026-09-17）

### 11.1 e-full 结果：深度确实随墙钟增长

| | Run B (2.2h, C=12) | Run C (2.2h, C=25) | **Run E (8.3h, C=25)** |
| --- | --- | --- | --- |
| 均分 | 1.785 | 2.381 | **5.260** |
| 动作/局 | 34.8 | 58.2 | **150.8** |
| 通 ≥2 关 | 3 | 3 | **7** |
| 通 ≥3 关 | 0 | 0 | **2** |
| 通 ≥4 关 | 0 | 0 | **2** |

**下界模型（固着，≈3.9）被证伪，上界模型成立。** 但注意：`xhigh` + 25 局 + 8.3h 在本机最优只是 5.26，**与金牌线 5.05 几乎重合**——没有余量，所以下面的每一条修正都直接决定成败。

### 11.2 修正一：KV 容量我算错了 4.4 倍

我用 harness 的推算（`kaggle.py:689`，`kv_budget = vram×util − weights − overhead`）给出 **1,810,913 tokens**。**引擎自报的是 415,520 tokens**（`GPU KV cache size`，fp8）。以引擎为准。

### 11.3 修正二：每序列上下文我估错了约 4 倍

我按"prefix cache 保留"模型估约 40K tokens/序列。**由 `KV% × 容量 ÷ Running` 反推的真实值是 2,410（初期）→ 11,238（末期）**（末期膨胀来自保留块，因为 prompt 本身实测只涨 ×1.03）。

**推论反转**：上下文**不是**主要瓶颈，`PERSISTENT_HISTORY_TURNS=30` 也不是问题所在。我先前"缩短 prompt 是最大杠杆"的判断**降级**，保留旋钮但不作为主要手段。

### 11.4 修正三：探针没验证任何东西——**不要用短探针验证长运行**

`taaf-arc3-probe1`（12 分钟）**25 局全部 `cancelled:0:0:0.0`，每条 trace 只有 1 条 `experiment` 记录，0 条 LLM 请求**。26B FP8 模型加载 + harness 初始化就吃掉整个窗口，全局 deadline 在第一次请求前取消全部游戏。

**教训（可复用）**：模型加载 + 初始化 ≈ 10 分钟，**任何探针必须先预算这段时间**；否则"启动成功"会被误读为"可达性已验证"。

### 11.5 并发决策：**不要去追 C=110**

`testbed/size_the_run.py`（新）用实测引擎事实扫描并发。$B$ 同时抬高吞吐（摊薄每步权重读取）与注意力成本（$32\text{KB}\times B\times\bar C$），**最优是一个宽平台而非尖峰**：

| 每序列上下文 | KV 允许并发 | 最优 B | 折算分 |
| --- | --- | --- | --- |
| 11,238（实测末期） | 36 | **30** | 7.68 |
| 6,000 | 69 | 68 | 8.03 |
| 4,000 | 103 | 80 | 8.54 |

**B=22–80 全在 7.4–8.5 之间，我们已选的 C=25 本身就在最优区内。** 而 110 序列在末期上下文下需 1.24M tokens KV，**超出容量 3 倍**，所以波次不可避免——**竞争运行的价值不来自并发，而来自智能体杠杆与上下文收缩**。

### 11.6 满血验证运行 `taaf-arc3-f-verify`（2.2h，25 局，单波）

因探针未测到任何东西，MTP 是否加载、真实吞吐、真实 P(acting)/E **全部仍是未知**，而这三项正是竞争投影的全部依据。故推送一次**足够长到能让请求真正发生**的满血运行：

| 杠杆 | 值 | 实测动机 |
| --- | --- | --- |
| **MTP-1** | `PROFILE=low_latency` | `--speculative-config {"method":"mtp","num_speculative_tokens":1}` + `--max-cudagraph-capture-size 256`（**该值正是为规避 gated-delta-net 上 vLLM `assert num_cache_lines >= batch` 而设**，实现里已有） |
| **思维预算** | `MAX_OUTPUT=2048` | thinking 3,152 tok/req → 2,048 |
| **探索批** | `GOV_EXPLORE_BATCH_MIN=2` | e-full 的 3,739 个动作**全部 `batch_size==1`**，列表式批一次未用 |
| **认证路径批** | `GOV_EXECUTE_PLAN_BATCH=1` | 解除"不要把路径当批下发"的自缚 |
| **停损** | `GOV_ABANDON_STALL=1` | 预算转向"有回报的关卡" |
| 其余 | 与 e-full 完全一致 | 单变量归因 |

**推送前闸门**：**129 项单测全绿**；preflight **0 失败**；其中决定性的两条——"**0 个旋钮会在 Kaggle 上静默 no-op**"、PYSETUP 编译 23,960 字符无残留占位符。烘焙逐项复核：`low_latency` / mtp-1 / cudagraph 256 / fp8 / max-num-seqs 32 / batched-tokens 16384 / GOAL_REDERIVATION=1 / KEEP_REASONING_TURNS=2 / CONTEXT_POLICY=cwl / SMOKE=0 **全部确认落在部署包内**。

### 11.7 它要回答的三个问题

1. **MTP 是否真的加载**（vLLM 日志中的 speculative 统计）；不加载则本臂作废，须回退 `PROFILE=''`。
2. **真实 P(acting) 与 E** —— 这两个值此前是**目标值而非实测值**，是投影中最大的不确定量。
3. **批处理与停损是否真的触发**（trace 里的 `batch_size>1` 计数、abandon 事件）。

**诚实边界**：本次仍是 Save&Run。竞争提交须待 09-19 额度刷新（+30h）后跑 110 局满 9 小时运行，且**只有在 P/E 实测改善后**才动用提交次数。

---

## 12. 跨领域深挖 + 计分货币 + Experiment 16（2026-09-18）

### 12.1 排行榜现实（CLI 直取，非网页猜测）

```
1  Tufa Labs              18.81     ← 我们 fork 的上游仓库作者
2  Daniel Franzen         11.59
3  NVARC3                 11.04
5  Tong Hui Kang           8.72
13 Fususu                  6.91
16 Matija Ludvig           6.18
20 i want to go lab        5.57
```

**3123 队；我们排名 1112；$850,000；截止 2026-11-02。**

`e-full` 的 **5.26** 大致对应第 21–25 名；Featured 赛制金牌约前 10–16 名，**当前门槛 6.2–6.9 且还会涨**。**⇒ 我们差约 3–4 倍，且"5 分"远不够。**

### 12.2 计分公式的官方原文（**我方推导全部正确**）

技术报告（arXiv 2603.24621v2）与引擎源码（`arc_agi/scorecard.py`）一致：

$$S_{l,e}=\min\!\left(1.15,\ \frac{h_{l,e}}{a_{l,e}}\right)^2,\qquad
E_e=\min\!\left(\frac{\sum_{l\le k}w_l}{\sum_{l\le n}w_l},\ \frac{\sum_l w_l S_{l,e}}{\sum_l w_l}\right),\quad w_l=l$$

**三条此前不知道的硬事实：**

1. **每关有 5× 人类基线的动作预算**（超限终止）。⇒ 超过 5× 的关卡得分 $<0.04$，是纯浪费。**我实测 Kaggle 的 `arc_agi` 并不强制此上限**（EME 在 ft09 用 5,065 个动作、基线仅 43），**故须自施纪律**。
2. **135 环境 = 25 公开 + 55 半私有 + 55 完全私有**；公开集只是**演示**，官方明令**永不承认公开集分数**；私有集**刻意 OOD**（ARC-AGI-1/2 已被前沿模型事实性过拟合）。⇒ **公开 25 局的调优不迁移。**
3. **难度来自"机制组合"**：每环境**第 1 关是教程关**，后续关卡要求**累积并整合**前面学到的概念。⇒ **跨关卡迁移就是设计好的难点轴。**

**⇒ 真实人类基线（引擎 `baseline_actions`，25 局全部取到）**：`vc33 [7,18,44,...]`、`ft09 [43,12,23,...]`、`sp80 [39,58,25,...]`。
**门槛：$s_k$=100 需 1.0× 人类；$s_k$=5 需 ≤4.4× 人类。** 而暴力搜索是人类基线的约 100 倍。

### 12.3 参考实现（三个开源/公开方案）

| 方案 | 机制 | 结果 |
| --- | --- | --- |
| **PRO-LONG**（2607.20064） | **所有事件追加进一个日志，用代码检索；日志不进 prompt** | 对配对基线 **+18 分**；公开集 **97.4% best@2** |
| **Prime Agent**（2608.23552，开源） | 持久 IPython REPL（中间值**不占**上下文）+ 版本化持久状态（notes/memories/**可执行 skills**/subagent specs） | **RHAE 30% → 95.5%**；仅给环境接口 + 一份自 PRO-LONG 改编的自主提示词，**不施加任何策略** |
| **Rodionov 消融**（2607.15439） | 四变体对照 | **模型能力 >> 变体差异**；**"验证"在全部设置排第一**；简化 4 中赢 3；**"世界模型必须可执行"不成立（纯文本反超）** |

**三者共同指向一条原理：给智能体一个持久的、可用代码寻址的外部状态，让它自己检索与构造工作流——而不是把状态塞进 prompt，也不是销毁它。**

**关键约束**：**评测期间禁止联网** ⇒ **不能用 API 模型**，只能用单卡本地开源模型（`Duck` 上游用 Qwen 3.6 27B FP8 得 1.60）。**⇒ harness 是唯一可控变量。**

### 12.4 Experiment 16：加性外置替代破坏性压缩

**修正了一个此前写错的假设。** elision 的 stub 原文说"re-run a query in the sandbox: history / transitions / previous_frame still hold this data"——**这对工具载荷是错的**：那些全局量只有网格与动作，从不含工具输出。**所以被 elide 的分析结果是真的丢了**，恢复只能靠重新推导（一次请求）或重新观测（**一个计分动作，且平方惩罚**）。

**实现**（`inference/agent/event_log.py` + 沙箱 + `tool_agent`）：

* **`EventLog`**：追加式、有界（默认 4000 条 / 单条 20000 字符）、可持久化到 `<session>_events.log.jsonl`；`get` / `search`（子串或正则）/ `recent` / `stats`；**索引淘汰后仍可从文件读回**；查询有总字符预算，不能灌爆上下文。
* **沙箱新增 `log` 对象**，走与 `action` 相同的 JSON-Line IPC（宿主中介，沙箱不碰文件系统）；禁用时该名字**不出现**，命名空间与旧行为完全一致。
* **压缩改为外置**：`_elide_recoverable_tool_results` 现在先调 `recorder` 把完整载荷写入日志，stub 携带 `seq` 与 `recover: log.get(<seq>) …`。无日志时 stub 明说"环境历史**不**含此数据"，不再给错误指引。
* **烘焙**：`ARC3_EVENT_LOG=1`、`ARC3_EVENT_LOG_MAX_ENTRIES=4000`，写入 `setup_env` 与 `run_profile.json`。

**闸门**：**139 项单测全绿**（129 → 139，新增 43 条断言，含真实沙箱 IPC 往返与"载荷逐字往返"不变式）；preflight **0 失败**；**0 个旋钮会静默 no-op**；**0 个未替换占位符**。

**为什么它应当提升分数**：恢复一个事实由"重新观测"（计分动作）变为"读取"（免费）。按 $\min(1.15,h/a)^2$，动作数下降一半 = 该关分数 4 倍。这是**直击计分货币**的改动，且零 GPU 成本。

### 12.5 修正后的优先级

| # | 动作 | 证据 |
| --- | --- | --- |
| 1 | **加性外置日志**（已实现） | PRO-LONG +18 分 |
| 2 | **宿主整批执行已验证路线**（解除默认文案 "do not dump this path into the env as a batch" 的自缚） | 模型内搜索免费；环境内搜索计费 |
| 3 | **自施 5× 动作纪律** | 官方规则；超 5× 得分 <4% |
| 4 | **验证优先**（保留并前置 `world_model_host`） | 消融：验证全设置第一 |
| 5 | **MDL 简化重构** | 消融：4 中赢 3 |
| 6 | 重新评估本地模型选择 | Tufa 归因：可解性 ∝ 模型能力 |
| — | **不做**：移植 Occam（实测 0.0015）、追 C=110（KV 不允许）、公开集游戏特定调优（私有集 OOD） | |

### 12.6 接线缺陷（两个都是"实现了但运行拿不到"）

**① `log` 没有任何提示告知模型** —— 日志建成即死代码。修：`EVENT_LOG_ADDENDUM` 写进系统提示（仅在沙箱真的暴露 `log` 时），并把它表述为**检索习惯**而非新义务（收益是更少的环境动作）。核心一句：**"读取免费；重算要一次工具调用；重新观测要一个计分动作，而分数是相对人类动作数的平方。"**

**② 系统提示与 Governor 直接矛盾** —— `WORKSPACE_ADDENDUM` 无条件写着 "do not dump that plan into the environment as a batch"，而 `ARC3_GOV_EXECUTE_PLAN_BATCH` 打开时 Governor 又要求整批执行。**于是宿主算出的免费模型内规划，被提示禁止批量下发，每个动作都要一次 LLM 往返。** 修：改成单一变量、两种措辞（`PLAN_EXECUTION_BATCH_LINE` / `_CONSERVATIVE_LINE`），由 `governor.config.execute_plan_batch` 决定——**与 Governor 同源，二者永不可能不一致**。

**③ 过程中我自己踩了同一个坑两次，都被闸门拦下**：
* 在 `tool_agent` 模块级读 `ARC3_GOV_EXECUTE_PLAN_BATCH` —— 它是**走 pickle 的 Governor 旋钮**，模块级读取在 Kaggle 上恒为默认值。**`check_baked_knobs.py` 报出 "1 knob would silently no-op"**，已改为只读 `governor.config`（唯一真值源）。
* `_event_log_disabled` 赋值在 `_system_prompt` 构建**之后** → **15 项测试失败**。已调整顺序。

**闸门（逐项实测）**：**143 项单测全绿**；preflight **0 失败**；**0 个旋钮会静默 no-op**；**0 个未替换占位符**。两条新不变式单独锁死（`test_prompt_wiring.py`）：**提示不得与 Governor 矛盾**、**不得承诺沙箱里不存在的对象**。

**§12.5 第 2 项的实质进展**：矛盾已消除，模型现在被明确要求**把已认证的计划一次性批量执行**（安全网是 `world_model_halt`——第一步不符即中止该批）。

### 12.7 Experiment 17：认证世界模型的 MDL 简化

**修正一个判断**：§12.5 第 4 项（"验证优先、宿主执行"）的**实质收益已被第 2 项捕获**——矛盾消除后模型会把已认证计划一次性批量执行，这正是"宿主执行"要的那份；剩余的增量很小。所以真正缺的是第 5 项。

**实现**（`governor.py`）：`world_model_simplify_lines(report)`，仅当 `step_fn` **已认证（φ1）**且转移数 ≥ `simplify_min_steps` 时发出，按 `simplify_every_steps` 限流（`_wm_simplify_at` 为 0 表示"本关未问过"，**不受限流**——这一点写错会让规则永不触发，测试抓住了）；接入 `world_model_lines`（并有结构性断言防止"未接线"）。

**为什么瞄准深度而非整洁**：技术报告明确"后续关卡要求累积并整合本环境中先前学到的概念"。所以真正损失关卡的是**记住了当前棋盘坐标、到下一关就预测不出任何东西的 `step_fn`**。因此措辞必须是 MDL 形状的：**同样的认证，更少的特例**——明确要求删除棋盘专有常量/硬编码坐标/一次性分支，用对象与关系陈述规则，并保留重放通过。

**闭环**：模型重写 `step_fn` → 工作区变化 → `absorb_snippet` 清空 `_wm_cache_key`/`_wm_fn` → 强制重新认证。**所以"简化"必然被验证，不能靠声明。**

**闸门**：**150 项单测全绿**（143 → 150，新增 21 条断言，含限流、开关单变量、reset 重新武装、以及**"它真的被 `world_model_lines` 调用"**的结构性断言）；三个新旋钮确认经环境变量到达 Governor；preflight **0 失败**；**0 个静默 no-op**。

---

## 13. 反向工程 LB-9：模型不是瓶颈，我们多加了 260KB（2026-09-18）

### 13.1 拿到顶级 entry 的真实源码

`kaggle kernels list` 找到公开分支生态，`kaggle datasets download` 拿到 **LB-9 entry 实际运行的求解器源码数据集**（`jakobbrggen/taaf-kaggle-source-anim-20260807-anim`，公开，竞赛规则要求共享代码开源）。其 `preamble.txt`：

```
HarnessSolver(label='duck-harness', model='local', analyzer_timeout=900.0,
              max_runtime_s_per_game=7920.0, concurrency=28,
              hard_noop_guard=True, animation_awareness=True)
```

**⇒ LB-9 = Qwen 3.8-27B-FP8 + 同一 harness 血统。模型不是瓶颈。** Tufa 的里程碑获胜者用的更旧（Qwen 3.6-27B-FP8）。

### 13.2 尺寸对比暴露的事（必须如实记录）

以共享文件为基准（`action_names`/`noop_guard`/`runtime_state`/`vision_context`/`animation`/`segmentation`/`tools/*`/`utils/*` **逐字节相同**）：

| 文件 | LB-9 | 我们 | 差 |
| --- | --- | --- | --- |
| `governor.py` | **不存在** | 81,781 | **+81,781** |
| `tool_agent.py` | 108,927 | 160,745 | +51,818 |
| `solver.py` | 56,820 | 89,589 | +32,769 |
| `kaggle.py` | 17,688 | 43,429 | +25,741 |
| `epistemic_core.py` | 不存在 | 20,208 | +20,208 |
| `observation_digest.py` | 不存在 | 18,998 | +18,998 |
| `goal_procedure.py` | 不存在 | 13,965 | +13,965 |
| `milestone_library.py` | 不存在 | 12,902 | +12,902 |

**⇒ 我们在共享血统之上多加了约 260KB，LB-9 一个都没有，而它到 LB-9。这些机制从未被隔离验证过。** 且 §12.6 已发现其中一处（batch 文案）自我矛盾。

**注意口径**：我们 5.26 是**公开 25 局**，LB-9 的 ~9 是**隐藏集**，**不可直接比较**。可比的是：Duck 基线的公开集成绩 1.60 vs 我们 5.26。所以结论只能是"这些机制**不是必需**"，不能是"它们有害"。

### 13.3 三个有依据的免费杠杆（本轮实现）

1. **`max-model-len` 65536 → 32768**（LB-9 与最高赞公开分支都用 32K）。实测每序列上下文只有 2,410→11,238 tokens，65K 有 6–27 倍冗余；而 `max_model_len` 正是 KV 容量的除数（415,520/11,238 ≈ 37 序列）。**砍半 → 并发上限翻倍，零成本。** 已改为 `ARC3_VLLM_MAX_MODEL_LEN` 驱动。
2. **`concurrency` 25 → 28**（LB-9 的值）。
3. **MTP 深度 1 → 可调**（最高赞分支用 **3**，且声明"只改服务层、agent 未动"）。绑定成本是每步一次全量权重读取（≈27GB FP8），故第二个/第三个被接受的 token 近似免费。已改为 `ARC3_MTP_TOKENS` 驱动，默认仍为 1。

**⚠️ 一处需要回退的**：`LOCAL_ANALYZER_MAX_OUTPUT`——LB-9 是 **0（不设上限）**，而我在 f-verify 里设成了 2048。**这条应回到 0 并单独 A/B**，不该混进满血版。

### 13.4 LEAN arm：让"机制值不值"可被判定

新增 `LEAN=1` 启动档，一个开关把全部机制关掉（`governor=0 digest=0 goal_redev=0 wm_plan=0 milestone=0 event_log=0 context_policy=legacy`），复现 LB-9 那种精简配置。**每个旋钮仍可单独覆盖**，所以它是单变量 A/B 而不是二选一。

### 13.5 判定工具：`testbed/ab_compare.py`（这是此前真正缺的东西）

分数是**上限 × 效率**两项相乘，单个数字无法说明是哪一项动了：

$$E_e=\min\!\Big(\underbrace{\tfrac{\sum_{l\le k}w_l}{\sum_{l\le n}w_l}\cdot 100}_{\text{完成度上限（只由深度决定）}},\ \underbrace{\tfrac{\sum_l w_l S_{l,e}}{\sum_l w_l}}_{\text{效率}}\Big)$$

工具逐局打印两个轴、并给出裁决。**效率轴用引擎的真实逐关人类基线**，逐关动作数从运行自己的 `artifacts/*_events.jsonl` 补齐（记分卡的摘要行只有总量，卡片里只有图）。

**它立刻产出一个重要事实**：e-full 与 c-conc25 在**通关关卡上的动作数只有人类的 38%–67%**，即**比人类更高效**；而 ft09 的 47.619 恰为 4/6 关的上限 $10/21\times100$。**⇒ 上限在起作用，效率已足够，墙纯粹是深度**——与 §12.1 的拆解独立互证。

**闸门**：**153 项单测全绿**（150 → 153）；启动脚本语法与**两个 arm 的默认值逐一验证**；服务层默认值经实测生效（`max_model_len=32768`、MTP 深度 3、无环境变量时回落 1）；preflight **0 失败**；**0 个静默 no-op**。

---

## 14. NVFP4 服务臂（带硬闸）+ CPU 停滞兜底（2026-09-18）

### 14.1 NVFP4：**做满能验证的部分，不能验证的部分硬设闸**

**已探明**：检查点是 `RadixArk/Qwen3.8-Flash-Next-NVFP4`（Kaggle model `keithtyser/qwen3-8-flash-next-nvfp4`，另有 4 个公开 W4A4 镜像）。但它的 runtime **是一个 7.9GB 的 OCI 镜像**（`vllm/vllm-openai:qwen38-flash-next`，以 Docker layer 形式装在 `keithtyser/qwen38-flash-next-vllm-nvfp4-runtime-v1` 里），因为该检查点的 **FP8 PLE 层需要定制 vLLM 构建**——而我们的 wheelhouse 是 `vllm==0.19.0`。

**⇒ 只换权重、不换 runtime，会加载一个本地 vLLM 服务不了的检查点。** 这正是本项目反复踩的"看起来做了、实际不会工作"。

**实现**：`ARC3_MODEL_ARM`（`''`/`fp8` 默认 | `nvfp4`）+ 选中的模型源与 served name（`solver._default_kaggle_model_source` 改为 arm 感知）+ 该分支自己的服务参数（32K / 8K batched tokens / 8 seqs / 关 prefix caching）。**硬闸**：选 `nvfp4` 而未设 `ARC3_NVFP4_ACK=1` 时 **preflight 直接 FAIL**，并指名缺失的 runtime 与原因。实测：

```
[FAIL] serving arm 'nvfp4' is not runnable as configured -- ARC3_MODEL_ARM=nvfp4 needs
       the FP8-PLE-compatible vLLM runtime, which ships only inside the dataset
       keithtyser/qwen38-flash-next-vllm-nvfp4-runtime-v1 as a 7.9 GB OCI image. ...
```

**⇒ "满血"在这里的正确含义是：路修好、且走不通时会响，而不是假装走通了。**

### 14.2 Experiment 18：CPU 停滞兜底

**为什么它是对的，而"暴力搜索"是错的**（这两者必须区分开）：
* 动作按平方计费 ⇒ **穷举求解器绝不能做主路径**（实测：独立 Occam 得 **0.0015**）
* 但**已经得 0 的关卡不可能更差**，而完成它有两件被计分奖励的后果：**抬高该局的完成度上限**，以及**解锁下一关（权重 $k$）**
* 而**深度是实测的墙**（+8.0 vs 效率 +0.92）⇒ **为解锁深度而付动作是唯一值得的付法**
* LB-9 那个分支自己写明的下一步正是这件事

**实现**（`governor.py` + `tool_agent.py`）：`wants_cpu_fallback()` 要求**已消耗 ≥60 动作且停滞信号成立**（`progress_stalled`/`novelty_stalled`/盲目判定），**每关至多一次**；`_cpu_stall_fallback()` 在宿主侧执行、**零 LLM 调用**、上限 `cpu_fallback_budget=40` 动作：
1. **扫一遍本关从未试过的有效动作**（"没按过"是计分下最贵的未知）
2. **只有真的改变了棋盘的动作用于链接**（无效动作链是浪费的定义）
3. 遇**关卡完成 / 游戏结束 / 棋盘签名重复**即停

**默认关闭**（新机制 + 会花动作）。**闸门**：**162 项单测全绿**（153 → 162，新增 24 条断言），含"**它真的被 `analyze` 调用**"的结构性断言、"每关只触发一次 / 新关重新武装"、以及"nvfp4 未确认必被拒"；preflight 默认 arm **0 失败**、`0 个静默 no-op`。

### 14.3 决定：**保留 FP8**，并把 FP8 配置对齐 LB-9

**决定不换 NVFP4**，依据：LB-9 用的就是 `Qwen/Qwen3.8-27B-FP8`；Tufa 里程碑获胜者用更旧的 Qwen 3.6 FP8；**那个 NVFP4 分支自己写"未能复现获奖结果"**；消融说模型能力 >> 变体差异 ⇒ 4-bit 降质的代价可能大于吞吐收益；且它要替换整个 vLLM 环境，**而额度稀缺（1.29h / 09-19 +30h / 截止 11-02）**。

**NVFP4 的实质收益（权重缩到约 1/4，正对我们"每步一次全量权重读"的瓶颈）有一个不动权重的解法：MTP。** 但**存在耦合**：该分支是 **NVFP4 + MTP-3 + 只开 8 个 vLLM 序列**——**小批是刻意的**，大并发会抵消投机收益。故 MTP 深度必须作为**配对参数**整组测，不是单开关。

**FP8 对齐 LB-9 的两处**：`gpu-memory-utilization 0.90 → 0.92`；**前缀缓存保持开启**（撤销 f-verify 的关闭）。

### 14.4 两处修正（我自己引入/说错的）

**① 一个真实缺陷**：启动脚本用 `${EXTRA---…}`（`-`）而非 `${EXTRA:--…}`（`:-`）——**调用方传 `EXTRA=""` 时默认值不生效，fp8 KV / max-num-seqs / batched-tokens 会静默消失**（而 fp8 KV 实测价值 1.49× 吞吐）。已修，并端到端验证三种语义。**这类"空值吃掉默认值"正是本项目反复踩的静默失败。**

**② 我上一轮的推理错了，收回**：我说"`max_model_len` 从 65K 砍到 32K ⇒ 并发上限翻倍"，并把"关前缀缓存"的理由也挂在窗口上。**都错。** `max_model_len` 只作为 harness 自身 `concurrency_estimate` 的**规划除数**；真实约束是**每序列实际上下文（末期 11,238）**，它在 32K 或 65K 下都远未到顶，所以并发上限一直是约 37。**窗口改动的价值是余量与对齐已验证配置，不是并发**；而前缀缓存的保留压力与窗口无关。
**⇒ 我已把这两条错误写进代码注释里保留，而不是删掉**——理由写错会传染，留着才能防止再次推导出同样的错误结论。

---

## 11. e-full 结果与**竞赛预算重判**（2026-09-17）

### 11.1 e-full 实测：深度确实随墙钟增长

`taaf-arc3-e-full`（C=25，8.34h，`EXP_MIN=520`）**本地均分 5.260**。

| | Run B (2.2h, C=12) | Run C (2.2h, C=25) | **Run E (8.3h, C=25)** |
| --- | --- | --- | --- |
| 本地均分 | 1.785 | 2.381 | **5.260** |
| 动作/局 | 34.8 | 58.2 | **150.8** |
| 通 ≥2 关 | 3/25 | 3/25 | **7/25** |
| 通 ≥3 关 | 0 | 0 | **2** |
| 通 ≥4 关 | 0 | 0 | **2**（ft09 4/6、lp85 4/8） |

**§10.7 的裁决：深度确实随墙钟增长**（3 → 7 局），我原先的"固着下界模型"被证伪。墙钟实测 **206 h / 25 局 = 8.24 h/局**（单波）。

逐关 `a_k/h_k`（1.00 = 人类持平）显示**前两关已普遍优于人类**：ft09 **0.12 / 0.58 / 1.22 / 0.93**、ar25 **0.47 / 0.32**、vc33 **0.71 / 0.44 / 0.77**。14 个有进展的局中 **12 个已 100% 打满其关卡数对应的理论 cap**。

缺口分解：现状 5.260 → 效率修满 6.184（**+0.924**）→ 覆盖修满 7.752（**+1.568**）→ 再深一关 **9.64（+4.38）**。

### 11.2 **重判：竞赛预算比本地紧 4.4 倍**

**代码级确认**（`taaf/kaggle/taaf_kaggle_run.ipynb`）：真实竞赛 rerun 走

```python
if true_submission:
    os.environ.setdefault("ARC_BASE_URL", "http://gateway:8001/")
    os.environ.setdefault("OPERATION_MODE", "competition")
    ...
    bm.games = _competition_games()   # 用 gateway 枚举的竞赛环境替换烘焙的 25 局
    bm.n_passes = 1
```

**提交路径本身完整正确**（含 600 s gateway 就绪等待与 fail-fast）。但同时：

* **官方**（`_disc/684898`）："your agent will play against a **new set of 110** semi-private and private games."
* **Chollet 本人**（`_disc/739047`）："the set of public ARC 3 games is called **demonstration set** not **eval set**... **much easier**."
* **社区**："**Offline levels don't predict the leaderboard — only submit to measure.**"

而 `_wave_count = ceil(games / concurrency)` ⇒ **110 局共享同一个 9 小时，每局预算被稀释 110/25 ≈ 4.4 倍**。

$$\text{requests/game}=\frac{\text{agg tok/s}\times\text{runtime}}{\text{tokens/request}\times N_{\text{games}}}$$

**`testbed/competition_budget.py` 的换算是决定性的**（用实测 310 tok/s、3,692 tok/请求、2.42 动作/请求）：

| | requests/game | 动作/局 | 折算分数 |
| --- | --- | --- | --- |
| **110 局（竞赛）** | 22.9 | 55.4 | **2.433** |
| 25 局（本地同预算） | 100.7 | 243.7 | 7.381 |

**"本地看着像 7.4、竞赛实际 2.4"——这个差值就是自欺的完整来源。** 社区报告的 `本地 11.04 → LB 2.71`（比值 4.07 ≈ 4.4）正是同一稀释效应，**不是分布漂移**。

**⇒ e-full 的 5.260 不构成金牌证据。** 竞赛相关区间是 **Run C 量级（2.4）**，而且因 eval 集更难，实际只会更低。

### 11.3 重判后的唯一杠杆：每请求 tokens

在 $N=110$ 与 9h 都固定的前提下，$|\text{score}| \propto (\text{agg}\times\text{runtime}\times\text{动作/请求}/(\text{tokens/请求}\times N))^{0.749}$：

| 只改一件事 | requests/game | 折算分数 |
| --- | --- | --- |
| 现状 | 22.9 | 2.433 |
| **思考压到约 1/2（−1,846 tok）** | 45.8 | **4.089** |
| **思考压到约 1/3（−2,461 tok）** | 68.6 | **5.539** |
| 吞吐 +50%（MTP 等） | 34.3 | 3.297 |
| 吞吐 +100% | 45.8 | 4.089 |
| 两者并用 | 68.7 | **5.540** |

**这推翻了 §1.8 引用社区"xhigh > low"得出的"保留 xhigh"结论**：那条实测是在**演示集预算**下做的（墙钟充裕）；竞赛预算下权衡翻转。（诚实标注：砍思考的**质量代价未测**，这正是待做的实验。）

**另一个未利用的乘数**：`动作/请求 = 2.42`。若每回合能多执行动作，是**直接乘数**，且不损推理质量。

### 11.4 校准后的实验协议（省额度）

令 25 局运行的每局预算等于竞赛：

$$2.12\text{M tokens} \div 310\ \text{tok/s} \approx 6{,}830\ \text{s} \approx \textbf{1.9 h}$$

**即"25 局 + C=25 + ~2h"就是竞赛的可校准模拟器**——正是 Run C 的配置（2.04h、623 请求、24.9 请求/局）。**因此今后所有优化实验按 2h 设计，而不是 8–9h。**

### 11.5 三因子模型：两个从未被量化的乘数（2026-09-17 trace 实测）

kernel log 与 transcripts 未下载成功，但 `artifacts/*_events.jsonl`（25 局完整逐步骤 trace，9.5 MB/局）提供了更直接的数据。**traces 的 `counters` 记录与 kernel log 交叉验证通过**（Run C：`requests=616` 对日志 `623`、`actions=1456` 对 scorecard 一致）。

**正确模型是三因子相乘**：

$$\text{actions}=\text{requests}\times \underbrace{P(\text{acting})}_{37.5\%}\times \underbrace{E[\text{actions}\,|\,\text{acting}]}_{4.01}$$

| 因子 | Run C | Run E | 说明 |
| --- | --- | --- | --- |
| requests | 616 | 2,501 | ∝ 预算 ÷ 每请求 tokens |
| **P(acting)** | **45.8%** | **37.5%** | **37–46% 的请求只观察不行动** |
| **E[动作\|acting]** | **5.16** | **4.01** | 批量分布 `{1: 3739}` —— **从不使用列表式批量调用** |
| actions | 1,456 | 3,763 | |

**这两个因子提高动作数而不消耗推理深度**，而且评分公式规定"未完成关卡上烧掉的动作不计分"——**所以在未攻克的关卡上激进批量几乎是免费的**。这是本项目迄今找到的**最干净的杠杆**（对比：砍思考 88% 有质量风险）。

### 11.6 竞赛折算与杠杆表（三因子模型）

`testbed/competition_budget.py`（全部用实测常数）：

| | requests/局 | 动作/局 | 折算分 |
| --- | --- | --- | --- |
| **基线（110 局）** | 22.9 | 34.4 | **1.537** |
| 思考压到 ~1/2 | 45.8 | 68.8 | 2.738 |
| 思考压到 ~1/3 | 68.6 | 103.2 | 3.836 |
| **P(acting) → 0.60** | 22.9 | 55.1 | **2.274** |
| **E[动作\|acting] → 8.0** | 22.9 | 68.7 | **2.732** |
| 吞吐 +100% | 45.8 | 68.8 | 2.738 |

**结论：没有任何单一杠杆能到金牌（≈5.05），必须组合 2–3 个。** 且以上是**上限**（用演示集标定的幂律），eval 集更难。

### 11.7 旋钮可达性审计：修掉一个静默陷阱

`testbed/check_baked_knobs.py` 审计"哪些旋钮真能到达 Kaggle 内核"。**两条投递路径**：

* **path 1（pickle）**：`HarnessSolver` 的构建期字段。`solver.py:1118` 明确把整个 `GovernorConfig` 在启动 shell 里捕获后 pickle，**所以全部 30 个 `ARC3_GOV_*` 旋钮都能到达内核**（我一度误报它们全部缺失，核查后自我纠正）。
* **path 2（setup_env）**：`framework/kaggle.py` 里 `__NAME__` 占位符 → 写入 `TAAF_KAGGLE_SETUP_ENV` → 内核进程导入时读取。

**查出 7 个真实缺口**（会在内核里静默回退默认值，使调参变成不可观测的空操作，且全在关键路径上）：

`ARC3_KEEP_REASONING_TURNS`、`ARC3_OBS_DIGEST`、`ARC3_OBS_DIGEST_MAX_OBJECTS/MAX_ACTIONS/KEEP_PROMPTS`、`ARC3_TOOL_ELIDE_MIN_CHARS`、`ARC3_TOOL_ELIDE_EXCERPT_CHARS`

**已修复**：烘焙进 setup_env + 写入 `run_profile.json`。验证结果：**未烘焙旋钮 0 个**、PYSETUP 编译通过无残留、**全量单测 92 passed**（86 + 6）。

### 11.8 提交前自检：波次陷阱的量化

`testbed/preflight.py` 把"静默烧掉预算"的错误变成推送前的失败。核心是 `plan_budget()` 纯函数：

```python
waves = ceil(games / concurrency)
effective_window = min(per_game_cap, budget / waves)
```

**它能捕获的具体错误**（同一套配置，仅游戏数不同）：

| 场景 | waves | 每局实际窗口 | 浪费 |
| --- | --- | --- | --- |
| 25 局（e-full 配置） | 1 | 520 min（8.67h） | 0% |
| **110 局（竞赛）同配置** | **5** | **104 min（1.73h）** | **80% 的声明上限永远无法使用** |

自检还覆盖：竞赛 rerun 路径（环境替换、gateway fail-fast、仅允许 level reset）、旋钮可达性、PYSETUP 编译与占位符、GPU 断言/附件审计、配额充足性。**`testbed/test_budget_plan.py` 19 断言锁死波次算术。**

### 11.9 Experiment 11：探索期条件批量化（2026-09-17）

**动机**：trace 实测 `batch_size` 在 3,739 个动作上**恒为 1**（从不使用列表式 `action([...])`），E[动作|acting] 仅 4.01，而 62.5% 的请求不执行任何动作。竞赛每局仅约 23 次请求，因此**转换率**而非分数幂律才是约束。

**关键论证（来自评分公式本身）**：$s_k=(h_k/a_k)^2$ 只在游戏**最终通关**的关卡上计入分数。**在从未通关的关卡上花费的动作完全不进入分数。** 所以在无认证计划的探索期，宽批量几乎免费；而一旦有可信计划，动作就直接变成被惩罚的 $a_k$。

**实现**：`GovernorConfig.explore_batch_min`（`ARC3_GOV_EXPLORE_BATCH_MIN`，默认 `0` = 与之前逐字节一致）。规则**有条件**：
* 仅当本关**尚无认证 claim** 时发出；
* **每关最多一次**（`_batch_advised_level` 守卫），不会变成常驻提示噪声；
* shadow / disabled 时静默；
* 文案明确要求"有可信计划后立即缩小批量并重新观察"。

**回归**：`testbed/test_exploration_batching.py` **23 断言全绿**，双向锁死（关闭时逐字节一致 / 开启时含全部关键条款）。**全量单测 100 passed**。

> 诚实标注：这是一条**未测的假说**。它的依据是评分公式的结构性事实 + trace 实测的转换率，但"宽批量是否真的提高每局动作数而不损害质量"必须由 A/B 回答。

---

## 12. 实验协议（额度恢复后立即执行）

**统一使用竞赛模拟器**：25 局 + `C=25` + `EXP_MIN≈120`（≈2h）→ 每局约 23 次请求，与竞赛 110 局同预算。**每次实验约 2h 额度，而非 8–9h。**

**统一测量**（全部由 `testbed/trace_analysis.py` 从 trace 直接读出，不依赖 kernel log）：
`actions/game`、`P(acting)`、`E[actions|acting]`、喷洒率、max-level 分布、host counters。

| 臂 | 环境变量 | 目标因子 | 预期 |
| --- | --- | --- | --- |
| **A0 基线** | 全默认 | — | 复现 Run C 的 2.381（校准用） |
| **A1 强制行动** | `GOV_NOACT_SOFT=1 GOV_NOACT_HARD=2` | **P(acting)** | 0.375→0.6+，折算分 ≈2.27 |
| **A2 探索批量** | `GOV_EXPLORE_BATCH_MIN=8` | **E[动作\|acting]** | 4.0→6+，折算分 ≈2.4 |
| **A2b 计划批量** | `GOV_EXECUTE_PLAN_BATCH=1` | **E[动作\|acting]** | 见 §13.9，目标 15+ |
| **A3 组合** | A1 + A2 + A2b | 三者 | 折算分 ≈3.5+ |
| **A4 思考预算** | `REASONING_EFFORT=medium` | tokens/请求 | 需与 A3 组合后再评 |

**决策规则**：先跑 A0→A1→A2 确立单变量效应（各 2h）；若 A2 有效则把 A3 作为下一轮默认；**只有当 A3 在模拟器上稳定越过金牌线（≈5.05 折算）后，才设计并推送竞赛提交**（110 局、`CONC` 按 `plan_budget` 重新算、`PER_GAME_MIN = EXP_MIN/waves`）。

**推送前必须**：`bash _wsl_preflight.sh` → **0 failure**（含配额充足性）。

---

## 13. 跨领域研究成果综合：目标数字、独立佐证、与 Experiment 12（2026-09-17）

### 13.1 用算术先定出目标，再去检索（避免漫无目的的搜索）

若 Public LB 榜首 ≈11.04，而 110 局共享 9 小时（每局约 23 次请求），则由 §11.5 的幂律反推：

$$11.04 = 0.0808\,a^{0.833}\ \Rightarrow\ a \approx 356\ \text{动作/局}\ \Rightarrow\ \frac{356}{23} \approx \textbf{15 动作/请求}$$

**而我们的实测是 4.01。** 这意味着顶级队伍**每回合执行一整个计划段**，而不是"一步一观察"。**这个数字成了本次跨领域检索的靶心。**

### 13.2 社区深度分析（与上述算术独立吻合）

`_disc/690676`：

> "The reason why humans excel in the games is **we do not search in action space. We do not even search in state space. The planner searches in the sortie space or milestone space.**"
> "They do not say 'move left', 'move right' in their solution plan. They say go to forge change shape, go to palette, paint, then rotate and go to door. **Planning happens at very sparse synthesis.**"
> "**Until the perceiver and scientist subset and re-present the pixel world into a state space, efficient game learning/planning/execution is impossible.**"

### 13.3 通用 LLM Agent 侧的既有工作（提供机制词汇与去风险）

| 成果 | 可迁移机制 |
| --- | --- |
| **GoalAct**（清华） | 全局规划 + **分层执行** |
| **SkillX**（ICML 2026） | 从自身轨迹自动蒸馏**三级技能库**（planning / functional / …） |
| **Subgoal-driven Framework**（arXiv:2603.19685） | 显式推理期规划 + **里程碑奖励** |
| **WorldEvolver**（EMNLP 2026 Findings） | 情节记忆（对真实转移做检索式模拟）+ 语义记忆（从预测-观测不匹配提炼规则）+ **选择性先见（过滤低置信预测再注入）**；模型与 agent 全程冻结，只改部署期上下文 |
| **Constraint Before Control**（`_disc/727505`） | **三元逻辑 required / forbidden / irrelevant**；"intelligence is not maximal exploration, it is **disciplined narrowing**"；假设/证据/**行动授权**分离 |

**诚实标注**：`727505` 的作者自报结果很弱（0.17）且承认复杂版本败在工程兼容性上——**其概念有价值，但不可当作已验证的方案**。

### 13.4 代码级发现：**harness 自己在限制批量**

`governor.py` 的 `archive_plan_lines` 原文（改动前）：

```python
"CERTIFIED RETURN PATH (host, observed controllable transitions only; "
"do not dump this path into the env as a batch; first step may be a host probe): "
```

这条路径来自 `CertifiedArchive.from_trace`——**每一步都已在当前可控签名下被观测为有效**。而指令却明确禁止批量执行。**这是安全考虑，但它同时是低转换率（4.01）的一个具体、可定位的成因。**

### 13.9 Experiment 12：整段认证路径一次执行

**实现**：`GovernorConfig.execute_plan_batch`（`ARC3_GOV_EXECUTE_PLAN_BATCH`，默认 `False` = 逐字节一致）。开启时指令变为：

> "Execute this whole path now as a single `action([...])` call with N actions — do not spend one request per step. **The host stops the batch automatically if the environment stops matching the certified model.**"

**安全论证的转移**：安全性不再来自"拒绝批量"，而来自已有的 **`world_model_halt`（ExecuteChecked）**——残差认证的 `step_fn` 一旦与环境不符就中断批量。**"board UNKNOWN 则忽略并实验"的逃生口在两种模式下都保留。**

**回归**：`testbed/test_plan_batch_execution.py` **17 断言双向全绿**；**全量单测 106 passed**（100 → 106）。

### 13.10 三条可迁移但尚未实现的想法（按价值排序）

1. **里程碑子程序库**（`690676` + SkillX + GoalAct）：宿主从已观测转移中抽取"宏观状态变化点"作为里程碑，把达成它们各自的动作序列存为**子程序**，规划器在里程碑空间组合。**这是把 4.01 → 15+ 的系统性做法**，而 Experiment 12 只是它的第一步（复用单条已观测路径）。
2. **选择性先见**（WorldEvolver）：按覆盖率/置信度**门控** `world_model_plan` 的注入，低置信时不注入以免误导。我们已有 `FitReport`，成本低。
3. **三元记账**（`727505` 的 irrelevance）：当前只区分"变/不变"（二元）。应区分**被否证 / 无关 / 未决**——一个因在该状态非法而无变化的动作，与一个合法但无关的动作，含义不同，混为一谈会导致过度泛化的禁令。

---

## 14. Experiment 13：里程碑子程序库（2026-09-17，已完整实现）

### 14.1 唯一必须定义正确的量

里程碑必须是**对智能体移动不变、对世界变化敏感**的量。三种候选：

| 候选 | 对移动不变？ | 对世界变化敏感？ | 判定 |
| --- | --- | --- | --- |
| 像素差分 | ✗ | ✓ | **不满足** |
| `structure_signature`（已有） | ✗（其 docstring 自述"移动的智能体仍会改变签名"） | ✓ | **不满足** |
| **物体清单签名（本实现）** | **✓** | **✓** | **采用** |

$$\text{milestone sig} = \text{sorted multiset of }(\text{color},\ \text{pixels})\ \text{over components, HUD 掩掉}$$

* 智能体移动 → 颜色与像素数不变 → **签名不变** ✓
* 拾取钥匙 / 削去墙 / 障碍消失 / 智能体重塑 → 条目增减或尺寸变化 → **签名改变** ✓

**完全与游戏无关**：模块中不出现任何颜色、物体类型或 game id。

### 14.2 实现（`inference/agent/milestone_library.py`）

* `inventory_signature(grid, residual)`：FNV-1a 摘要，每步骤算一次且只用于比较。
* `Subroutine(name, src, dst, actions, level)`：一条被观测到的"里程碑→里程碑"动作序列。
* `MilestoneLibrary`：
  * `sync(level, trace, residual)` —— **增量且幂等**（按 level 记高水位）。Governor 每回合都调用，因此幂等性是硬要求。
  * `plan(src, targets, max_len)` —— 里程碑图上的 **BFS**，返回最短已观测链；**无链时返回 `None`**（调用方必须去探索而不是猜）。
  * `frontier()` —— 到达过但从未离开的里程碑（未探索处）。
  * 同一 `(src,dst)` **保留更短的路线**；库有界（`max_subroutines`）。
* Governor 规则 13：`milestone_lines()` 注入库内容与组合路线，并指示**一次 `action([...])` 执行整条路线**。开关 `ARC3_GOV_MILESTONE_LIBRARY`（默认 `1`）。

**纯宿主侧、确定性、零 LLM 调用**——符合 WorldEvolver（EMNLP 2026 Findings）"只修订部署期记忆、模型与 agent 冻结"的原则。

### 14.3 回归

`testbed/test_milestone_library.py` **27 断言全绿**，其中最关键的三条是定义本身：`signature is invariant to moving`、`changes when an object vanishes`、`ignores residual cells`（HUD 抖动不得每帧制造里程碑）。另含幂等性、BFS 链、`None` 语义、更短路线替换、有界性。

### 14.4 顺带修掉一个真实不一致

`world_model_lines` 与 `archive_plan_lines` **带有同一句 `"do not dump as a batch"`**，但 Experiment 12 只改了后者。而前者的计划来自**认证 `step_fn` 内的宿主 BFS**——用宿主已经成功复现过的模型算出来的——可信度只会更高。**已统一到同一开关**，并断言"未认证模型不注入任何计划"这一**选择性先见**不变量（它本就存在于 `_world_model_refresh`，但此前无测试锁定）。

### 14.5 关于"选择性先见"与"三元记账"的诚实结论

* **选择性先见：已实现，无需新增。** `_world_model_refresh` 在 `not report.phi1` 时直接不产出计划，`FitReport.prompt_line()` 也已按要求分叉。我**只补了断言**把它锁死，而没有添加重复代码。
* **三元记账：边际价值低。** `Claim.status` 已是 `certified | broken`，且"未被检验"由**缺席**表达——即 a 存在与否本身就构成第三态，`record_certifications` 只在实际 `failed > 0` 时才置 `broken`。剩下的唯一二元处是 `blind_waste` 的"变/不变"计数，改动它会影响盲动断路器的既有标定，**风险大于收益**。已记录为可选，不实现。

### 14.6 验证汇总

| 项 | 结果 |
| --- | --- |
| 全量 CPU 单测 | **120 passed**（106 → 120） |
| 里程碑库断言 | **27** |
| Experiment 12 断言 | **25**（含世界模型路径与选择性先见两条） |
| 启动脚本 | OK，23 个 export |
| **GPU 额度** | **未动用**（剩 3.27h，09-19 刷新 +30h） |

**接下来的实验顺序（V9 §12）**：A0 基线 → A1 强制行动 → A2 探索批量 → **A2b 计划批量** → A3 组合，各约 2h，全部在竞赛模拟器上。**里程碑库默认已开**，其效果会同时体现在 A0 与后续各臂。

---

## 15. 用官方人类基线重算可达上限，并据此实现止损（Experiment 14，2026-09-17）

### 15.1 我此前的"143 动作/局"是外推，官方基线给出的是**硬边界**

§11 的幂律只用 2 个点拟合。改用**官方逐关人类基线 `h_k`**（就在 `benchmark.json` 里）后，$s_k=\min(115,(h_k/a_k)^2\cdot100)$ 与 $\text{score}_g=\min(\sum k s_k/\sum k,\ (\sum_{k\le m}k/\sum_{k\le L}k)\cdot100)$ 可以直接解出**给定动作预算下的最优深度与分数上限**：

| 动作/局 | 分数上限（人类同水平） | 中位深度 |
| --- | --- | --- |
| **34** | **2.32** | 1 |
| **54** | **3.87** | 1 |
| 80 | 8.70 | 1 |
| 110 | 13.59 | 2 |
| 143 | 20.28 | 2 |
| 300 | 49.92 | 5 |

真实基线样本：`ft09 [43,12,23,28,65,37]`、`vc33 [7,18,44,61,131,34,152]`、`dc22 [59,102,67,98,324,578]`（min 6 / 中位 60 / max 578）。

> **硬结论：竞赛给的 ~34–54 动作/局下，即使完美发挥（人类同水平），分数上限只有 2.3–3.9 ——金牌在算术上不可能。**

**⇒ 金牌的唯一路径是提高"动作/局"。** 金牌 5.05 对应的预算约 **60 动作/局**（54→3.87 与 80→8.70 之间插值），有余量则需 **≥100**。**这个门槛比我之前说的 143 低得多，因为它是公式 + 官方基线算出来的，不是外推。**

### 15.2 止损的离线标定（75 局 / 3 次运行的真实 trace）

`testbed/abandon_calibration.py` 直接从 trace 的 `level` / `level_completed` 估计经验风险率：

| 关卡 | 尝试 | 通关 | **通关中位动作数** | p90 | P(通关 \| 已花 t) |
| --- | --- | --- | --- | --- | --- |
| **L1** | 75 | 40 (53%) | **18** | 79 | t=20: 0.43 · t=80: 0.43 · **t=120: 0.33** · t=160: 0.20 |
| **L2** | 40 | 13 (33%) | **15** | 40 | t=20: 0.18 · t=60: 0.11 · **t=120: 0.00** |
| **L3** | 13 | 3 (23%) | 28 | 34 | **t=40: 0.00** |

**关键结论（与直觉相反，正是必须标定的理由）**：
* **L1 有长尾**（max 357，p90 79）→ **不能早放弃**；
* **L2/L3 在约 20–40 个动作内就已决定**，之后风险率迅速归零。

**动作去哪了**：Run E 的 3,769 个动作只通 26 关；26 关按人类同水平只需约 1,560 个动作。**约 59% 的动作花在了永远通不了的关卡上**——在分数上免费，但**吃掉预算**。

### 15.3 实现（`abandon_stall`，默认关闭）

* 阈值**直接取自标定**：`abandon_level_p90 = (80, 45, 40, 110, 110, 110)`；`abandon_scale` 可整体缩放以便单变量扫描。
* **两个条件同时满足才触发**：(a) 本关已花动作数 ≥ 该关 p90；(b) **物体清单在最近 `abandon_progress_grace` 个动作内没有变化**（即世界已不再响应）。**第二条是关键守卫——仍在推进的局永远不会被停放。**
* 每局**只发一次**信号（`_abandon_signalled`）。
* **动作是"停放"而非"终止"**：关卡状态保留、槽位交还调度器——**与已验证的 timeout guard（`_MAX_CONSECUTIVE_TIMEOUTS`）逐字同构**，solver 侧的钩子也照抄其 `break` 与 `solver_note` 归因。
* 旋钮：`ARC3_GOV_ABANDON_STALL/LEVEL_P90/SCALE/GRACE`（经 pickled `GovernorConfig` 到达内核）。

### 15.4 回归

`testbed/test_abandon_stall.py` **32 断言双向全绿**：默认关闭时逐字节一致；低于阈值不发；**仍在推进时永不发**；每局仅一次；逐关阈值与缩放；表尾钳制；环境旋钮可达且畸形值回退；以及**"solver 真的会查它"的结构性断言**（"已实现但未接线"是本项目踩过的坑）。

### 15.5 修正后的预期

| 配置 | 动作/局 | 可达上限 | 预计达到 |
| --- | --- | --- | --- |
| 现状 | 34–54 | 2.3–3.9 | **1.5–2.2** |
| +P(acting) | 55 | 3.9 | ~2.5–3.0 |
| **+P+E+止损** | **≥100** | **13.6** | **≥5（金牌区）** |

### 15.6 验证汇总

| 项 | 结果 |
| --- | --- |
| 全量 CPU 单测 | **129 passed**（120 → 129） |
| 止损断言 | **32** |
| 启动脚本 | OK，**27 个 export** |
| 自检（25 局模式） | **0 failure** |
| **GPU 额度** | **未动用**（剩 3.27h，09-19 刷新 +30h） |

---

## 16. 吞吐 roofline 与 vLLM 日志诊断（Experiment 15，2026-09-17）

### 16.1 目标上调：">5 分不够稳定金牌"

按人类基线表，**100 动作/局 → 上限约 11 分**，恰对应榜首 11.04。所以目标不是 60 动作/局（金牌线）而是 **~100**，要求动作/局提升 ~3 倍。

### 16.2 官方证据：一个我们没设的参数

* **vLLM 官方优化指南**："For optimal throughput, we recommend setting **`max_num_batched_tokens > 8192` especially for smaller models on large GPUs**"。
* **vLLM 官方博客（Kimi K3，2.8× 吞吐，2026-09-13）**：自适应调度预算（**默认 8192→16384**）→ **吞吐最高 +41.5%**、TTFT 降 55–65%。
* 我们的 harness **从未设置此参数**，运行日志确认默认值生效：
  `Chunked prefill is enabled with max_num_batched_tokens=8192.`

**已加入启动脚本默认 EXTRA**（`--max-num-batched-tokens 16384`），**无需改代码**。

### 16.3 Roofline：我们只有理论上限的 31%

解码受**显存带宽**限制（每生成一个 token 都要读一遍全部权重）：

$$\text{tok/s} \le B \cdot \frac{\text{BW}_{\text{eff}}}{\text{W}_{\text{bytes}}} = 25 \times \frac{1.79\times10^{12}\times 0.6}{27\times10^{9}} \approx 994$$

| 效率 | 上限 | 相对实测 |
| --- | --- | --- |
| 50% | 829 tok/s | **2.7×** |
| 75% | 1,243 tok/s | **4.0×** |

**实测 310 tok/s = "60% 效率上限"的 31%。** 该上限忽略 KV 读、注意力 FLOPs、SSM 状态与调度停顿，真实值更低——但差距之大已无法用这些项解释。

### 16.4 vLLM 日志：**吞吐在一次运行内衰减 2.5×，而批大小不是问题**

`testbed/serve_timeline.py`（新工具）从引擎日志提取时间线。c-conc25 原文：

```
01:20:38   gen 800.0 tok/s   Running: 25   KV 14.5%   prefix hit 35.9%
   ...（两小时后）...
03:22:38   gen 318.5 tok/s   Running: 24   KV 63.7%   prefix hit 14.6%
```

| 运行 | KV 占用 | **并发上限** | 衰减 |
| --- | --- | --- | --- |
| c-conc25（25 局，fp8） | 中位 65%、最大 **70.3%** | **≈35 序列** | 438 → 330 |
| b-baseline（12 局，bf16） | 中位 49%、最大 63.8% | ≈18 序列 | 257 → 209 |

**关键事实**：
1. **批大小已饱和**（`Running: 25` 占 736 次采样中的 617 次），`Waiting` 几乎恒为 0 → **不是批处理问题**；
2. **无抢占、无 OOM** → 不是显存不足；
3. **每序列上下文在运行中增长约 4.6 倍**（KV 14%→65%），而 prompt 本身不增长（§11 实测 ×1.03）→ **增长来自 prefix cache 保留了被驱逐前缀的块**；
4. **前缀命中率随之从 40% 掉到 14.6%**。

### 16.5 由此得到两个新的**零质量风险**杠杆

**(a) `max_num_batched_tokens` 8192 → 16384**（官方推荐，+41.5%）——已加入默认。

**(b) 关闭 prefix caching（新档位 `throughput_no_prefix`）**：
C=25 下 KV 上限已把并发压到 ~35 序列，而**竞赛需要 110 局**——那里 **KV 容量而非 prefill 时间才是瓶颈资源**。用每请求约 4.5K tokens 的重复 prefill 换取并发是正确的交换，官方 Kimi 基准也正是**关闭** prefix caching 跑的。相对 `throughput` 档**只改一个字段**，是干净的单变量臂。

### 16.6 修正后的收益估算

| 假设 | tok/s | 请求/局 | 动作/局 | 分数上限 |
| --- | --- | --- | --- | --- |
| 现状 | 310 | 22.9 | 34.6 | 2.32 |
| +41.5%（调度预算） | 439 | 32.4 | 48.9 | ~3.5 |
| **60% roofline** | **994** | **73.5** | **110.9** | **13.59** |
| 两者叠加 | 1,407 | 103.9 | 157.0 | ~25 |

**这是目前识别出的最大且零质量风险的杠杆**，量级远大于之前追的思考预算。它还同时改善 KV 占用 → 并发上限 → 波次稀释。

### 16.7 验证

| 项 | 结果 |
| --- | --- |
| 全量 CPU 单测 | **129 passed** |
| 新档位单变量性 | `fields changed vs 'throughput': ['prefix_caching']` ✓ |
| 未知档位 | 仍硬报错（不会静默回退导致 A/B 比较两个相同臂） |
| **GPU 额度** | **未动用** |

---

## 17. 全量满血配置（Experiment 15b/16，2026-09-17）

### 17.1 目标再次上调：满血版的目标是"把两个天花板同时抬高"

§15.3 的 roofline 给出**权重项硬天花板 1,077 tok/s**（C=25）。而 §16 的成本模型说明**并发本身也是吞吐杠杆**：一个解码步读一遍全部权重，与批大小无关，所以**常驻序列越多，这次权重读取被摊得越薄**。

| 配置 | 步成本 | 聚合吞吐 |
| --- | --- | --- |
| C=25，上下文 12K | 27 GB 权重 + 9.8 GB KV = 36.8 GB | 790 tok/s |
| **C=110，上下文 12K** | 27 GB 权重 + **42 GB KV** = 69 GB | **1,864 tok/s（2.4×）** |

**⇒ 满血版必须同时做到：C=110（摊薄权重读取 + 消除波次稀释）与 KV 装得下。**

### 17.2 MTP 解耦（关键工程前提）

MTP 原先被焊在 `low_latency` 档里，而那个档**同时强制关闭 prefix caching**——于是"MTP 的效果"永远无法与"缓存的效果"分离。现新增独立轴 `ARC3_KAGGLE_MTP`，与 profile 正交：

| 组合 | MTP | prefix caching |
| --- | --- | --- |
| off + legacy | False | True |
| **on + legacy** | **True** | True |
| off + throughput_no_prefix | False | False |
| **on + throughput_no_prefix** | **True** | **False** |

**为什么 MTP 对我们是关键而非可选**：解码成本被**权重读取**主导，而 MTP 一次权重读取产出多个 token —— 这是**唯一攻击该项**（而非注意力项）的杠杆。我此前以"vLLM recipe 说高并发不用 MTP"否决它是错的：那条建议针对一般服务，而我们的解码是内存带宽受限，正是 MTP 的适用场景（官方 Kimi 基准也用 8-token 投机拿到 2.8×）。

### 17.3 满血启动器 `_wsl_full.sh`

**服务侧（全部有实测或官方依据，且都不牺牲推理质量）**

| 开关 | 依据 |
| --- | --- |
| `CONC=110` 单波 | 摊薄权重读取（790→1,864 tok/s）+ 消除 110 局的波次稀释 |
| `prefix caching OFF` | KV 保留实测使占用 14.5%→63.7%、命中率 35.9%→14.6%；C=110 下装不下。而 prefill 仅占单请求耗时约 0.7%，重复付它比丢掉常驻序列便宜 |
| `--kv-cache-dtype fp8` | KV 减半，110 序列才装得下（已验证） |
| `--max-num-batched-tokens 16384` | 引擎默认 8192（运行日志亲证）；vLLM 官方建议吞吐场景调大，官方 Kimi 基准实测 8192→16384 得 +41.5% |
| `MTP on` | 攻击权重读取项 |

**智能体侧（机制有明确依据，见 §10–§14）**：目标再推导、里程碑子程序库、探索期批量化、认证路径整段批量执行、预算感知止损、以及更紧的无动作断路器（`NOACT_SOFT=1`/`HARD=2`）。

**诚实标注**：全开意味着**放弃单项归因**。用户明确不要逐步 A/B 而要最大配置，故如此取舍；每个杠杆仍是独立旋钮，探针可事后定位回归。

### 17.4 实验成本降到 12 分钟

吞吐是**纯服务属性**，而 vLLM 每 10 秒打一条样本 → **12 分钟 × 25 局即有约 70 个样本**，足以得到可归因的吞吐数字。`_wsl_probe.sh` 因此把服务侧验证的成本从 2 小时降到 12 分钟（10 倍），剩余额度可跑约 16 个探针。

**首次探针 `taaf-arc3-probe1` 已推送并 RUNNING**，用于在投入 9 小时之前确认：MTP 在 gated-delta-net 混合checkpoint 上能加载、关缓存后 KV 可控、以及真实吞吐数字。

### 17.5 验证

| 项 | 结果 |
| --- | --- |
| 全量 CPU 单测 | **129 passed** |
| MTP 轴独立性 | 四种组合逐一验证，`leftover=none` |
| 探针包内启动行 | `--speculative-config` **True**；`vllm_profile='throughput_no_prefix'` |
| 自检（25 局模式） | **0 failure** |

### 17.6 另一个可抬高**天花板本身**的方向（未实施）

搜索确认 **`unsloth/Qwen3.8-27B-NVFP4`**（4-bit）存在。**权重字节减半 → 权重项天花板 1,077 → ~2,150 tok/s（2 倍）**，因为天花板正是被权重读取定住的。代价：需一次性上传为 Kaggle Dataset（离线环境只能用它），且**4-bit 量化可能损害推理质量，必须实测**。列为下一步候选。
## 18. 读回 f-verify：一次失败运行被误判为"满血配置已验证"（2026-09-18）

### 18.1 最严重的事实：那次运行的结果一直在本地，却从未被分析

`taaf-arc3-f-verify` 是 2.2 小时、25 局、五个杠杆全开的运行。它的**唯一目的**就是回答"MTP 是否加载、真实 P(acting)/E、杠杆是否生效"。产物（scorecard + 25 个 event 文件 + vLLM 日志）**一直在 `runs/taaf-arc3-f-verify/kaggle_output/`**，但我在推送后的两轮里都没有读它。读回后：

| 运行 | 墙钟 | 均分 | 关卡 | 动作 | 动作/请求 |
| --- | --- | --- | --- | --- | --- |
| c-conc25（无杠杆） | 2.2h | **2.381** | 19 | 1,456 | **2.36** |
| e-full | 8.3h | **5.260** | 26 | 3,769 | **1.51** |
| **f-verify（五杠杆）** | 2.2h | **1.190** | **9** | **677** | **0.70** |

**同墙钟下，五杠杆臂比无杠杆臂更差（1.190 vs 2.381），动作数只有一半。** 我此前说"配置已按值验证、是满血的"——**配置确实到达了内核，但行为没有发生**。

### 18.2 根因：`MAX_OUTPUT=2048` 把 67% 的回复在动作之前砍断

`finish_reason` 实测分布（截断 = 命中输出上限）：

| 运行 | `tool_calls`（正常） | **`length`（被截断）** | `stop` |
| --- | --- | --- | --- |
| c-conc25 | 465（75%） | **80（13%）** | 78 |
| e-full | 1,588（63%） | **297（12%）** | 645 |
| **f-verify** | 312（32%） | **660（67%）** | 16 |

回复被砍断 → 模型来不及发出 `action(...)` → **75% 的回合没有产出任何动作**（对照 42% / 55%）。**一个数字造成 2 倍损失，且在读数之前完全不可见。**

### 18.3 三个杠杆为何"没生效"——三种不同机制

| 杠杆 | 机制 | 证据 |
| --- | --- | --- |
| `EXPLORE_BATCH_MIN=2` | **纯提示文本**，且**前提错误** | 智能体本就在同一请求内多次调用 `action()`：c-conc25 每请求 2.36 个动作而 `batch_size` 全为 1。它从不用列表形式，但**并没有"每个动作花一个请求"**——杠杆在攻击一个不存在的瓶颈。叠加 67% 截断，模型根本没机会照做 |
| `EXECUTE_PLAN_BATCH=1` | **纯提示文本**，且需前置条件 | 仅当 `certified_return_plan()` 或世界模型产出计划时才注入 |
| `ABANDON_STALL=1` | **阈值不可达** | L1 上限 = `abandon_level_p90[0]` = **80 个动作**，而 f-verify 全 25 局共 677 个动作（**27/局**）。阈值来自 e-full（150 动作/局）的标定，在该运行里不可达 |

**⇒ 可复用教训：`batch_size` 不是"批处理是否发生"的指标，`动作/请求`才是。** 我此前用 `batch_size=1` 推断"批处理一次未用"，这个推断本身是错的。

### 18.4 MTP 的真实表现（纠正我此前的担心）

```
spec loaded        : 1
acceptance rate    : 1.000
acceptance length  : 2.00          <- 每次权重读取吐 2 个 token（num_spec_tokens=1 的上限）
GPU KV cache size  : 376,992       <- 对照无 MTP 的 415,520（-9.3%，草稿头占显存）
```

**MTP 加载成功且工作良好**（`Resolved architecture: Qwen3_5MTP`，无 gated-delta-net 断言失败——`--max-cudagraph-capture-size 256` 的规避有效）。**它不是变差的原因，且 acceptance=1.0 说明 MTP-3 很可能更优。**

### 18.5 官方计分分解：损失在**深度**，不在效率（推翻我上一轮的判断）

`score_decomposition.py` 此前在 run 根目录找 `benchmark.json`，而它实际在 `kaggle_output/` 下——**三个运行全被静默 skip**。修复路径解析后（真实人类基线：25/25 局、183 关）：

| 运行 | 均分 | cap | 实现率 | **深度损失** | **效率损失** |
| --- | --- | --- | --- | --- | --- |
| c-conc25 | 2.38 | 2.94 | 81.1% | **97.06** | **0.56** |
| e-full | 5.26 | 6.18 | 85.1% | **93.82** | **0.92** |
| f-verify | 1.19 | 1.39 | 85.6% | **98.61** | **0.20** |

**逐关 $a_k/h_k$（1.00 = 人类）：`ft09: 0.12 0.58 1.22 0.93`、`ar25: 0.47 0.32`、`sp80: 0.46`、`vc33: 0.71 0.44 0.77`。**

**⇒ 智能体在已清关卡上已经达到或优于人类效率。** 完美的效率只值 **+0.92**；多深入一关值 **+1.81**；而 **93.82 分丢在"从未到达的关卡"上**。

**修正**：我上一轮说"动作效率以平方放大、是同等量级的杠杆、且应当优先接入记账"。**记账已接入（现在是对的），但它揭示的答案是效率已经不错，深度才是 100 倍量级的约束。** 两件事不矛盾：Occam 的 $a_k/h_k\approx100$ 确实归零，但我们自己的智能体是 $\approx1.2$。

### 18.6 修复的重构分析问题（5 项，全部带不变量测试）

| # | 问题 | 修复 | 测得效果 |
| --- | --- | --- | --- |
| 1 | `_soft_notices_in_streak` **4 处写、0 处读** → 无动作连击期间每回合重发全量软指令 | 按名字的本意消费它：一条 streak 只发一次全文，其后只发变化的部分 | 全量块 **507 → 紧凑 226 字符**（每重复回合省约 78 token）；无动作回合占 42–55% |
| 2 | `_breaker_lines` **有副作用却被当纯读取**（`prompt_lines` 与 `inline_directive` 同回合各调一次，后者每次检查调用都调）→ 所有指令计数按**调用**而非**回合**累加 | 新增 `begin_turn()` 轮次边界 + `_bump_once()`：决策按回合、渲染按调用 | 计数恢复为它自称的语义 |
| 3 | `prompt_lines` 含**破坏性读取**（`pop_recheck_report`）→ 同回合第二次调用永久丢失复检结论 | 改为 `report_id`/`delivered_id` 幂等读取，投递仍然恰好一次 | 结论在读取后仍可读 |
| 4 | 四类宿主路径块被**同一回合注入两次**（`prompt_lines` 与 `inline_directive` 各一遍） | `_path_blocks()`：每块每回合最多投递一次，用户提示优先 | 同一回合内标记出现次数 2 → 1 |
| 5 | `batch_cap` 与批量指令**自相矛盾**（同一提示里既说"整条路径一次 `action([...])`"又说"本回合最多 3 个动作"，且 cap 胜出） | `_batch_is_advised()`：宿主自己要求过批处理时 cap 让位；certified plan 存在时探索批前提消失、cap 恢复 | 双向均有断言 |

**新增 17 项不变量测试**（`test_governor_turn_scope.py` 30 项断言 + `test_truncation_accounting.py`）。这些测试存在的理由正是**旧测试抓不到旧行为**——这类故障不报错，只是让计数不再是它宣称的数字。

### 18.7 让两种故障不可能再静默

1. **输出截断记账**（`tool_agent.note_finish_reason`）：统计 `finish_reason=length`，写进 analyzer status（`replies_truncated: N/M (xx%)`），并在样本 ≥20 且比率 ≥20% 时**只报警一次**（防空转刷屏）。`run_report.py` 新增 `-- output-cap truncation --` 段读取该告警。
2. **推送闸门**（`preflight.check_output_cap`）：`MAX_OUTPUT` 为 0 或 ≥4096 通过；**低于 4096 直接 FAIL**，并附实测证据（2048 → 67% 截断 / 1.19 vs 2.38）。启动脚本默认本就是 0，这道闸门防的是显式覆盖再次发生。
3. **动作效率记账接入 `run_report.py`**：官方计分 + 深度/效率分解 + 逐关 $a_k/h_k$ + 两个反事实（完美效率 vs 多深入一关）——**这两个反事实放在同一个报告里，正是为了让均值无法掩盖是哪一个在约束**。

### 18.8 验证

| 项 | 结果 |
| --- | --- |
| 全量 CPU 单测 | **179 passed**（162 → +17） |
| preflight | **0 failure** |
| 旋钮可达性 | **0 个会静默 no-op** |
| 输出上限闸门 | unset/0 → ok；2048 → **FAIL**；8192 → ok |

### 18.9 修正后的判断

**绑定约束是"回合数"与"深度"，不是动作效率，也不是并发。** 三个实测漂移的杠杆（探索批、认证路径批、停损）合计贡献约 0；唯一真实生效的服务侧改动是 MTP（accepted rate 1.0），而它被 `MAX_OUTPUT=2048` 造成的 2 倍损失完全盖过。

**⇒ 下一次运行应当：只改一个变量（`MAX_OUTPUT=0`），其余与 c-conc25 完全一致**，用 2.2 小时验证"截断率回落 + 深度回收（19 关以上）"，而不是再叠一层未验证的杠杆。
