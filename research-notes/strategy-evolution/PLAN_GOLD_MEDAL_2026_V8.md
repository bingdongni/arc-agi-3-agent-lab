# ARC-AGI-3 金牌方法 V8（2026-09-10）

**状态**：OADRA host 第二、三刀已在 **CPU 生产合同**上满血（认证图 + 残差感知 φ1 + FrameView/`ascii` `step_fn` + ExecuteChecked 停批）。**禁止下载 27B 到本机。禁止上传、禁止提交。** Kaggle GPU 周额度已耗尽。没有 live 27B 证据，就没有 Private 金牌把握。

**权威来源优先级**：Kaggle Rules/Overview > docs.arcprize.org > Kaggle API 实测 > Discussion。不确定标 **UNVERIFIED**。

---

## 0. 今天核对过的硬事实

| 项 | 2026-09-10 实测 |
| --- | --- |
| 比赛 | ARC Prize 2026 - ARC-AGI-3，Featured Code Competition |
| 终交 | 2026-11-02 23:59 UTC |
| Milestone 2 | 2026-09-30 23:59 UTC（可选奖金；默认不牺牲 Private） |
| 队伍 | **2922**；我方 **rank 976**，最佳仍是 2026-07-22 的 **1.00** |
| 提交 | 1 次/天，终选 2 个；最近一次 2026-07-28 = 0.74 |
| Public 金牌线代理 | Featured：Top 10 + 0.2% ≈ **第 16 名 = 4.99**（Lord Han Solo） |
| #1 | Tufa Labs **11.04**（133 次提交） |
| 加速器 | cpu / T4×2 / P100 / **RTX 6000 `g4-standard-48`**（本比赛独占，错型立即停） |
| 运行 | Notebook ≤9h，评测断网 |
| Public LB | 官方写明约为测试数据的 **50%**；Private 决定名次 |

Kaggle Overview 的「总分 cap 100%」与 methodology 的 **每关 1.15×** 仍不一致。内部评分跟 methodology。

### 0.1 分数公式（必须按这个设计）

`level_score = (human_actions / ai_actions)^2`，后关权重大。未通关终关则整局上限被完成关权重封顶。推理/工具调用不计 Action；改变环境的提交才计。

**一阶项是覆盖深度（尤其后关），不是把已解关再抠 1.15 cap。** 盲刷即使最终碰巧过关，平方项也会把该关打到 ≈0。

### 0.2 Competition Mode（Kaggle 强制）

每环境只能 `make()` 一次；Game Reset 降为 Level Reset；RESET 不重置 Action 计数；即使不玩某局也计 0 分。禁止多 pass 取 max。

---

## 1. Shake-up：本赛非常显著，必须当主约束

官方：Public 是测试集约 50%。Greg：公开 demo 局比 hidden 更易，大落差是预期，不是评分 bug。

社区与跨赛（方向一致，不可当公式）：

| 来源 | 观察 |
| --- | --- |
| Fususu | 同一代码 **2.5–5.5**，「像彩票」 |
| Nick Pellegrin | 公开 25 局 5.0–5.4 → LB **1.4** |
| Asan Ashirov | 同配置两波公开 25：2.85 vs 4.75 |
| Tufa | 同提交 Kaggle 0.77–1.21；公开 25×20 sd 可达 0.4 |
| 某 4.29 public scorecard | hidden **0.22** |
| AES 2.0 (2024) | Public 619 → Private **#1**；1277 → #4。QWK+阈值过拟合 |
| CMI PIU (2024) | Public top-10 人均 ~200 次提交，Private top-10 中位 25 次 |
| Encina / 地质预测 | 全场 public–private 相关 0.87，**决策带内 Spearman 为负** |

本赛比典型表格赛更凶：Public 官方就是 50%；分数稀疏双峰；同一代码方差以整分为单位。**终选禁止 Public 最高分。**

**策略推论（已写入提交闸）：**

1. 单次 Public 涨跌 <2 分 **不能**判定改动好坏。
2. 刷 Public 最高分当终选 = 选择噪声上偏的提交 = Shake-up 受害者。
3. 成为受益者的唯一可靠方式：提高 **真实均值**（更多 hidden 局过到后关）并降低方差（不超时、不崩溃、不在 L1 喷 300 动作）。
4. 要有实质金牌概率，作战目标仍是 **真实均值 ≥7** 量级（Public 金牌线 4.99 已被大量提交虚高）。此数字是 V7 蒙特卡洛的延续，标为规划目标而非承诺。

Milestone 奖金看当时 **Public** 快照。M2 与 Private 金牌不完全重合。默认保 Private。

---

## 2. 第一性原理：最大瓶颈是什么

不是「再找一个更强的 27B」，也不是「再给 LLM 多几个顾问工具」（v20/R1 已证伪）。

陌生交互里一个系统要从第一帧用最少计费 Action 走完：

**探索（拿信息）→ 建模（可执行 T）→ 发现目标过程 G → 在认证区内规划。**

四家高分谱系（Duck / Retrodict / Tycho / occam）已经把「写程序世界模型 + 回放」做满。Kaggle 9h/单卡/一次 make 上，同一范式撞三堵墙：

1. **T 回放准 ≠ 会赢**（Tycho `sk48`：转移完美，0 关）
2. **LLM 既估信息又选动作** → 空转（ft09 L4 连续 32 回合零动作）或 HUD 喷雾（tn36 L1 308 动作、棋盘几乎每步都「新」）
3. **grid hash 当状态** → 假新颖、假 no-op、假规划

公开 notebook 25 局剖面：均分 ~5.8，**0 局通关**，51% 回合零动作，分数丢在覆盖深度。我方 shadow 回放 5.35 是别人的地板，不是我们的算法。

**最大最本质的瓶颈**：不是「再写一个世界模型」（Duck/Tycho/Twin/EWM 都在写），而是 **Kaggle 约束下如何认证 T、如何在没有奖励时找 G、如何不把 HUD 当进度**。Twin（arxiv:2608.14490）用 GPT-5.6 Sol + Codex、91 小时、26 亿 token 在公开 25 局打到 93.3，并明确写出非对称目标：φ1（回放全部已观测转移）必须在计分动作之前成立，φ2（可达性）只能通过搜索去追。EWM（arxiv:2605.05138）公开 25 均分 58，**主要在 ls20 上开发**，私有集未测。NVIDIA AVO 公开 25 的 100% 用的是 Opus 5 + 联网 harness，评测断网不可用。

把 Twin 整环搬到 9h/27B/单卡/Competition Mode 是复制不是创新，也装不下。我们的顶会级差异化是：

1. **残差感知 φ1**（Iso-Dream × Twin）：允许 HUD/时钟格子不一致，**残差掩膜外泄漏则否决 T**。这正是公开集 tn36 类失败的根因，也是 hidden 上同样会有的计时器/动画。
2. **算子级 G**（Reward Machine atoms，无预定义命题）：level-up 只记 `singleton_vanished` / `new_contact` 等过程，不记颜色、不记 game_id。
3. **认证图上的 first-return-then-explore**：Competition Mode 禁止 Game Reset，所以 Go-Explore 的「回档」只能走 **本局已经发生过的可控转移**。Host 最多执行路径的 **第一步**（RHAE）。

公开 notebook 25 局剖面：均分 ~5.8，**0 局通关**，51% 回合零动作。我方 shadow 回放 5.35 是别人的地板，不是我们的算法。

---

## 3. 冻结的方法：Duck 回路 + OADRA host 层

不重写 `ToolAgent` 主循环（ITE-DRVS 已在真引擎上 0 关证伪）。动作仍由模型在 Python 里 `action(...)` 发出。Host 只在可测量的病理上干预。

```
Host (CPU)
  ResidualTracker     : 剥 HUD/计时器，状态键 = 可控签名
  Progress-stall      : 像素新颖但可控态循环 → 断喷雾 + batch cap
  Host findings       : 从转移表挖「某动作是否改变可控态」
  Empowerment probe   : 未试动作 → 曾改变可控态的颜色
  GoalMemory          : level-up → 抽象算子（跨颜色复用）
  CertifiedArchive    : 本局可控图上 BFS 回前沿（含 L1 进度信号）
  Residual φ1 + BFS   : workspace 里的 step_fn 只在残差感知回放通过后，才向算子目标做 in-model 规划
  Governor 1/2/4/5/6  : 零动作断路、异常修复、预算、workspace

LLM (27B，未知区才叫)
  写代码、写 step_fn、在 UNKNOWN 区选探测
  禁止：估 EIG、空转分析、未认证多步开车、把整条 host 路径 dump 进环境
```

### 3.1 已满血落地（CPU；不依赖 27B）

| 模块 | 路径 | 证明 |
| --- | --- | --- |
| 残差/时钟隔离 | `epistemic_core.py` | HUD 行被标 residual；1 像素来回走 **不是** 时钟 |
| 进度停滞 | `Governor.progress_stalled` | HUD 喷雾触发 blind；迷宫 40 步不触发 |
| 主机 invariants | `ResidualTracker.findings` | 顶墙 LEFT → `LEFT_no_ctrl` |
| Empowerment 鼠标 | `rank_mouse_targets` | 曾改变可控态的颜色优先 |
| 目标过程 | `goal_procedure.py` | 颜色 7 与 9 消失产生 **同一组算子**；prompt 不含颜色名词 |
| 认证回前沿 | `CertifiedArchive` | 2 步 `LEFT→LEFT`；迷宫不劫持 |
| 残差感知 φ1 | `world_model_host.py` | 时钟导致 full-grid 失败但 φ1 仍过；identity 泄漏被拒 |
| 生产合同 `step_fn` | 同上 + `prompts.py` | 沙盒只有 `.ascii`/`.segmentation`；host 用同一表面回放；`itertools` 等与沙盒同允许列表；`import os` 被拒 |
| ExecuteChecked | `tool_agent.py` `_handle_action` | φ1 成立后，残差外泄漏立刻停掉当前 batch 剩余动作；`stop_reason=world_model_mismatch` |
| in-model φ2 | `plan_in_model` | 对另一种颜色走 `RIGHT→RIGHT`；host probe `_reason=certified_model` |
| 非 rerun 烟测 | `HarnessSolver._maybe_limit_smoke_games` | Save&Run 默认 3 局；hidden rerun **永不裁** |

**泛化闸：** 全部信号来自格子差分、动作词干、`level`、本局 `step_fn`。零 `game_id`、零公开引擎表、零坐标模板。阈值环境变量可关。Host **从不** deepcopy 隐藏网关、从不一次提交多步计划。

### 3.2 明确留给 Kaggle GPU 恢复之后（本机不做）

1. **禁止本机下载 Qwen3.8-27B / 任何 27B 权重**（内存不够）。live 配对评测一律等额度。
2. **零 live 27B 配对**（Governor on vs 地板）。CPU 单测不是 Private 金牌证据。
3. L1 的 G 仍是算子启发式 + 已访问节点，不是 Twin 那种「写 `goal_reached` 再在模型里否证」。这是已知缺口，不是简化实现。
4. Host BFS **不含 MOUSE 坐标**（分支爆炸）；纯点击局仍靠 empowerment probe。
5. NVIDIA Game-Creator 25 局没有跑 agent（本机可 CPU smoke，agent 评测等 GPU）。
6. 模型仍钉 Qwen3.6-27B；`max-num-seqs` 未钉死（prefix cache 已开）。
7. 公开集 LoRA / STaR：**不做**。

没有 2+5 的正向证据，**没有非常大的把握保证 Private 金牌**。GPU 周额度已耗尽。按永久规则 3/10：**不上传、不提交**。

### 3.3 本机 vs Kaggle 切分（锁死）

| 本机（现在，CPU，不准下大模型） | Kaggle（GPU 额度恢复后，RTX 6000） |
| --- | --- |
| 全部 host 控制律、workspace 合同、φ1 回放、ExecuteChecked、单测 | Save&Run 见证 GPU 型号 + parquet + 3 局烟测 |
| 沙盒/Governor/ToolAgent 闭环（假 chat + 假 env） | EXP-G1 27B 地板；EXP-G2 residual/stall/archive/φ1 |
| 删无用代码、改 prompt 合同、修 CPU 回归 | 同种子公开 25 + OOD 25；通过后才允许一次 Submit |

终选 2 个提交：**期望真实均值 + 稳定性**，禁止「Public 最高分」。

---

## 4. 跨领域迁入（只保留能打瓶颈的）

已迁入 host（有文献锚、且打在瓶颈上）：

| 来源 | 迁入物 | 我们没有照搬的部分 |
| --- | --- | --- |
| Iso-Dream (NeurIPS 2022) | 残差/不可控动力学剥离 | 不训练 Dreamer |
| Go-Explore / First return then explore (Nature 2021) | 认证图回前沿 | 不用模拟器 reset |
| Reward Machines / hidden triggers (2024–2026) | 无预定义命题的算子 G | 不做 SAT 整机推断 |
| WorldCoder φ1∧φ2 (2024) | 拟合后才 Exploit；否则只 Explore | 不用 GPT-4 合成循环 |
| Twin (2026) 非对称目标 | 残差感知回放 + 进度信号 | 不搬 91h Codex；不在环境里执行长路径 |
| EWM (2026) | 可执行 Python 世界模型接口 | 不在 ls20 上调参；不用 GPT-5.5 |

**不做**：公开集 LoRA、Dreamer/JEPA 训练、按局切策略、game_id 专家、未认证确定性驾驶、Competition Mode 多 pass、把 NVIDIA AVO / Twin 的 API 模型当 Kaggle 方案。

---

## 5. GPU 恢复后的唯一实验序列

每周额度只够 1–2 次决定性测量。顺序锁死：

1. **Save & Run（不 Submit）**：确认 GPU 为 **RTX 6000**（不是 T4）；compute 12.0；非 rerun 3 局烟测；parquet。
2. **EXP-G1 地板**：27B + prefix cache，钉 `max-num-seqs`，Governor 可关对照。
3. **EXP-G2**：residual + stall + archive + residual-φ1。同种子公开 25。看喷雾/零动作是否下降，**OOD 25 不劣**。
4. 只有 G2 健康且 OOD 不崩，才允许一次 Submit。Private 预估仍须 ≥4.5 才配花每日提交。

终选 2 个提交：**期望真实均值 + 稳定性**，禁止「Public 最高分」。

---

## 6. 合规红线

- 禁止多账号、队外私享、手标 hidden
- 禁止公开游戏源码特化、按「哪局好」事后切模型（Greg：成绩无效）
- 评测断网，禁止外部 API
- 获奖须 CC-BY 4.0 开源（系统/模型/权重）
- 聊天中出现过的 Kaggle token 视为已暴露，应在设置里轮换；仓库禁止写入 token

---

## 7. 成功判据与诚实边界

- **现在**：host 控制律 + 认证图回前沿 + 残差感知 φ1 + **与沙盒一致的 `step_fn` 生产合同** + ExecuteChecked 停批，均已 CPU 满血。仍 **不是** Private 金牌方案（缺 live 27B）。
- **提交前**：G1/G2 + OOD 闸 + RTX 6000 实证 + 无格式/超时。
- **金牌**：Private 约 top-16。作战目标真实均值高于 Public 金牌线 4.99。
- 回滚是风控不是目标。不允许「保底回退到 1.00」。
