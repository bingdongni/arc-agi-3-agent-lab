# 稀疏 LLM 机制归纳设计规格（Sparse-LLM Mechanism Induction, SLMI）

**目标比赛**：Kaggle《ARC Prize 2026 - ARC-AGI-3》
**North Star**：Private Leaderboard 金牌区高分（8–12 分）且高泛化，抗 public/private 55-55 划分的 shake-up。
**本文性质**：只做研究与规格设计。**不含实现代码**，但所有接口都写到"可直接落成代码"的粒度。
**日期**：2026-11（研究快照）
**唯一输出物**：本文件。

---

## 0. 摘要：一句话设计

> **每局只让 LLM 做一件事：把该局的"机制 + 目标"写成一段可执行、可被宿主硬回放、并且其描述长度被显式惩罚的程序 `h=(T̂,Ĝ)`。其余全部——状态规范化、探测调度、版本空间消除、参数重估、规划、执行、止损、调度——都由零 LLM 成本的宿主完成。**

本设计的三根支柱：

1. **表示**：LLM 的输出被编译成一个 **typed 程序**（Core-Knowledge DSL），不返回自然语言、不返回动作、不返回置信度。
2. **可验证性**：宿主对 `h` 做的是 **"从未执行过的转移"上的外推认证**，而不是记忆（回放）认证。给出两个可计算的证书：**MDL/Occam 泛化界**（sound 但松）与 **maximin 对抗识别 + e-process 任意时点有效证伪**（紧且可执行）。
3. **复用**：L1 学到的机制作为"**程序骨架 + 参数模式**"，L2..Ln 只做**零 LLM 的参数重估**；只有当宿主检测到"程序变点"时才允许一次 LLM 调用。

---

## 1. 已确定事实（本设计的约束，不重查）

| # | 事实 | 来源/证据 |
|---|---|---|
| F1 | 评分 `E_e = min( 加权完成度帽 , 加权关卡分 )`，`S_l = min(1.15,(h_l/a_l))²`，`w_l = l` | 官方 `docs.arcprize.org/methodology`；引擎 `arc_agi/scorecard.py` |
| F2 | **深度是唯一大项**：实测深度损失 **93.8/100**、效率损失 **0.92/100** | 本地 `score_decomposition.py`（e-full run） |
| F3 | LLM 预算硬：≈300 请求/小时 × 9h = **2700 次**，110 局 ⇒ **≈24.5 次 LLM 调用/局**；一局需几百个动作 | 本地实测（V9 §11.2/§15.1） |
| F4 | 本地 25 局完整源码 + 真实逐关人类基线；引擎 ≈**3000 步/秒** | `arc3-science/README.md`；`environment_files/<game>/<hash>/<game>.py` |
| F5 | Preview 冠军是**纯 CNN 零 LLM**（12.58%，预测"该动作是否改变帧"） | ARC-AGI-3 论文 §9（StochasticGoose / Tufa Labs） |
| F6 | **零 LLM 前沿图探索**官方私榜第 3（中位解 30/52 关） | Rudakov et al., arXiv:2512.24156 |
| F7 | 稀疏 LLM（写可执行世界模型/代码）自报：公开集 **≈36%**（社区）/ 论文 **mean RHAE 32.58%** | `_disc/728278`；Rodionov, arXiv:2605.05138 |
| F8 | **每步 LLM** 官方基线 **<1%**（Gemini 3.1 Pro 0.37%、GPT-5.4 0.26%、Opus 4.6 0.25%） | ARC-AGI-3 论文 §5 |
| F9 | 同一局内机制对所有关卡相同（vc33 7 关都是"重力 + 点击方块"，仅参数不同）；跨局机制迁移率低 | 本地 `vc33.py`（`Gravity` 为 level data；L1 `available_actions=[6]` 纯点击）；ARC-AGI-3 论文 §8（组合式难度） |
| F10 | 官方私有集 = 半私有 55 + 完全私有 55 = **110**；公开 25 是"demonstration set，非 eval set" | ARC-AGI-3 论文 §3、Chollet（`_disc/739047`） |

**动作空间（官方 `docs.arcprize.org/actions`）**：`RESET` + `ACTION1..7`。
`ACTION1..4` 语义上映射为上/下/左/右（**但"语义映射"不是保证**——每个游戏只在 `available_actions` 暴露子集，例如 vc33 L1 只给 `[6]`，ls20 只给 `[1,2,3,4]`）；`ACTION5` 游戏特定；`ACTION6` 需 `(x,y)∈[0,63]²` 且**不告知哪些坐标活跃**；`ACTION7` = undo。game-over 后只有 `RESET` 合法。

---

## 2. 机制归纳的表示：LLM 被问什么、输出什么

### 2.1 假设语言（DSL）：`h = (T̂, Ĝ)`

沿用 WorldCoder 的 `(T̂, R̂)` 结构（Tang/Key/Ellis, NeurIPS 2024, arXiv:2402.12275），但做两处**必须的**改造：

* 把 `R̂`（奖励）换成 `Ĝ`（**目标过程**）——因为 ARC-AGI-3 **不给 mission 字符串**（WorldCoder 假设已知 `c`；我们必须把它放进联合假设）。
* 把"拟合全部数据"的 φ1 升级为"拟合 + **外推认证**"（§2.3）。

```
T̂ : State × Action -> State | UNKNOWN          # 转移动力学；必须允许返回 UNKNOWN
Ĝ : State × History -> GoalView                 # 目标过程（非标量奖励）
    GoalView = { progress: float,                # 0..1，单调不减的进度代理
                 done: bool,                     # 终止（过关）判据
                 next_subgoal: Predicate | None, # 下一个里程碑谓词
                 params: dict }                  # 该过程的自由参数（跨关可重估）
```

**程序结构**（唯一允许的形式）：

```
P = ("game", { schema, params }, body)             # 一个"游戏机制程序" = 骨架 + 参数
schema = {                                          # 参数模式（跨关复用的锚点）
  "gravity":   Dir | None,        # 由 level data / 观测推断
  "goal_rel":  RelKind,           # 关系型目标谓词族
  "counts":    {name: int},       # 数量阈值
  "order":     [OpSym, ...],      # 允许的算子序
}
params = { <name>: <concrete value> }               # 每关重估的对象（零 LLM）
```

### 2.2 状态表示（宿主侧，标准化）

LLM **永远看不到 64×64 原始像素**作为语法对象；它看到的是宿主已经做过数据缩减的 **State**（对应社区 `_disc/690676` 的"数据缩减级联"：像素→网格→实体列表→规则链）。

```
State := {
  objects : [ Obj ],                       # 连通分量经规范化后的实体列表
  hud     : mask,                          # 状态栏/计时器掩膜（与可行动区分开，Iso-Dream 式解耦）
  level   : int,
  avail   : FrozenSet[ActionId],           # 逐帧来自 available_actions（权威）
  inv_sig : str,                           # 里程碑签名（见 §5.3）
  phase   : int,                           # 隐藏相位/计时器代理（Iso-Dream, NeurIPS 2022）
}
Obj := {
  oid      : int,                          # 规范化的稳定 id（不是游戏内名字）
  colors   : FrozenMultiset[int],          # 只当**不透明 token**用，不含语义
  bbox     : (x0,y0,w,h),
  pixels   : int,
  shape    : str,                          # 规范化形状串（旋转/反射归一）
  rel      : { contact: [oid], contain: [oid], on: [oid], align: (axis, oid) }
}
```

**硬约束**：`Obj` 里没有"名称"字段。游戏内的 sprite `name`/`tags`（如 vc33 的 `"0003qvhiakludh"`、`"sys_click"`）**绝不进入 LLM 上下文**——那是游戏身份特征，是 shake-up 毒药。

### 2.3 可验证性定义：回放 ≠ 会赢，必须外推

这是本设计的核心。分三层，逐层加强：

#### (a) 回放（φ1）——**免费**，但**只是记忆**

```
φ1(h) := ∀ (s,a,s') ∈ History: h.T̂(s,a) = s'
retrodict(h, History) -> (ok: bool, counterexamples: [(s,a,s')])
```
WorldCoder 的 CEGIS 就是这个：不满足 φ1 时，把**反例**（该程序无法解释的数据点）回喂 LLM 修复（arXiv:2402.12275 §2.5，用 self-debug/REx 替代经典 CEGIS 的 verifier 循环）。
**关键反例证据**：Tycho 的 `sk48` —— 转移**精确回放**，但 314 个计费动作、**0 关**（`_disc` / BOTTLENECK_V2 §0.2）。**回放通过不是认证。**

#### (b) 决策区外推（φ2）——**必须买动作，但只买"关键实验"**

定义**决策区** `R(π) = { h ∈ V | planner(h) 与 π 给出同一套获胜程序 }`（Javdani/Srinivasa/Bagnell, AISTATS 2014, *Near-Optimal Bayesian Active Learning for Decision Making*，即 Decision Region Determination / Hyperedge Cutting）。

**认证集合 `C` 的构造必须是"从未执行过的转移"**，且尽量落在 `R` 内：

```
probes := maximin_probes(V, graph, decision_region)      # 未执行过的 (s,a)
observe 每个 probe 的真值 s'                              # 计 1 个 action
```

`probes` 必须满足：**不在 LLM 上下文里**（否则它测的是记忆）。判据：

```
coverage(h)        := P_{(s,a) ∈ R}( h.T̂(s,a) ≠ UNKNOWN )
extrap_err(h)      := P_{(s,a) ∈ C}( h.T̂(s,a) ≠ s' )        # C = 已执行的 maximin 探针
fit_err(h)         := P_{(s,a) ∈ Fit}( h.T̂(s,a) ≠ s' )      # Fit = 喂给 LLM 的上下文
memorization_gap   := extrap_err(h) - fit_err(h)
```

**判定（可写成代码）**：

```
def certify(h, Fit, C, eta, eps, eps_gap, delta):
    if coverage(h) < 1 - eta:          return False, "retreats_to_UNKNOWN"   # 只会说 UNKNOWN = 没外推
    if extrap_err(h)        > eps:     return False, "fails_extrapolation"
    if memorization_gap     > eps_gap: return False, "memorized_not_generalized"
    if mdl_upper(h, C, delta) > eps:   return False, "mdl_bound_not_met"     # 见 (c)
    return True, "certified"
```

* `Fit` 是 LLM 写程序时看到的转移；`C` 是**之后**宿主用 maximin 选的探针。
* 「只会说 UNKNOWN」被判失败：这是 G 通道的 "逃逸通道" 必须被堵住（否则任何 `h` 都能靠 `UNKNOWN` 刷 coverage 的分子）。

#### (c) 两个证书：MDL/Occam 界（sound、松）与 e-process（紧、可执行）

**证书 1 — MDL/Occam 泛化界（Blumer, Ehrenfeucht, Haussler, Warmuth, *Occam's Razor*, Inf. Proc. Lett. 1987）**

设 `L(h)` = 假设 `h` 的描述长度（bit）。假设类大小 ≤ `2^{L(h)}`。则对任意 `δ∈(0,1)`，以概率 ≥ `1-δ`，在**独立同分布**抽取的 `N` 个转移上：

```
R(h) ≤ R̂_C(h) + sqrt( ( L(h)·ln2 + ln(1/δ) ) / (2N) )
```

要求 `R̂_C(h)→0` 且上界 ≤ `ε`，解出**所需外加"从未见过的"转移数**：

```
        L(h)·ln2 + ln(1/δ)
N  ≥  ───────────────────────                ← 用户要求的公式，本设计采用
              2 ε²
```

三个必须写进实现注释的要点：

1. `N` **只能计"未用于拟合"的转移**（`C` 集合）。若把 `Fit` 也算进去，`N` 被记忆灌水，界失效。
2. `h` 越短（`L(h)` 越小）→ 需要的外推证据越少。这就是 **MDL 先验 = 泛化来源**（Chollet《On the Measure of Intelligence》, arXiv:1911.01547：先验是泛化之源）。
3. **数值上这个界很松**：`L=200 bit, δ=0.05, ε=0.1` ⇒ `N ≥ (200·0.693+3)/0.02 ≈ 7,080`。在 24.5 次调用 + 几百动作的预算里**不可能**满足。
   ⇒ 结论：**它是"上界/参考证书"，不是主判据。** 主判据必须是下面这条。这一点必须诚实写进设计，不能自欺。

**证书 2 — maximin 对抗识别 + e-process 任意时点有效证伪（主判据）**

*确定性、低复杂度*的机制下，识别不需要 PAC 样本量，只需 **`log₂|V|` 个最优区分探针**：

```
无噪（可实现的确定性）情形：每个 maximin 探针至少把版本空间对半砍
   probes_needed  ≤  ceil( log₂ |V| )  ≤  L(h)   （bit）
   → 若宿主把候选取到 |V| ≤ 8，则 ≤ 3 个计费探针即可"识别到决策区"
```

这来自 SYNTRA（*Program Synthesis via Test-Time Transduction*, NeurIPS 2025, arXiv:2509.17393：把程序合成当成**有限假设类上的主动学习**，查询选择用 **greedy maximin**——选"最坏情况下淘汰假设最多"的输入）与 WorldCoder 的 Observation（满足 `φ1∧φ2` 的模型，要么直接达成目标，要么**必然在 ≤ D_S 步内找到反例**，而反例是唯一能收缩可行模型集的信息；WorldCoder 在 `MiniGrid-UnlockPickup` 上 **≤100 动作**从零学到正确世界模型，而 PPO **3×10⁸ 步仍失败**）。

但探针不是 i.i.d.，所以需要 **anytime-valid** 的证伪（Ramdas, Grünwald, Vovk, Shafer, *Game-Theoretic Statistics and Safe Anytime-Valid Inference*, arXiv:2210.01948 / Statistical Science 2023）：

**e-process 构造（testing-by-betting，Bernoulli 版）**：

```
X_t = 1{ h.T̂(s_t,a_t) ≠ s_{t+1} } ∈ {0,1}            # 逐步残差指示
H0(h, ε0):  E[X_t | F_{t-1}] ≥ ε0                    # "h 至少错 ε0"
赌注因子:   B_t = 1 + λ·(ε0 - X_t),  λ ∈ (0, 1/ε0)   # 下注"h 是对的"
资本过程:   E_t = ∏_{i≤t} B_i,   E_0 = 1
```
在 `H0` 下 `E[B_t|F] ≤ 1` ⇒ `E_t` 是非负上鞅 ⇒ **Ville 不等式**：
```
sup_{P∈P} P( ∃t≥1 : E_t ≥ 1/α ) ≤ α
```
⇒ **判定**：当 `E_t ≥ 1/α` 时拒绝 `H0`，**认证 `h` 为 ε0-准确**。
`λ` 不手调：用 **method-of-mixtures**（对 `λ` 取先验混合）得到混合上鞅（Ramdas §5.1、§2.9–2.10），对困难程度自动自适应。

**为什么必须是 e-process 而不是固定样本检验**：我们**任何时点都可能停**（一旦决策区闭合就切执行），anytime-valid 是硬需求；`1/(max_{s≤t} E_s)` 直接给出 anytime-valid p-value。

**把 (b) 与 (c) 合起来的最终认证对象（写进代码 `Certificate`）**：

```
Certificate := {
  h,
  fit_err,                # 在 Fit 上
  extrap_err,             # 在 C（从未执行、maximin 选）上
  coverage,               # 在决策区 R 上非 UNKNOWN 的比例
  e_value,                # E_t（对 H0: 误差 ≥ ε0 的证伪量）
  mdl_bound_at_N,         # sqrt((L·ln2+ln(1/δ))/(2|C|)) + R̂_C
  probes_used,            # 计费动作数
}
certified  ⟺  e_value ≥ 1/α  且  coverage ≥ 1-η  且  extrap_err ≤ ε*  且  memorization_gap ≤ ε_gap
```

**这就是"对从未执行过的转移的外推"的可执行定义**：认证集合 `C` 由 maximin 生成、排除在拟合集之外、并且 `coverage` 项禁止用 `UNKNOWN` 耍赖。

### 2.4 LLM 的接口契约（prompt 级规格）

**LLM 每局被问的只有 5 类问题**（每类一个固定 prompt 模板）：

| ID | 触发 | 输入 | 输出（严格 schema） |
|---|---|---|---|
| Q1 `INDUCE` | 开局 / 变点 | `State_0`, `available_actions`, `Fit`（≤N_fit 条转移 + 对象清单） | `{program_src, schema, params, rationale}` — 2~3 个**互相竞争**的候选 |
| Q2 `REPAIR` | `φ1` 失败 / e-process 证伪 | `program_src` + **反例列表**（含 `(s,a,s')` + 宿主标注的差异） | 修复后的 `program_src`（CEGIS，arXiv:2402.12275 §2.5） |
| Q3 `GOAL` | `φ1` 成立但 `φ2`（乐观性）失败 | level-up 前后**最小状态差**、进度事件、候选目标谓词词汇 | 2 个候选 `Ĝ` + 每个候选的"**能区分它们的唯一观测/动作**" |
| Q4 `EXTEND` | 检测到**机制变点**（§6） | 上一关的 certified `h` + 新关的新对象/新关系清单 | 扩展后的 `h'`（必须**沿用**旧 schema 的可复用部分） |
| Q5 `LOCALIZE` | 卡关（stall 触发） | 停滞时的里程碑图 + 已否证路径摘要 | 新的里程碑/算子提案（**不返回动作**） |

**LLM 绝对不做的事**（写进 system prompt 的硬禁令 + 宿主侧的运行时守卫）：
* 不选动作（动作选择是宿主 `planner` 的职责）；
* 不估 EIG/置信度（宿主用 maximin/e-process 算）；
* 不写自然语言"计划"（必须是可执行程序）；
* 不引用游戏名/颜色常量/sprite name/公开局轨迹（§7 的等变性审计会拒）。

---

## 3. 调用次数的预算表（24.5 次/局）

### 3.1 预算来源与两级分配

```
B_total = 2700            # 9h × ~300 req/h
G       = 110             # 局数
B_game  = B_total / G ≈ 24.5
```

但 110 局**不是均匀消耗**。采用**两级预算**（与已有调度器一致：保证每局至少一次 grant）：

```
B_guaranteed = 12         # 每局无条件保底
B_shared     = 2700 - 110*12 = 1380     # 共享池，按"仍在推进"优先分配
B_max        = 40         # 单局硬上限（尾部控制，防单局吃掉别人）
```

### 3.2 单局分配表（目标值合计 24.5）

| 阶段 | 触发 | 期望次数 | 说明 |
|---|---|---|---|
| **L1 机制候选生成（Q1）** | 开局 | **3** | 并行 3 个竞争假设（`2^2=4` 档的版本空间起步） |
| **L1 目标候选（Q3）** | `φ1` 首次成立 | **2** | 目标是过程；至少 2 个候选才能形成"可区分"的决策区 |
| **CEGIS 修复（Q2）** | 残差证伪 | **2** | 反例批（每批多个反例，不按条计费） |
| **L2..Ln 参数重估** | 关卡切换 | **0** | **宿主做完**（§6）；只有残差超阈才升级到 Q2 |
| **机制变点再归纳（Q4）** | 变点检测触发 | **2** | 期望 110 局中约 1/3 的局会触发（组合式难度 ⇒ 新对象） |
| **卡关本地化（Q5）** | stall 触发 | **3** | 每局 ≤ 3 次，避免"永远在问" |
| **编译/修复兜底（Q2 二次）** | 计划执行 mismatch | **2** | 谓词编译失败、AST 违规等 |
| **保留（风险）** | — | **8.5** | 未用则可归还共享池 |
| **合计** | | **24.5** | 另外硬上限 40 |

### 3.3 分配算法（Sequential Halving + 边际收益最优）

**要点**：把两类稀缺资源分开——**LLM 调用**（贵在"生成假设"）与**动作**（贵在评分）——不要混用。

**(a) 用 Sequential Halving 分配"动作预算"给候选假设**（Karnin, Koren, Somekh, *Optimal Best Arm Identification with Fixed Confidence*, 2013；Even-Dar et al. 2006）。
在 `V` 上做 **R 轮 successive halving**：每轮在"当前存活假设**预测分歧最大**的探针"上花 1 个动作，淘汰一半。
```
SH(V, budget_A):
    for r in 1..R:                     # R = ceil(log2 |V|)
        a* = maximin_probe(V)          # 见 §5.2；未执行过的 (s,a)
        observe(a*); V = { h ∈ V : h.T̂(s,a*) = s' }
    return V or decision-equivalent(V)
```
成本上界 `≤ log2|V|` 个动作（`|V|=3 ⇒ ≤2`，`|V|=8 ⇒ ≤3`）。这比"参数 EIG 取最大"的贪心更稳（HEC 是 adaptive submodular，Javdani 2014）。

**(b) 用"边际收益最优"决定"是否再花一次 LLM 调用"**（用 V9 实测的控制律）：
```
继续投注 n 个动作的期望分   ≈  P(在 n 内解出) · (k/W) · 100·(h_k/(a_k+n))²
放弃、把墙钟还给别的游戏的 L1 ≈ (1/W') · 100·(h'_1/a'_1)²          （干净解出 ≈ 4.76）
```
只有 `P(在 n 内解出)` 足够大时（⟺ 决策区已闭合、有具体可执行计划）才值得继续；否则**先花一次 LLM 调用来"凿开决策区"**，若凿不开就止损。
**决策规则**：
```
if region_closed:            spend 0 LLM (execute)
elif u_continue > u_llm:     spend 0 LLM (keep probing by maximin)
else:                        spend 1 LLM (Q2/Q3/Q4/Q5，按 reason 优先级)
```

**(c) 触发频控（防抖）**：每个 prompt 模板有**每关冷却**（cooldown）+ **每局配额**：
```
QUOTA = {Q1: (per_game=4, per_level=2), Q2: (per_game=6, per_level=3),
         Q3: (per_game=3, per_level=1), Q4: (per_game=4, per_level=1),
         Q5: (per_game=3, per_level=1)}
COOLDOWN_ACTIONS = {Q2: 8, Q3: 12, Q5: 20}     # 同一 level 内两次同类调用之间的最小动作数
```

---

## 4. 触发条件（可计算的触发函数）

```
def should_call_llm(host) -> (bool, reason, priority):
    # 优先级从高到低；返回第一个命中的
    # 1) 机制被证伪（残差）
    if host.e_value >= 1 / ALPHA_FAIL:              # H0:"h 至少错 ε0" 被拒 → 反过来说 h 可能错了
        # 注意方向：见 §5.4 的双向 e-process，这里指"h 已被大量残差击穿"
        return True, "MECH_FALSIFIED", 1
    if host.consecutive_residuals >= 2:             # 连续 k=2 步预测错
        return True, "RESIDUAL_STREAK", 1
    # 2) 机制-观测冲突（已认证的动作失效）
    if host.broken_certified_claims >= 1:
        return True, "CERT_CONFLICT", 2
    # 3) 进入新关卡且参数重估失败
    if host.level_just_changed and host.refit_residual > EPS_REFIT:
        return True, "LEVEL_REFIT_FAIL", 2
    # 4) 乐观性失败（φ2：模型里没有能通关的计划）
    if host.phi1_ok and not host.optimism_holds():
        return True, "NO_OPTIMISTIC_PLAN", 3
    # 5) 停滞（无进展）
    if host.no_progress_actions >= K_STALL or host.no_progress_turns >= K_STALL_TURNS:
        return True, "STALL", 4
    return False, None, 0
```

**各量的精确定义**：

| 量 | 定义 | 建议阈值 |
|---|---|---|
`consecutive_residuals` | `h.T̂(s_t,a_t) ≠ s_{t+1}` 的连续计数 | `k=2` |
`broken_certified_claims` | 曾在 `C` 上通过、现被观测推翻的谓词数 | `≥1` |
`refit_residual` | 新关参数重估后 `φ1` 在**新关转移**上的残差率 | `> 0.05` |
`optimism_holds()` | `∃` 参数 `θ` 使 `planner(T̂_θ, Ĝ)` 在模型内得到 `done=True` | WorldCoder φ2 |
`no_progress_actions` | 自上次 "progress 事件"起的动作数 | `K_STALL=40`（可调） |
`no_progress_turns` | 自上次 progress 起的 LLM 回合数 | `K_STALL_TURNS=6` |
`progress 事件` | `levels_completed ↑` 或 `inv_sig` 变化（§5.3）或 `Ĝ.progress` 单调 ↑ | — |
`e_value` | §2.3 的资本过程（双向版本见 §5.4） | `1/α, α=0.05` |

**为什么要"双向" e-process**：`E_t↑` 表示"h 是对的"证据增长（用于**认证**）；`E_t↓`（或对偶的 `E'_t↑`）表示"h 是错的"证据增长（用于**证伪触发**）。两者都用同一个 Ville 界，互不冲突（一个赌"对"，一个赌"错"）。

**新前沿 / 新关卡**：这两个**不**直接触发 LLM——它们是**宿主事件**：
* 到达新前沿（state 不在图里）→ 宿主加边、继续 maximin（零 LLM）。
* 进入新关卡 → 宿主做参数重估（§6，零 LLM）；只有 `refit_residual` 超阈才升级为 Q4/Q2。

---

## 5. 低层策略 ↔ 高层 LLM 的接口契约

### 5.1 低层策略需要什么

```
class Host:
    # ---- 状态层 ----
    def canonicalize(self, frames, prev) -> State        # §2.2；剥离 HUD/相位（Iso-Dream 式）
    def inv_signature(self, state) -> str                # 里程碑签名（§5.3）
    # ---- 图与模型层 ----
    graph    : TransitionGraph          # 节点=canonical state, 边=(action, 观测转移)
    effects  : ActionEffectModel        # (action_class, oid) -> 效应分布 P(class)
    policy   : LowLevelPolicy           # 零 LLM 动作产生器（见下）
    # ---- 版本空间 ----
    V        : VersionSpace             # {h : retrodict & optimism}
    def update(self, probe_result) -> None
    # ---- 编译与执行 ----
    def compile_ast(self, src) -> Program  # AST 白名单校验；失败则拒绝
    def certify(self, h, C) -> Certificate # §2.3
```

**低层策略是什么（零 LLM）**：
1. **测量性动作**（epistemic）：由 `maximin_probes` 选出的"关键实验"（不是漫游）。
2. **执行性动作**（pragmatic）：由 `planner` 在**已认证** `T̂` 上、朝 `Ĝ.next_subgoal` 生成的动作序列。
3. **兜底**：`CertifiedArchive` 里"本局已观测为有效"的最短回前沿路径（Go-Explore 的 *first-return* 只走**已发生过的**可控转移，因为 Competition Mode 禁止 game reset）。
4. **绝不做**：64×64 点枚举（|A|=4096；Rudakov 实测这是最差 T-设计）、随机漫游（Preview 冠军靠 CNN 预测"帧是否变化"来做稀疏采样，说明**动作应被显著性/对象提案约束**）。

### 5.2 maximin 探针（关键实验）的构造

```
def maximin_probes(V, graph, R, k):
    # R = 决策区（当前计划可达的状态集合）；只在 R 内买动作
    cand = [(s,a) for s in R for a in legal_actions(s) if (s,a) not in observed]
    score(s,a) = min over pairs (h1,h2) in V×V of [ h1.T̂(s,a) ≠ h2.T̂(s,a) ]
               # 也即：最大化"最坏情况下"能区分的假设对数（SYNTRA 的 greedy maximin）
    # 与 HEC 等价（Javdani 2014）：切掉决策超边质量的期望
    return top_k(cand, key=score)
```
* **只在 `R` 内**：这是对 Tycho "Trigger 强制修到转移回放更准反而更差"（83.07 vs 88.49/85.36）的直接修正——不为"与获胜无关的转移"付费。
* **对象提案优先于坐标**：`ACTION6` 的候选点 = 对象质心 + 显著性点（稀有颜色/异常尺寸），**不是全部 4096 点**（Rudakov 的 5 级视觉优先级是同一思想的零 LLM 版本）。

### 5.3 里程碑签名（宿主免费，跨关可比的 progress 代理）

取自本地已验证实现（V9 §14，`milestone_library.py`），并说明**为什么是它**：

```
inv_sig = sorted( (color_token, pixel_count) for each component, HUD masked )
```
* **对智能体移动不变**：智能体移动 → 颜色与像素数不变 → 签名不变 ✓
* **对世界变化敏感**：拾取/消去/障碍消失 → 条目增减 ✓
* 被否证的候选：像素差分、`structure_signature`（"移动的智能体仍会改变签名"）——它们对移动**不**不变，不能当里程碑。

### 5.4 LLM 输出 → 可执行形式的编译管线

```
LLM(src) ──► parse_python ──► AST whitelist ──► compile (sandbox) ──► Program
                                 │
                                 ├─ 允许：objects/rel 上的纯函数、sorted/len/any/all、
                                 │        itertools、for/if、Core-Knowledge 谓词调用
                                 ├─ 禁止：import os/io/socket、文件、网络、eval/exec、
                                 │        读环境变量、访问 game_id、颜色常量硬编码、sprite name
                                 └─ 必须实现：step_fn(state,action)->state|UNKNOWN
                                              goal_proc(state,history)->GoalView
```
**编译契约（写进测试）**：
```
CompileContract:
  - step_fn 必须能返回 UNKNOWN（不得对未见状态"自信乱猜"）
  - goal_proc 的 progress ∈ [0,1] 且对本关记录单调不减
  - 程序必须能对 **Fit** 全集完成回放（φ1），且耗时 < T_compile（例如 200ms/transition）
  - 程序不得引用任何 level_index / game_id / 绝对坐标常量（§7 审计）
```

### 5.5 规划器与执行器

```
planner : 宿主 BFS/A* over h.T̂（模型内搜索免费，不动环境）
          目标测试 = h.Ĝ.done ；启发式 = -(h.Ĝ.progress)
execute_checked(plan, env):                    # 对应已有 ExecuteChecked
    for a in plan:
        pred = h.T̂(curr, a)
        obs  = env.step(a)                     # 计 1 个动作
        if pred == UNKNOWN or pred != obs:      # 残差 → 立刻停批
            return STOP(world_model_mismatch, 已执行前缀)
    return DONE
```
**为什么批量执行是被认证模型允许的**：安全性来自"任何一步不符即中止"（residual-checked batching），而不是"拒绝批量"。实测：模型被禁止批量时 `E[动作|acting]≈4`，而真正需要的是**每回合执行整段计划**（V9 §13.9 / §18）。

---

## 6. 跨关卡复用：L1 学机制，L2..Ln 只做参数重估

### 6.1 复用的对象：`(schema, params)` 而非整个程序

```
M = (schema, body)          # L1 学到的"机制程序骨架"（跨关不变，除非变点）
θ_k = params_k              # 第 k 关的参数实例
T̂_k(s,a) = body(s, a; θ_k)
```

**L1 → L2 的参数重估算法（零 LLM）**：

```
def refit_params(body, schema, level_transitions):
    # 约束拟合：只在 schema 声明的参数上搜索/求解
    θ = argmin_{θ ∈ Θ(schema)} Σ_{(s,a,s')∈level_transitions} 1[ body(s,a;θ) ≠ s' ]
    return θ, residual_rate
```
* 参数类型（`Dir`/`RelKind`/`int` 阈值）在 schema 里已声明 → 搜索空间极小（通常 ≤ 几十个组合）。
* **等价于**：把"机制识别"这堵墙，在 L1 一次性付清；后续关卡只付"参数估计"。
* 实测动机（F9 + 本地 baseline）：第 1 关普遍已打赢（`a_k/h_k` 常 ≤1.0），损失集中在"第 2 关之后"——正是"每关从零重推"造成的。

### 6.2 变点检测：什么时候才允许一次 LLM 调用

用 **MDL 模型比较**（同机制 vs 新机制）：

```
ΔL = L("same mechanism, refit θ") - L("new mechanism")
   = [ L(body) + L(θ_new) + L(transitions | body, θ_new) ]
   - [ L(body) + L(θ_old) + L(transitions | body, θ_old) ]
   ≈ [ L(θ_new) + N·H(residual_rate_new) ] - [ L(θ_old) + N·H(residual_rate_old) ]
if ΔL > τ_L:  → 触发 Q4/EXTEND（1 次 LLM），否则纯宿主重估
```
* 用 `H(·)` = 二元熵，`L(·)` = 描述长度（自然对数/bits 一致即可）。
* **门槛 `τ_L` 与关号挂钩**：`τ_L = τ0 · (k/W)`（后关权重高，允许更早升级到 LLM，符合目标函数）。
* 直觉：如果"同一骨架 + 新参数"能解释新关（残差≈0），说明是**参数变**；如果新关出现**新对象/新关系维度**（schema 覆盖不到），才判为**机制变**。
* 与 MADIL（arXiv:2505.01081）的两段式 MDL `L(M,E)=L(M)+L(E|M)` 同构；注意 MADIL 用了 **rehearsal factor α=100** 放大数据项——我们参数少、样本少，`α` 取 1~10 即可，需在本地标定。

### 6.3 复用时的"零成本复核"（防带错机制进新关）

```
on_level_change(k):
    # 1) 用新关第 1 帧做"对象/关系清单"差分
    persisted = { x ∈ schema.free_vars | x 在新关仍可绑定到对象 }
    invalidated = schema.free_vars - persisted
    # 2) 立即作废 invalidated 项（不允许带着错误的 T 进新关）
    # 3) 只对 persisted 做参数重估
    # 4) 若 |invalidated| > 0 且新对象出现 → 升级 Q4
```
（对应 Tycho `sk48` 条款：**转移回放准 ≠ 目标已锚定**；新关必须重新锚定 `Ĝ`，不能沿用上一关的目标断言。本地实现里 `cross_level_notes` 保留机制、**在关卡边界剥离目标断言**，正是这条。）

---

## 7. 泛化设计：保证机制不含游戏特定内容

### 7.1 理论锚

* **Chollet（arXiv:1911.01547，及 ARC-AGI-3 论文 §6）**：ARC 环境只允许 **Core Knowledge 先验**——objectness（物体性）、基础几何与拓扑（内/外、连通、洞）、基础物理（重力/动量/弹跳）、agentness（能动性）；**禁用语言/文化符号**、禁用颜色语义（"绿色=走"）。⇒ **先验 = 泛化来源**。
* **Gentner（*Structure-Mapping*, Cognitive Science 1983）**：类比迁移的是**对象间的关系**（relations），不是对象的**属性**（attributes）。⇒ 机制程序必须以关系谓词为主。
* **Iso-Dream（NeurIPS 2022 / TPAMI 2023）**：可控转移与不可控视觉动力学必须解耦；混在一起的世界模型学不好控制。⇒ 状态键必须分离"动作条件分支"与"装饰/掩膜分支"。
* **ARC-AGI-3 论文的新颖性硬约束**：若**单个程序**能解两个不同环境，且其长度比两个独立解程序拼接**至少短 50%**，则这两个环境区分度不足被拒。⇒ 我们的机制语言必须**足够通用以致于能同时表达两个环境**（否则它其实过窄/过拟合个别环境）。

### 7.2 DSL 的"去内容"设计（可写成代码的规则）

```
ContentFree(AST):
  R1  除 bind 节点内的绑定变量外，AST 不得出现**字面颜色值**；
      颜色只能以"当前关卡对象清单中实际出现的 token"出现，且必须来自参数绑定。
  R2  不得出现绝对坐标常量 (x,y) 数字字面量；坐标只能通过 rel/相对偏移表达。
  R3  不得出现 level_index 或任何等于关卡序号的常量。
  R4  不得出现动作编号字面量；动作只能通过"动作-效应模型"的**效应类**引用。
  R5  谓词以 relations 为骨架：contact / contain / on / align / count / order / reachable；
      属性谓词（color, size, shape）只允许作为**比较的边界**（==, <, >），不得作为决胜规则。
  R6  必须能对同一 schema 的**任意参数实例**返回 UNKNOWN 而非崩溃（不是硬编码某关）。
```

### 7.3 伪 OOD（Pseudo-OOD）变换群与等变性审计

**变换群 `G`**（对**记录的历史 + 假设程序**同时施加）：

| 变换 | 定义 | 想抓的过拟合 |
|---|---|---|
`σ_color` | 15 个非背景色的任意置换 | 硬编码颜色语义 |
`σ_obj` | 对象 id 的双射重命名 | 依赖对象出现顺序/id |
`τ_xy` | 坐标整体平移 | 硬编码绝对坐标 |
`σ_act` | 动作编号重排（1..7 的置换） | 硬编码"ACTION3=左" |
`shuffle_lvl` | 把 L2 的帧当作 L1 喂入 | 依赖关卡序号 |

**审计（`audit_equivariance`，零成本）**：

```
def audit_equivariance(h, g):
    # 不重跑环境！用 h 自己的 rollout 做"封闭性检验"
    rollouts = sample_rollouts(h, n=64)                 # 模型内自由采样，0 动作
    ok = all( h.T̂( g·s , σ_a(g)·a ) == g · h.T̂(s,a) for (s,a) in rollouts )
    ok &= all( h.Ĝ(g·s) ≡ g · h.Ĝ(s) )                  # GoalView 也必须等变
    return ok
```
* **只对"能保持历史一致"的 `g` 要求等变**（例如某局的机制确实"红钥匙开红锁"，则 `σ_color` 不是对称性 → 审计在该 `g` 上**不要求**等变，而是要求 h **显式声明该颜色是参数**，即 `σ_color` 下 `params` 随变换变化）。
* **判据**：`h` 必须在每个 `g` 上满足二者之一：**(i) 等变**，或 **(ii) 显式参数化**（`g` 的作用被记在 `params` 上而不是写死在 `body` 里）。否则判定为"含游戏特定内容"，**MDL 惩罚 + 拒绝**。
* 补充的**校准测试**（`shuffle_lvl`）：喂入不属于当前关的帧时，h 应返回 `UNKNOWN` 或 `progress=0`，**不得给出自信的错误预测**。这是"unknown unknowns"的防线。

### 7.4 与 ARC 新颖性约束的对齐

审计通过后，额外要求 `h` 能**作为模板**表达**至少两个不同本地游戏**的机制骨架（在本地 OOD 折上验证）——这直接对应官方"单程序解两环境 ⇒ 区分度不足"的约束，反过来保证我们的机制语言是**通用**的而不是每局一套。

---

## 8. 本地 25 局测试台上的验证协议

### 8.1 实验设计

| 项 | 设定 |
|---|---|
**样本** | 25 局完整源码 + 真实逐关人类基线（`baseline_actions`）；引擎 ≈3000 步/秒，本地实验近乎免费 |
**配对** | 同一 `(game, seed)` 下 A/B 配对；引擎种子稳定（官方：每局用了稳定种子） |
**重复** | 每配置 `S=5` 个种子；游戏内先按种子取均值，再做跨局统计 |
**主因变量（DV）** | ① 通过关数 `k_g`；② **精确官方 `E_e`**（已实现 `score_decomposition.py`）；③ 通关头上已花动作 `a_{g,k}`（对 `h_k` 归一） |
**次因变量** | `probes_to_certify`（首次决策区闭合所需计费探针数）、`coverage`、`memorization_gap`、首次决策区闭合时的 LLM 调用数 |
**分层** | 折1 = 公开 25 局（开发，可看）；折2 = 本地伪 OOD（§7.3 生成的变体）；折3 = held-out **关卡**（奇/偶折） |
**主判据** | 改动只有在 **① 折1 配对不劣** 且 **② 折2 不劣** 时才保留 |

### 8.2 降方差（25 局噪声大，必须显式处理）

```
per_game_delta_g = DV_B(g) - DV_A(g)
```
* **(1) 配对**：只比较 `delta_g`，消掉"游戏难度"这一大块方差（跨局方差 ≫ 处理效应）。
* **(2) 多种子**：`DV_A(g) = mean_{seed=1..5} DV_A(g,seed)`（种子的方差用 V9 实测：同配置两次公开 25 局可达 2.85 vs 4.75，**单次运行内部**）。
* **(3) Median-of-Means（MoM）**：把 25 局切成 `G=5` 组（每组 5 局），取 `MoM = median( group_mean_1..5 )`。对重尾/双峰（本赛分数明确双峰）稳健。
* **(4) 非参数推断**：对 `{delta_g}` 做 **配对 bootstrap**（B=10⁴）给 95% CI；或 paired permutation test。
* **(5) 明确最小可检测效应（MDE）**：给定 `n=25`、配对 sd `σ_d`，`α=0.05`（双侧）、power=80%：
  `MDE ≈ (z_{0.975}+z_{0.8})·σ_d/√n = 2.80·σ_d/5 ≈ 0.56·σ_d`。
  由 V9 实测跨配置极差以整分计，`σ_d≈2` ⇒ **MDE≈1.1 分**；`σ_d≈3` ⇒ **MDE≈1.7 分**。
  ⇒ **结论：本地 25 局只能可靠判定 ≳1.5 分的改动。** 更小的效应必须靠多 seed 或直接用**次因变量**（`probes_to_certify`、`coverage`）来判定，因为它们在宿主侧、方差小得多。
* **(6) 用官方基线做归一化**：主量同时报 `a_{g,k}/h_{g,k}`（1.00=人类持平），它对游戏难度天然归一，跨局可直接平均。

### 8.3 判据（写进 CI）

```
ACCEPT(change) ⟺
    paired_MoM_delta(fold1) ≥ 0
AND bootstrap_CI_lower(fold1) > -DELTA_NONINF      # DELTA_NONINF = 0.5 分（非劣）
AND paired_MoM_delta(fold2_pseudoOOD) ≥ -DELTA_NONINF
AND probes_to_certify 不劣
AND (新增的 LLM 调用均值 ≤ 24.5) AND (单局 LLM 调用 ≤ 40)
```
* **反污染测试（否决项）**：人为把公开局的颜色/布局统计注入记忆，若折2（伪 OOD）分数**上升**，说明是 shake-up 受害者 → **立即否决**。
* **终选策略**：Private 分在原始运行就锁死且不可见 ⇒ 终选按"期望均值 + 稳定性"，**禁止按 Public 最高分挑**。

---

## 9. 不值得做的方向（附理由）

| 方向 | 为什么不做 |
|---|---|
**每步 LLM / 逐步推理 agent** | 官方基线 <1%（F8）；Rudakov 的 GPT-4.1+DSL 基线只解 5/52，**低于随机策略 9**；动作预算只够几百步，24.5 次调用根本喂不动 |
**把世界模型"修到回放 100% 准"** | Tycho 匹配实验：强制修 T 更准（Trigger **83.07**）**差于**按需建模（**88.49**）；`sk48` 完美 T + 未锚定 G = 314 动作 0 关 |
**纯动作空间暴力搜索 / 状态图穷举** | 平方惩罚使 `(h/a)²` 迅速归零；点击类游戏 `|A|=4096`（Rudakov）；occam 独立跑 **0.0015**；图搜索随状态空间**线性增长**，在 ft09 L6+、ls20 L3+ 失效 |
**在公开 25 局上调参** | 私有集**刻意 OOD**；公开集是 demonstration set（F10）；本地 5.0–5.4 → LB 1.4–1.8 的实测落差 |
**换更大模型 / 堆 LoRA / 公开集微调** | LB-9 的 27B-FP8 同一 harness 得 ~9；消融显示"模型能力 ≫ 变体差异"；瓶颈是机制归纳不在模型规模 |
**手写专用工具 / 每局专家** | Tufa（Milestone 1 冠军）明确写"手写专用工具有害"；社区 fork 里我们多加 ~260KB 机制而 LB-9 一个没有仍到 LB-9 ⇒ **这些机制未曾被隔离验证** |
**跨局记忆游戏身份/颜色/轨迹** | 直接的 shake-up 受害者充分条件（公开特化在 Private 集体归零） |
**把"完整 T"当成功标准** | 完整 T 既不必要也付不起（装饰动力学把 RHAE 平方项打死）；目标应是**决策区闭合** |
**对称/几何专用启发式（如"按钮在右下"）** | 违反 R1/R2 内容自由；会被伪 OOD 审计拒 |
**为 `UNKNOWN` 兜底开"降级到随机"** | 掩盖 G 通道缺口，且随机在部分观测/随机性环境下会失败（Rudakov 的 ls20 L8 从未解出） |
**追求 `S_l` 的 1.15 cap** | 效率损失实测只有 **0.92/100**；深度损失 **93.8/100**（F2）；抠 cap 是四号杠杆 |

---

## 10. 五个独立构思的新机制（含可检验预测）

> 每个都写明：理论依据、与已有工作的差异、**可被实验证伪的预测**。

### N1. 决策区外推证书（Decision-Region Extrapolation Certificate, DREC）

**内容**：把认证对象从"完整 `T̂` 的回放准确率"改为"**决策区内、从未执行过的转移**上的外推准确率 + betting e-process"（§2.3 的 `Certificate`）。探针由 maximin 在**计划可达集 `R`** 内选取。

**依据**：Javdani et al. AISTATS 2014（Decision Region Determination / Hyperedge Cutting，目标是把剩余质量推进**单一决策区**，而非降低假设熵）；Ramdas et al. 2023（e-process + Ville 不等式，anytime-valid）；SYNTRA NeurIPS 2025（greedy maximin 查询）。

**与已有工作的差异**：WorldCoder 用 φ1（拟合全部数据）+ φ2（乐观性）；Tycho 用"何时用模型"的元推理；Retrodict 用"先回放再行动"。**没有工作把"认证集合必须是决策区内的未执行转移"作为 target function。**

**可检验预测**：
* 在相同**计费动作数**下，DREC 的"首次错误执行率"（带着错模型开车的事件）低于全局 φ1 认证。
* 等价地：在相同正确率下，DREC 的 `probes_to_certify` 显著更少（预期 ≤ `log₂|V|`，`|V|=3..8` ⇒ ≤3）。
* 反预测：若把 `R` 扩大到全部可达状态，收益消失（=`R` 是收益来源）。

---

### N2. 程序变点检测 + 机制搬运（Program-Diff Change-Point, PDCP）

**内容**：把 L1→L2 建模为**程序空间上的变点检测**：用 MDL/Bayes 因子比较"同一 `body` + 新 `θ`"与"新程序"（§6.2 的 `ΔL`）。只有当 `ΔL > τ_L` 才调用 LLM（Q4）。

**同一局内 vs 跨局**：**同一局内**，机制不变 ⇒ PDCP 预期 `ΔL` 几乎总是"同机制"，LLM 调用 ≈0；**跨局**（不同 game）PDCP 预期 `ΔL` 大 ⇒ 不迁移（与 F9 一致）。**这正是把"机制迁移率低"这一事实变成可测判据，而不是假设。**

**依据**：MDL（Rissanen 1978；MADIL arXiv:2505.01081 的两段式 + rehearsal factor）；options/semi-MDP（Sutton, Precup, Singh 1999，把"跨关复用的技能"形式化为 temporally-extended actions）。

**与已有工作的差异**：Rodionov（arXiv:2605.05138）"同一游戏内不重置模型"，但没有**变点判据**，只能靠 LLM 反复重构；我们用可计算的 `ΔL` 门控，把重构次数压到近 0。

**可检验预测**：
* 加入 PDCP 后，`median_{k≥2} (a_{g,k}/h_{g,k})` 相对"每关从零再归纳"下降。
* 每局 Q4 调用数在**公开 25 局**上 ≤1（因为机制确实不变），而**错误地把机制变当参数变的止损率**（应当升级却未升级的比例）< 5%（用人工标注的 25 局机制结构验证）。
* 反预测：若把 `τ_L` 设成 0（永远升级），LLM 调用暴涨而深度不升（= "每关重推"的原病）。

---

### N3. 自由 rollout 等变审计（Free-Rollout Equivariance Audit, FREA）

**内容**：用**模型自己的 rollout（零动作成本）**做群作用封闭性检验，来判定一个机制程序是否"含游戏特定内容"（§7.3）。要求每个变换上满足"等变"或"显式参数化"二选一。

**依据**：Gentner 1983（关系优先于属性）；Chollet 1911.01547 / ARC-AGI-3 §6（只允许 Core Knowledge 先验）；ARC-AGI-3 的新颖性硬约束（单程序解两环境则区分度不足）。

**与已有工作的差异**：所有"世界模型校验"都只对环境做回放；**没有工作用"模型自身对群作用的封闭性"作为泛化证书**。它与"数据增强"相反——不生成训练数据，而是**否决非等变结构**。

**可检验预测**：
* 通过 FREA 的假设，在本地伪 OOD 折（`σ_color/σ_obj/σ_act`）上的 `E_e` 方差显著低于未通过的假设（同均值下）。
* 具体：`Var(E_e | pass) / Var(E_e | fail) < 1`，且 `MemorizationGap`（§2.3）与 FREA 失败率正相关。
* 反预测：若该局的机制本身"用颜色做语义"（如红钥匙开红锁），FREA 应判其为"显式参数化"而非失败——即预测**失败率不会因为合法颜色使用而虚高**。

---

### N4. 参数族上的乐观性约束（Optimism over a Parameter Family, OPF）

**内容**：把 WorldCoder 的 φ2（乐观性：模型内存在通往正奖励的路径）从"单程序"升级为"**参数族**"：要求 ∃θ∈Θ(schema) 使 `planner(T̂_θ, Ĝ)` 在模型内可达 `done=True`。因为 `schema` 跨关共享，`φ2` 同时约束了"机制"与"目标"两件事——**这就是把 T 识别与 G 识别在参数层耦合成可识别**。

**依据**：WorldCoder φ1∧φ2（arXiv:2402.12275：`UnlockPickup` 上 **≤100 动作** vs PPO **3×10⁸ 步**仍失败；无 φ2 则失败）；因式 BA-POMDP / 联合学 T 与 R（BAMDP）。

**与已有工作的差异**：WorldCoder 的 `c`（任务字符串）**已知**；ARC-AGI-3 把 mission 也拿走了。**把"未知目标"塞进"乐观性约束的参数优化"，是我们的构造**。

**可检验预测**：
* 若 `φ2` 只在单程序上检查，G 通道会出现"`sk48` 类"失败（T 准、0 关）；在参数族上检查后，`sk48` 类失败率下降。
* 跨关：L1 上满足 OPF 的 `(schema, Ĝ)`，在 L2..Ln 上**只重估 θ 就能重新满足 φ2** 的比例 ≥ 阈值（这是"参数化目标"可迁移的可检验断言）。

---

### N5. 对比式目标本地化为最小充分谓词（Contrastive Goal = MDL Minimal Sufficient Predicate, CGMDL）

**内容**：把 `Ĝ` 识别为**最短的 Core-Knowledge 谓词 `P`**，满足：(i) `P` 在 level-up 前一帧成立、在更早帧不成立；(ii) `P` 在该关成功轨迹上不变；(iii) `L(P)` 最小。宿主用记录的 level-up 事件离线枚举谓词（零动作）；LLM **只提供谓词词汇表**（Q3 的预算），不提供答案。

**依据**：逆规划（Baker & Tenenbaum）；Reward Machines（Icarte et al.：把非马尔可夫奖励编码为有限自动机，从轨迹学自动机）；HER（Andrychowicz 2017：把已达状态回填为替代目标，正是"用终态反推目标"）；MDL。

**与已有工作的差异**：现有 G 识别要么靠 LLM 猜句子（易幻觉），要么靠 empowerment（算子启发式）。**把目标变成"在记录历史上的 MDL 最小充分谓词"是可判定的枚举 + 可证伪的。**

**可检验预测**：
* 在带 level-up 标注的本地 25 局上，CGMDL 恢复的 `P` 与"人类玩法录像里肉眼可辨的终局条件"一致率 ≥ 阈值（用人工标注的 25 局验证）。
* 跨关：`P` 在 L2 只改参数即成立（`P_L2 = P_L1[θ→θ']`）的关比例，显著高于用 LLM 直接猜目标的关比例。
* 反预测：`L(P)` 惩罚越强，越容易漏掉"需要多谓词合取的目标"——预期存在一个最优的谓词长度上界 `ℓ*`，超过后命中率下降（可扫描）。

---

## 11. 落地顺序（与杠杆排序一致）

按实测边际收益从高到低（F2：深度 ≫ 调度 ≫ 效率）：

1. **PDCP（N2）+ 跨关参数重估**（零 LLM，直击深度）。→ 本地可完整验证。
2. **DREC（N1）**（零 LLM 宿主 + 少量计费探针）。→ 主指标 `probes_to_certify`。
3. **FREA（N3）**（零成本、零动作）。→ 主指标 伪 OOD 方差比。
4. **OPF（N4）+ CGMDL（N5）**（改善 G 通道）。→ 主指标 `sk48` 类失败率。
5. 以上全部通过本地折1+折2 后，才允许动用一次提交。

**每步的开关化**：全部机制必须是独立旋钮（`SLMI_MECH=0/1` 等），以便单变量 A/B，且默认关闭时与基线**逐字节一致**。

---

## 12. 参考与关键数字（逐条可查）

| 文献/来源 | 关键数字/主张 | 本设计用到的地方 |
|---|---|---|
`docs.arcprize.org/methodology`；`arc_agi/scorecard.py` | RHAE：`S=min(1.15,(h/a))²`；`E_e=Σ l·S_l / Σl`；`T=mean_e E_e`；每关 5× 人类硬截断；人类基线=第二好首次通关 | §1 F1、§8 DV |
ARC-AGI-3 论文 arXiv:2603.24621 | 每关逐关聚合；cap 1.0×；平方惩罚（人类10/AI100 ⇒ 线性50%但平方1%）；灵感源自 SPL；难度来自组合；每环境第 1 关是教程关 | §1 F9/F10、§7.1 |
ARC-AGI-3 论文 §3/§5 | 25 公开 + 55 半私有 + 55 完全私有 = **110**；私有集刻意 OOD；前沿模型 <1%（Gemini 3.1 Pro 0.37%、GPT-5.4 0.26%、Opus 4.6 0.25%、Grok-4.20 0.00%） | §1 F8/F10 |
ARC-AGI-3 论文 §9 | Preview：**StochasticGoose (Tufa) 12.58%**（CNN+RL 预测"哪些动作引发帧变化"）；Blind Squirrel 6.71%（有向状态图） | §1 F5、§5.1 |
arXiv:2512.24156（Rudakov et al.） | 帧分割+5级视觉优先级+前沿最短路；8h×5 运行**中位 30/52 关**，私榜**第 3**；随机 9 关；**GPT-4.1+DSL 5 关（低于随机）**；点击类 `|A|=4096`；失效于部分观测/随机性（ls20 L8 从未解出） | §1 F6、§5.1、§9 |
arXiv:2605.05138（Rodionov） | 可执行 Python 世界模型 + 验证器 + plan executor（逐步比对 settled ASCII frame，发散即停）；**mean RHAE 32.58%**、median 14.65%、**完全解出 7/25**、关卡通过率 **106/209≈50.7%**；**未报告每局 LLM 调用数**；跨游戏不复用 | §1 F7、§2.3、§5.5 |
arXiv:2402.12275（Tang/Key/Ellis, NeurIPS 2024） | LLM 写 Python 世界模型；**未用 "CEGIS" 术语**，称 "Program Synthesis via Refinement"（LLM+self-debug+REx）；约束 φ1（拟合全部数据）+ φ2（乐观性，程序↔规划器的逻辑约束）；`UnlockPickup` **≤100 动作**学到正确模型，PPO **3×10⁸ 步**仍失败；Sokoban 前 50 动作建模 vs deep RL >1e6 步；约 40 万 token（≈$15）后可无限发动作不再调用 LLM；**LLM 调用量 O(1)/任务** | §2.1、§2.3、§10 N4 |
arXiv:2606.11213（CWL 式上下文驱逐） | 按可恢复性驱逐旧 tool 载荷、保留配对 tool_call | §5.5（批量执行的前提） |
arcprize.org/blog/astra（2026-09-03） | Astra standard(max) 62.7%；Provider Adapter(high) **99.9%**；**96% 关卡动作少于人类，平均少 51.7%**；机制压成紧凑符号模型 + 自创 DSL 速记；保留**不透明推理状态**+compaction | §1、§9 |
Blumer, Ehrenfeucht, Haussler, Warmuth, *Occam's Razor*, Inf. Proc. Lett. 1987 | 有限假设类/描述长度的 PAC 界：`N ≥ (ln(2^L)+ln(1/δ))/(2ε²)` | §2.3(c) 证书 1 |
Ramdas, Grünwald, Vovk, Shafer, arXiv:2210.01948 / Stat. Sci. 2023 | e-value `E_P[E]≤1`；e-process；**Ville 不等式** `sup_P P(∃t:E_t≥1/α)≤α`；testing-by-betting 资本过程；mixture supermartingale | §2.3(c) 证书 2、§4 |
Javdani, Srinivasa, Bagnell, AISTATS 2014 | Decision Region Determination；Hyperedge Cutting；adaptive submodular | §2.3(b)、§5.2、§10 N1 |
arXiv:2509.17393（SYNTRA, NeurIPS 2025） | 程序合成=有限假设类上的主动学习；查询选择=greedy maximin | §2.3(c)、§5.2、§10 N1 |
Karnin, Koren, Somekh 2013；Even-Dar et al. 2006 | Sequential Halving / 固定预算 best-arm identification | §3.3 |
Sutton, Precup, Singh 1999 | options/semi-MDP：把 temporally-extended 技能形式化为动作 | §10 N2 |
arXiv:2505.01081（MADIL） | MDL 程序合成（**不用 LLM**）；`L(M,E)=L(M)+α·L(E|M)`，**α=100**；ARCathon 2022 2% / ArcPrize 2024 7%；单 CPU <1 分钟 | §6.2、§10 N2 |
arXiv:1911.01547（Chollet, *On the Measure of Intelligence*） | 智能=技能获取效率；**先验是泛化之源**；Core Knowledge（objectness/geometry/physics/agency） | §7.1 |
Gentner 1983, *Structure-Mapping* | 映射的是**关系**而非**属性** | §7.1、§10 N3 |
Iso-Dream, NeurIPS 2022 / Iso-Dream++ TPAMI 2023 | 可控转移 vs 不可控视觉动力学解耦 | §2.2、§7.1 |
Icarte et al. Reward Machines；Andrychowicz et al. 2017 HER | 非马尔可夫奖励=自动机；把已达状态回填为目标 | §10 N5 |
Ecoffet/Lehman/Clune, Nature 2021 (*First return, then explore*) | 先回到已见状态再探索；只走已发生过的可控转移（适配 Competition Mode 无 reset） | §5.1 |
`_disc/728278`（社区） | "**36%** on the public games after 2 weeks"；（同帖）Kimi K3 公开集 70% 声称 | §1 F7 |
本地 `PLAN_GOLD_MEDAL_2026_V9.md` §1.5/§15 | 深度损失 93.82、效率损失 0.92；`+1 关` 值 +5.94、`效率完美` 值 +1.25；调度值 +2.5；e-full 150.8 动作/局 → 5.260 | §0、§1 F2/F3、§3.3 |

---

## 13. 明确标为 unknown / 待测（禁止当事实使用）

1. **"稀疏 LLM 自报 36%–58%"**：`36%` 有社区原始出处（`_disc/728278`，且是**公开集**、非官方口径）；**"58%"在本次检索中未找到可核验出处** → 标 **unknown**，不得写进任何评分器或结论。
2. **每局 LLM 调用次数的实测分布**：Rodionov 等论文**均未报告** → unknown。本表 §3 的 24.5 是**预算推导**（F3）与经验分配，不是实测。
3. **隐藏集是否给出 `baseline_actions`**：社区两种说法冲突（`_disc/687655` 说可用、`_disc/739801` 说为空）→ unknown；即便可用，也只当"投注/放弃的预算信号"，**绝不按关硬编码解法**。
4. **`available_actions` 是否在整局中保持不变**：`_disc/702079` 明确"不安全假设不变" → 必须逐帧读取（本设计已如此）。
5. **ARC-AGI-3 论文内部不一致**：§3.4 写"至少 6 关"，§4.2 评分示例用 `n=5` → 与评分/深度计算相关的常数必须**从引擎实测取**（`win_levels` / `len(baseline_actions)`），不引用论文数字。
6. **每关 5× 上限是否在 Kaggle 端强制**：V9 实测 **Kaggle 的 `arc_agi` 不强制**（EME 在 ft09 用了 5065 动作，基线仅 43）；但 ARC-AGI-3 论文说官方评测有 5× 硬截断。→ 本设计**自施纪律**（`a_k > c·h_k` 且无具体计划 ⇒ 止损）。
7. **本地 25 局的机制结构人工标注**（用于验证 PDCP 的止损率、CGMDL 的目标一致率）**尚未建立** → 是落地前必须先做的数据工作。

---

## 14. 一句话交付

**让 LLM 每局只写一段"会被宿主用从未执行过的转移去否证"的程序；把机制识别的钱在 L1 一次付清，之后只做零 LLM 的参数重估；用 Core-Knowledge 语法与自由 rollout 等变审计保证它不含游戏特定内容。深度是唯一大项，其它都是四号杠杆。**
