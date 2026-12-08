# 最大瓶颈的本质裁决 V2：决策相关联合机制–目标识别（DR-JMGI）

**日期**: 2026-09-07  
**North Star**: 最终 Private Leaderboard 金牌区（约 top-16；当前 Public 代理线约 4.3+；作战目标 Private ≥5.0，冲刺 6.5–7.5+）  
**本文任务**: 在打开搜索范围（顶会/顶刊、控制论、科学发现、医学诊断、雷达传感、认知科学、程序合成、看似无关领域）之后，用第一性原理重新判决：这场比赛**唯一最大瓶颈**的最本质是什么，以及能同时最大化金牌概率与 Shake-up 受益概率的**最强候选满血方案**是什么。  
**阶段**: 只研究与判决。不上传、不提交、不烧 GPU。CPU 引擎验证（J1–J6）仍未跑，因此本文**不宣称**“已实证为可直接提交的最完美成品”。

---

## 0. 结论先行

### 0.1 最大瓶颈（比 V1 更深一层）

V1 把最大瓶颈写成：无法用最少高区分度 Action，把陌生环境推过相变，变成可硬回放认证的完整 `(T̂, Ĝ)`，然后再执行。

这一层**方向正确，但目标函数过宽**。

打开跨领域检索、并读到 Tycho 在真实 25 局公开集上的对照实验之后，必须改写成：

> 在未知转移 `T*` 且未知目标过程 `G*`、无说明书、单局一次性 `make()`、每个环境干预都按 RHAE 计费的条件下，系统无法用**已经记录的免费历史**加上**最少的决策区分实验**，把联合假设空间压进一个**决策区**——区内剩余假设对“怎样赢”给出同一套可执行程序——然后再执行。

一句话：

**决策相关的联合机制–目标识别（Decision-Relevant Joint Mechanism–Goal Identification, DR-JMGI）。**

它不是“建一个更准的世界模型”。  
它不是“让 27B 再多想一会儿”。  
它不是“先把 T 建完再找 G”。  
它是：**只识别那些会改变下一步决策 / 会改变获胜程序的 (T, G) 差别，并且用计费 Action 只买这种差别。**

### 0.2 为什么这比“完整识别 (T,G)”更本质

分数不是世界模型精度的函数。分数是：

```
Private ≈  越过决策区相变的隐藏局比例
        ×  相变后相对人类的动作效率
        ×  未过终关时的整局封顶惩罚
```

完整识别 `T` 既不必要，也付不起。装饰动画、相位闪烁、与获胜无关的对象规则，识别得越完整，RHAE 平方项越惩罚你。

Tycho（2026-07-29，公开 25 局、同一模型、匹配预算）已经在 ARC-AGI-3 上测到这件事：

| 策略 | 含义 | RHAE | 关键事实 |
| --- | --- | --- | --- |
| 无世界模型 | 直接推理 | 79.07 | 前沿模型 + 持久证据已经很强 |
| 单 actor 建模 | 自己写模型 | 85.36 | 有模型优于无模型 |
| Orchestrator | actor 需要时才请 builder | **88.49** | 最好 |
| Trigger | 验证失败就强制修 T | **83.07** | 转移回放更准，分数更低 |

Tycho 原文的判决句（必须原文级对待，不是我们的发挥）：

> transition match shows whether a simulator reproduces observed dynamics, not whether it has identified the objective or whether consulting it improves the next action.

他们还有一局解剖：`sk48` 上 builder 反复报告转移被精确复现，但目标没落地；13 次 builder、314 个计费动作、**0 关**。同一局里 Trigger 反而过了 8 关。这是“完美 T + 错误/未锚定 G”的现场尸检。

因此：V1 的 ITE-JVS 必须把目标从“把 V 收到单点 (T,G)”改成“把 V 收到**决策区**”。方案名字改为 **ITE-DRVS**（Identify-Then-Execute with Decision-Region Version Space）。结构仍是联合版本空间 + 相变，但效用函数换成 Decision Region Determination。

### 0.3 验证状态（诚实）

| 已成立 | 未成立 |
| --- | --- |
| DR-JMGI 是当前证据下**唯一最大瓶颈** | ITE-DRVS 已在我方 27B + 真实引擎上跑出相变 |
| 跨领域理论与 ARC 家族测量收敛到同一对象 | 它已是可上传的最完美提交成品 |
| 完整 T、更大模型、堆工具、公开 25 均值，都是正交方向 | J1–J6 CPU 判决已绿 |

在 J1–J6 变绿之前，任何“满血实现后直接提交”都会把未验证实现误差写进 Private 决策。这正是你禁止的简化/弱化/错误。

---

## 1. 第一性原理：这场比赛在数学上到底优化什么

去掉 ARC 包装，评测对象做一个生成式过程：

1. 隐藏环境从未知分布 `𝒟` 抽一个游戏，真实对象是 `(T*, G*)`。  
   `T*`：可含部分可观测、动画相位、计时器的转移。  
   `G*`：**过程**，不是标量奖励；是“怎样才算过关”的程序。
2. 智能体从第一帧开始，不知道 `(T*, G*)`，也没有自然语言任务。
3. 每个改变环境的 Action 计入 `n`。内部推理、回放历史、写程序、在假设上规划，**不计 Action**。
4. 过关得分 `(h/n)²`，methodology 单关 cap 1.15，关号加权。未过终关则整局上限被封。
5. Kaggle：**每个环境只能 `make()` 一次**。
6. Private 的 `(T*, G*)` 被设计成不能靠记忆公开 25 局得到。

这不是监督学习、不是标准 RL、不是“目标已知的系统辨识”、不是“动力学已知的 IRL”、不是 ARC-1/2 的静态程序合成、也不是已知 MDP 上的规划。

这是：

**未知 (T, G) 的 Bayes-Adaptive POMDP，效用是“过关”减去“动作平方惩罚”，且只能玩一局；并且最优信息收集的对象不是全部参数，而是决策区。**

形式化（V2）：

```
信念     b_t = P(T, G | o_{0:t}, a_{0:t-1})
决策区   R(π) = { h ∈ V_t | planner(h) 与 π 给出同一套获胜程序 }
停止     当存在 π* 使 V_t ⊆ R(π*)     # 不是 |V|=1
动作     若未停止：选能最大切割决策超边的 Action（HEC / T-optimal / maximin）
         若已停止：在 π* 上执行，LLM 沉默
```

V1 的目标 `H(V)→0` 是科学发现目标。  
Private 金牌的目标是 **Decision Region Determination**：把不确定性推进一个决策区。  
雷达传感管理里，这件事叫 Expected Risk Reduction，不是 raw EIG。  
医学鉴别诊断里，这件事叫“只做会改变治疗方案的检查”。  
Platt (1964, *Science*) 把它叫 Strong Inference：设计能排除至少一个对立假设的关键实验，而不是收集更多同类观察。

**最大瓶颈就是：现有系统没有一个正确、可认证、游戏无关的决策区对象 `R`，因此既不会选“切割超边”的 Action，也不会在该切到执行的时候停下识别。**

---

## 2. 为什么 T 和 G 必须联合，而且必须是决策相关的联合

### 2.1 可识别性耦合（V1 仍成立）

- 没有 G，不知道 T 建完没有：装饰动力学永远没收完。  
- 没有 T，无法检验过程型 G。  
- `level_completed` 同时约束 T 和 G。拆开更新丢掉最强似然。

### 2.2 新的一层：可识别性 ≠ 决策可识别性

即使联合后验存在，如果目标是完整 T，系统仍会：

1. 把预算花在与获胜无关的相位 / 背景周期上（A5：grid hash 假 no-op 38/47）。  
2. 得到一个回放很准、但目标错误的模拟器，然后在错误 G 上规划到死（Tycho `sk48`）。  
3. 在公开局上“识别过度”，把局特异细节编进 T，Private 上这些细节 0% 触发。

所以联合是必要的，**完整联合不是充分的，也不是最优的**。

决策相关联合的停止条件：

- 剩余假设对“下一步该不该点这个对象 / 该不该走这条过程”意见一致；或  
- 剩余假设都能在已认证的 T 碎片上规划出同一类获胜程序。

此时再收集信息的 EIG 对 **RHAE 风险** 为 0，即使对完整 T 的 EIG 仍很大。继续探测就是 Shake-up 受害者的典型动作：在公开局上把 T 调到过拟合精度。

### 2.3 公开集把耦合解开了，隐藏集没有

公开 25 局：人已经把许多 G 注入迭代循环（看过游戏、录像、讨论、甚至源码）。系统常常只需识别 T，或套模板。  
隐藏集：T 和 G 都新，而且是新组合。  
**Shake-up 的统计学本质不变：Public 测缓存命中率，Private 测线上决策区收缩功率。**  
V2 只是把“识别功率”从“完整 (T,G)”改成“决策区 (T,G)”。

---

## 3. 跨领域证据：打开搜索范围之后，这个问题其实有名字

检索刻意扩到“看起来不相关”的领域。收录标准只有一条：它是否帮助一个智能体在陌生环境里用最少干预，把 (T,G) 收到**会改变决策**的等价类。

### 3.1 决策理论主动学习 / 超边切割（AISTATS 2014）

Javdani, Srinivasa, Bagnell：《Near Optimal Bayesian Active Learning for Decision Making》。

问题不叫“降低假设熵”，叫 **Decision Region Determination (DRD)**：假设空间上有重叠的决策区，目标是尽快把剩余质量推进**单个决策区**。他们证明：切决策超边（Hyperedge Cutting）的贪心策略对不可计算最优策略有竞争比，且目标是 adaptive submodular。

**迁移**：ITE-DRVS 的 Action 选择不是 `argmax EIG(V)`，是 `argmax 期望切掉的决策超边质量`。两个 (T,G) 若给出同一获胜程序，就不值得花 Action 去区分它们。

### 3.2 目标导向贝叶斯实验设计（GO-OED, 2024）

常规 BOED 最大化参数上的 EIG。GO-OED 最大化**感兴趣预测量 QoI** 上的 EIG。当我们关心的不是全部参数、而是非线性 QoI 时，两者会选出完全不同的实验。

**迁移**：我们的 QoI 是“当前决策区的获胜程序”，不是“完整转移表”。对装饰相位做实验，参数 EIG 高，QoI EIG 低。

### 3.3 T-最优设计 / 模型判别（Atkinson & Fedorov 1975 起）

统计实验设计里，若目标是判别两个竞争模型，最优输入最大化预测均值的分离（T-optimal），而不是最小化参数协方差（D-optimal）。贝叶斯推广与分类器近似判别后验也已成熟。

**迁移**：ACTION6 的坐标不是随机激励，是让剩余 (T,G) 的**下一步预测分歧最大**的点。64×64 穷举是最差 T-设计。

### 3.4 雷达 / 传感器管理：信息驱动 vs 任务驱动

电子扫描雷达文献把传感动作分成两类：最大化熵降（information-driven）与最小化任务风险（task-driven / Expected Risk Reduction）。当分类错误的代价不均匀时，raw EIG 会去跟踪不重要的目标。

**迁移**：RHAE 的平方惩罚 + 后关加权，就是不均匀任务风险。后关权重大，允许稍长识别；但识别动作必须降**过关风险**，不是降“我对背景闪烁有多确定”。

### 3.5 分子生物学：Platt Strong Inference（Science, 1964）

系统步骤：对立假设 → 关键实验（每种结果排除至少一个假设）→ 干净结果 → 对剩余假设再分叉。Platt 批评“方法导向”的忙碌实验：设备、计算、讲座变成目的本身。

**迁移**：v20/R1 全 flag 堆叠就是方法导向的忙碌实验。LLM 在工具里循环，从不设计能排除一个 (T,G) 的关键实验。ITE-DRVS 的每个计费 Action 必须是 Platt 意义上的 crucial experiment。

### 3.6 临床鉴别诊断

急诊医生不重建完整生理模型。他们维持鉴别清单，只做**会改变处置**的检查。阴性结果和阳性结果一样有排除力。过度检查既花钱也延误治疗。

**迁移**：完整 T = 全身 CT；决策区 = 会改变治疗的鉴别。occam 8 局 0 分 = 解剖做完了，诊断没做。Tycho `sk48` = 解剖完美，开错刀。

### 3.7 WorldCoder 的乐观约束（NeurIPS 2024）

Tang, Key, Ellis：世界模型是 Python `transit_code` + `reward_code`。两个逻辑约束：

1. **Consistency**：必须解释已观察轨迹。  
2. **Optimism**：模型必须使 planner 认为目标可达。没有 φ2，难环境解不了。

**迁移**：只有 retrodict 的 V 会被无菌 T 填满（能解释历史、永远推不出 G）。必须要求：至少有一个 G 在当前 T 碎片上可规划。这正好杀死 `sk48` 类失败。

注意：WorldCoder 通常**已知 mission 字符串**。ARC-AGI-3 把 mission 也拿走了。所以我们不能抄它的 reward_code 接口，必须把 G 放进联合假设，并用 level-up / 死亡等弱信号约束它。

### 3.8 EMPA / TheoryCoder / Theory-Based RL

Tsividis 等：人类快速学游戏 = 对象类型 + 物理/意图属性 + 理论驱动探索 + 模型上规划。TheoryCoder / TheoryCoder-2（2025–2026）把抽象从人手交给程序。

**迁移**：人类基线不是手快，是决策区收缩快。Core Knowledge 谓词（对象、接触、容纳、计数、可逆、周期）是合法先验；游戏名词不是。

### 3.9 SYNTRA（NeurIPS 2025）

把程序综合当成有限假设类上的主动学习。查询选择是 **greedy maximin**：选最坏情况下淘汰假设最多的输入。并在 MiniGrid 程序世界模型上验证。

**迁移**：host 计算 maximin / HEC，禁止 LLM 自报“这个实验很有信息”。

### 3.10 Iso-Dream / Iso-Dream++（NeurIPS 2022 / TPAMI 2023）

用逆动力学把可控转移与不可控视觉动力学拆开。混在一起的世界模型学不好控制。

**迁移**：这就是 A5 的理论名。状态键必须分离：动作条件分支 vs 动作无关分支。把闪烁编进 T 的身份，版本空间被污染。

### 3.11 Factored BA-POMDP；联合学 T 和 R

Katt 等：对状态和模型维持联合后验。  
Benac 等 ITL（2026）附录 B：在未知奖励时**联合**学 T 和 R，迭代保持约束线性。

**迁移**：数学对象就是 `P(T,G)`。他们用参数/凸优化；我们用程序版本空间，因为 ARC 的 (T,G) 是离散、可执行、可证伪的。

### 3.12 价值等价 / 任务有用模型（Grimm 2020；Lambert 2020）

Tycho 自己引用：全局精确的动力学可以对当前决策无关；任务有用的模型可以抽象掉大部分可观察细节。

**迁移**：这是决策区在世界模型文献里的旧名字。ITE-DRVS 把它做成控制律。

### 3.13 概率程序上的自动实验设计（2016）

把对立理论写成概率程序，在实验空间里自动搜高 EIG 实验。科学家的工作是声明理论和实验空间，不是手梳实验。

**迁移**：LLM 声明候选 (T,G) 程序；host 在 ACTION1–7 × 对象提案上搜 maximin 实验。

### 3.14 其它同构（简记）

- **软件 delta debugging**：找最小相关失败子集，不是复述全部日志。  
- **密码区分攻击**：只构造能区分两个假设的输入，不恢复全部内部状态。  
- **自适应临床试验**：停止规则看决策（是否改治疗），不看是否把生理参数估完。  
- **XLand / AdA**：试到认出正确状态就停。停止条件是识别相变，不是步数用尽。  
- **交互接地学习 / Reward Machine 推断**：从无奖励轨迹学非马尔可夫任务自动机——G 本来就是自动机，不是标签。

---

## 4. ARC 家族与高分队：能挖到的重要细节（不编造）

### 4.1 官方 / Astra（2026-09-03）

- 理解机制后，96% 的关比人类中位更少动作；平均少 51.7%。模式接近二元。  
- 行为：当场压成紧凑符号世界模型 / 自创代数简写，记录对象、坐标、规则、未完成计划。  
- Chollet：harness 能力在向模型内部转移。  
- **Kaggle 含义**：上限证明“识别后执行”能超过人类效率。金牌缺口是 27–31B + 9h + 断网下如何稳定触发**决策区相变**，不是再堆聊天循环。  
- Astra 单题约 $360、adapter harness 保留不透明推理状态。不能当 Kaggle 配方抄。

### 4.2 Tufa Duck（Milestone 1 冠军，现网约 4.71）

- 把游戏编码成编程问题；REPL；多模态。  
- **手写专用工具有害**（官方原文级）。  
- 讨论区独立观察：几乎与关卡复杂度无关，要么找到 pattern 要么找不到。  
- 他们明确写过：开发时主要在最大化**公开局**分数，设计决策未充分消融。这是 Shake-up 风险的自我供词，不是攻击。  
- 可迁移：极简 harness + 编码问题。不可迁移：把公开局调参当 Private 代理。

### 4.3 Tycho（社区公开 Demo 100%，Opus 5 / GPT-5.6 Sol）

可核验、且对我们判决最硬的细节：

1. 形式化为带渲染的确定性 Moore 机；明确写出 **task-equivalent models** 与信息收集动作。  
2. **Active abstraction**：不仅建模型，还决定何时建、修、用、绕过。  
3. 匹配实验：强制把 T 修得更准（Trigger 83.07）**差于**按需建模（88.49）。  
4. `sk48`：精确 T + 未锚定 G = 314 动作 0 关。  
5. 动画帧 / 过关帧 / 死亡帧与可行动帧分开——这是完整状态键的一部分。  
6. 100% 用的是前沿 API，不是 27B。成本约 $3k。不能把 100% 当 Kaggle 可复现分数。

**对我们的创新点**：Tycho 把“何时用模型”交给前沿 actor 的元推理。27B 做不好这件事。Kaggle 上必须把元推理**从 LLM 挪到 host**：决策区是否已经闭合，由 host 计算，不由 27B 感觉。

### 4.4 Retrodict（社区 99.9%，$654）

官方一行描述必须当算法原则：

> logs every frame and requires rule hypotheses to retrodict recorded history before spending live actions.

实现细节：先文本推理；**只有卡关才升级**到可执行模拟器。

**对我们最重要的免费午餐**：对已记录历史做硬回放，**RHAE 代价为 0**。因此每个观测之后的第一算子永远是 retrodict 消除，不是新 Action。Action 只在“剩余假设在决策区上仍分歧”时才买。V1 写了硬消除，但没有把“免费回放优先”写成铁律。V2 写成铁律 0。

### 4.5 Rodionov / baseline1（arXiv:2607.15439；社区约 99%）

组件消融：文本 / 灵活可执行 / 简化提示 / 固定接口 + 精确回放验证。  
验证变体全程第一，但更费资源。在 `max` 推理上，**文本变体也能做完全部公开关，且比人类少 41% 动作**。结论：在前沿 max 上，可执行世界模型不是公开集完成的必要条件；验证仍提高分数并在更低 effort 上成功。

**Kaggle 含义反过来**：27B 没有 max-frontier 的隐式沙盒。我们**必须**外化可执行 (T,G)。但不能外化成 Trigger 那种强制完整 T。

### 4.6 其它社区系统（只取结构，不取分数神话）

| 系统 | 可核验结构 | 注意 |
| --- | --- | --- |
| OPINE-World | CEGIS：一个行动、一个对抗改引擎；对象中心；贝叶斯效应统计 | 78.4；假设可观察马尔可夫 |
| Schema | 可执行假设 + 全历史回测 + **discriminating probes** + 失配作废动作队列 | 98.98 是条件多模型选更好轨迹，不是单通道 |
| PRO-LONG | 只给结构化日志 + grep/Python，不强制 WM | 说明持久证据本身就是杠杆 |
| NOOA | 可复用 NumPy helper + markdown 记忆 | 跨局记忆有 Shake-up 风险 |
| DreamTeam | 六角色 + 运行时 WM | 38%，贵，角色通信走文本 |
| occam | 纯符号；17/25；**8 局 0**：BP35, G50T, LF52, R11L, SB26, SC25, SU15, TR87 | 地图型 T 的天花板 |

### 4.7 Daniel Franzen（当前 Public 约 7.63）

已公开的是 ARC-2025 / ICML 2025：*Product of Experts with LLMs: Boosting Performance on ARC Is a Matter of Perspective*。同一 LLM 既做生成又做打分；多视角增强的似然连乘选解。

**2026 交互赛具体实现未证实。**  
可迁移的结构（不是他们的代码）：对同一个 (T,G) 在多种**完整状态视图**（不同分割、不同相位代理、颜色置换对称）下打分，连乘淘汰“只在一种视图上碰巧成立”的假假设。  
禁止迁移：把公开局的数据增强当 Private 特征。

### 4.8 mostik.ai（当前 Public 约 7.51）

公司页：冻结模型之间的 latent bridge，不经文本传内部状态。公开演示是 753B 只做 prefill、4B 做 decode。他们声称把该方法用于 ARC-AGI-3，**细节不披露**；第三方写明“不能视为充分外部核验”。队规模 15 人 vs 队限 8，合规未决。

**不可迁移**：753B、在线依赖、未证实的比赛配置。  
**可迁移的唯一结构**：模块之间不要传冗长自然语言，传结构化状态。这正好是 host 侧版本空间，不是 latent 神经网络桥。Kaggle 断网也无法跑他们的桥。

### 4.9 高分队不公开时仍能确定的一件事

所有独立证据——Astra、Tufa、Tycho 匹配实验、Tycho `sk48`、Retrodict 免费回放、Rodionov 验证、occam 8 零、Schema 的 discriminating probes、OPINE 的 CEGIS、我方 11 次测量——都指向**识别/决策区相变**。  
没有任何一条指向“更大分类器”或“公开局模板”。  
没有一条支持在 27B 上复制 mostik 的算力通道。

---

## 5. 我方失败如何被同一个瓶颈解释

| 测量 | DR-JMGI 解释 |
| --- | --- |
| prompt 干预 0.68/0.75 < 0.98 | 扰动的是未识别时的表面策略，没有 `R` |
| 未认证驾驶 0.57/0.74 | 在错误决策区上执行；相变开关被提前按下 |
| 全 flag 0.31/0.135 | 方法导向忙碌实验；从不做 crucial experiment；token 先死 |
| grid 假 no-op 38/47 | 状态身份∈T；错键 = 错 V = 切错超边 |
| 公开 1.91 / 隐藏 0.98 | 公开局部分 G 已被配方看见 |
| S8 微正 1.00 | 工具只在模型自己已接近决策区时有用 |
| occam 8 零 | T 地图型决策区能闭合，过程型 G 的决策区从未出现 |

继续优化 Duck 提示词、继续加顾问工具、继续在公开 25 局调参，都是在最大瓶颈的**正交方向**上烧资源。

---

## 6. Shake-up：受害者机制与受益者机制

### 6.1 受害者的充分条件（满足任一条就危险）

1. 策略依赖公开游戏身份、布局、颜色、固定动作序列  
2. 验证集是随机切的相似公开局，不是 held-out **机制** 和 held-out **目标类型**  
3. 把完整 T 回放精度当成功标准（Tycho Trigger 的公开集版）  
4. 探索策略在公开局上被调到“刚好够用”，对更长/更组合的隐藏目标过早 exploit  
5. 世界模型只记忆 (grid → 下一 grid)，不能迁移对象类型规则  
6. 用公开局人类知识（录像、源码、讨论剧透）当隐式 G  
7. 单次高分 seed，没有跨 seed CVaR  
8. 在 Public 上用更强模型 / 更多重试，在 Private 上无法复制  
9. 跨局写入颜色表、坐标、公开轨迹

### 6.2 受益者的充分条件

1. 零公开局身份特征进入策略  
2. 识别语言是组合算子，不是游戏词典  
3. 每局从 `b_0 = 通用先验` 开始；**先免费 retrodict，再买超边**  
4. 停止看决策区，不看 T 是否完整  
5. 硬消除；不能解释历史的 (T,G) 立即死  
6. 内部主指标：mechanism-held-out 上**首次决策区闭合步数** + OOD 过关率  
7. Public 涨但 held-out 决策区变慢 → 否决  
8. 宏跨局可迁移，但必须重新认证

当别人的公开特化在 Private 上集体归零时，能线上闭合决策区的系统相对名次上升。这是 Public 中游、Private 金牌的经典路径，也是 ARC-1/2 测试时识别/精炼赢家的同一结构。

---

## 7. 最强候选满血方案：ITE-DRVS

名称：Identify-Then-Execute with Decision-Region Version Space。  
这是对 DR-JMGI 的直接解，不是模块拼接。

相对 V1 ITE-JVS 的**必须改动**（不是措辞）：

1. 目标从 `|V|=1` 改为 `V ⊆ 某个获胜程序决策区`  
2. Action 从参数 EIG 改为 HEC / T-optimal / maximin（决策超边）  
3. 铁律 0：免费 retrodict 永远先于计费 Action  
4. 双约束：Consistency + Optimism（WorldCoder φ1∧φ2 的联合版）  
5. 状态键强制隔离可控 / 装饰动力学  
6. 27B 不做元推理；host 计算“决策区是否闭合”

### 7.1 假设语言

每个 `h = (T, G)`：

- `T`：`step_fn(state, action) -> state | UNKNOWN`  
  对象类型规则 ≻ 转移表插值 ≻ 短程序。必须能标 UNKNOWN，禁止瞎编。  
- `G`：`goal_proc(state, history) -> {progress, done, next_subgoal}`  
  过程，不是标签。

禁止游戏名词。只允许 Core Knowledge 谓词。

### 7.2 Host 侧决策区版本空间

```
V_t = { h = (T,G) |
         retrodict(T, history) ∈ {exact, UNKNOWN-safe}
         and G 与已发生的 level-up / 死 / 分数变化不矛盾
         and exists plan π_h 使 G 在 T 上可规划 }      # optimism

R_t 闭合  iff  存在 π* 对所有 h∈V_t，planner(h) 与 π* 决策等价
```

- 硬消除。反例全局共享。  
- `|V|` 并列且决策等价时，用 MDL 选更短的代表来执行，不必再探测。  
- 状态键 = grid + available_actions + level + 相位代理 + 最近转移 + **可控/装饰分离标记**。禁止纯 grid hash。

LLM 的唯一合法工作：从当前 V 的缺口提出新的候选 T 或 G 程序。它不选 Action，不估 EIG，不写隐藏记忆，不宣布“我已经理解了”。

### 7.3 动作选择

对每个合法动作 a（ACTION6 只对对象/显著点提案）：

```
Split(a)  = 剩余假设对 a 的预测结局的划分
HEC(a)    = 该划分切掉的决策超边质量的期望
Prag(a)   = 已闭合决策区上，π* 指定的动作
```

```
if not region_closed:
    if max HEC == 0:
        禁止再探索；若 optimism 失败则让 LLM 提案新 G，否则 RESET/换子目标
    else:
        a* = argmax HEC          # 关键实验，不是漫游
else:
    a* = π*                      # 执行；LLM 沉默
```

EIG≈0 且 HEC≈0 的动作禁止在识别相出现。这把“探索烧分”变成可计算量。

### 7.4 相变开关（铁律 2 的正确形式）

- 未认证、决策区未闭：禁止驾驶。只允许 HEC 探测。  
- 部分认证：只在已认证 action 类型上规划；其余继续探测。  
- 决策区闭合：planner 开车，LLM 沉默。  
- mismatch：立刻回识别，反例入库。  
- T 回放变准但 G 未锚定：视为**未闭合**（`sk48` 条款）。禁止因 T 变准就开车。

### 7.5 G 的弱信号（不靠猜）

按强度：

1. `level_completed` 前后的最小状态差  
2. 分数/关卡计数器单调性  
3. 死亡 / GAME_OVER 的充分条件（负目标）  
4. 对 ACTION1–4 有稳定响应的对象 = 可能的 agent；其与稀有对象的空间关系是 G 候选（EMPA）  
5. Empowerment：最大改变未来可达集的状态，更像中间目标

禁止：公开局“按钮在右下”这类先验。

### 7.6 跨局记忆

编译成功的只有：谓词、实验宏、失败类型（循环、无效应、相位隐藏状态）。  
禁止：颜色表、坐标、游戏名、公开轨迹。  
宏必须重新 retrodict，失败即丢。

### 7.7 与旧代码的关系

| 旧层 | 去留 |
| --- | --- |
| P 对象/转移表 | 留，状态键重写；frontier 升级为 HEC |
| W 认证 | 升为对 (T,G) 联合 retrodict + optimism；认证后接通 planner |
| G 目标工具 | 重写为过程程序 + 弱信号 |
| 长工具 / 全 flag | 删或永关 |
| occam S 驾驶 | 仅当过程型 8 局与 OOD 上证明能贡献 G |
| Duck/Gemma | 地板。识别引擎挂在 host |

若 7 天 CPU 内不能在真实引擎导航局上出现“免费 retrodict → HEC → 决策区闭合 → 0 token 执行通关”，则重写 agent 主循环。旧代码量不是理由。

### 7.8 为什么这是顶会级主张而不是拼盘

可发表的新主张只有一条，必须守住：

> ARC-AGI-3 的分数由未知 (T,G) 的**决策相关可识别性**与识别代价决定。把 T 识别和 G 识别拆开，或把目标设成完整转移回放，或用 LLM 策略代替 host 侧决策区，都会在隐藏集上产生 Public→Private 坍塌。联合版本空间上的超边切割相变，是同时提高 hidden 覆盖率与动作效率的充分结构。

已有模块各覆盖半边：

| 工作 | 有 | 缺 |
| --- | --- | --- |
| WorldCoder | 程序 T + 乐观 | 已知 G |
| EMPA / TheoryCoder | 理论 + 探索 | 不在 Kaggle 约束 / 常已知奖励结构 |
| SYNTRA | maximin 消假设 | 静态测试输入，不是计费 Action |
| Tycho | 可执行 WM + 何时用模型 | 元推理靠前沿模型；匹配实验已证明完整 T 有害 |
| Retrodict | 先回放再行动 | 卡关才上可执行层；G 仍在 LLM 里 |
| occam | 符号 T + 规划 | 过程型 G |
| 我方 P/W/G | 拆开的工具 | 无联合 V，无决策区，无相变 |
| BOED / HEC / GO-OED / 雷达 ERR | 决策相关信息 | 不是程序 (T,G)，不是 ARC |

拼起来若没有**联合后验 + 决策区目标 + host 超边 + 相变**，仍然不是 DR-JMGI。

---

## 8. 低成本验证：如何知道我们在打最大瓶颈

GPU 恢复前，只做能判决“决策区相变是否出现”的 CPU 实验。公开 25 均值仍不是主指标。

### J1 — 状态键

A5 的 8 局假 no-op 必须全过。不过 = V 被污染。

### J2 — 已知决策区的执行下界

在 occam 已解导航局，把真实 (T,G) **注入**并标记决策区已闭。  
成功：动作数接近 occam / 人类，LLM 调用 ≈0。  
失败：相变开关或 planner 是实现错，不是理论错。

### J3 — 只给 T、不给 G

成功：用 level-up 弱信号恢复 G，识别步数有上界。  
失败：G 通道是墙（`sk48` 再现），优先强化 7.5。  
对照：若系统因 T 回放很准就开车，必须判红（Tycho Trigger 条款）。

### J4 — 只给 G、不给 T

成功：HEC 集中在该过程相关对象，不是随机点。  
失败：超边实现错。

### J5 — 联合空白

occam 0 分 8 局 + 自建 held-out 机制/目标组合。  
主指标：是否出现**决策区闭合事件**；闭合前 HEC 动作占比；识别步数；过关率（次要）。

### J6 — 污染测试

注入公开局颜色/布局统计。OOD 上升 = Shake-up 受害者，否决。

### J7 — 新：完整 T vs 决策区（Tycho Trigger 复现）

同一批局，比较“强制修到转移回放 100%” vs “决策区一闭就执行”。  
若前者动作更多或过关更少，则 V2 对 V1 的修正被引擎证实。

成功/失败必须先分清：理论错 vs 实现错 vs 预算不足。一次失败不杀 DR-JMGI。

---

## 9. 资源与取舍

单位 GPU 时间的最高价值排序：

1. 证明决策区相变在真实引擎上存在（J2）  
2. 证明 HEC 比随机/frontier/参数 EIG 更少动作达到同一决策区（J4/J7）  
3. 证明过程型 8 局出现非零闭合（J5）  
4. 才轮到基座 27B vs Gemma-4-31B  

禁止：为恢复 1.91 公开地板烧额度；为 Public 涨 0.2 烧额度；为未过 Gate 的创新烧额度；为复制 mostik/Astra 算力通道烧额度。

提交门槛（维持 V6）：本地电池全绿、正确 RTX 6000、mechanism-held-out ≥ 公开健康分 40%、预估 Private ≥4.5 才 Submit。冲金牌看 ≥5.0。

---

## 10. 决策

若只允许做一个创新，就做 **DR-JMGI**。  
若只允许修一层代码，就修 **决策区版本空间 + 免费 retrodict + host 超边 + 相变开关**。  
若只允许看一个内部指标，就看 **mechanism-held-out 上的首次决策区闭合步数**。  
若只允许记住一个外部事实，就记住 **Tycho：更准的 T 可以带来更低的 RHAE；sk48：完美 T + 未锚定 G = 314 动作 0 关。**

做对这件事：Private 金牌与 Shake-up 受益是同一条因果链上的两个结果。  
做错这件事：无论 Public 多高，都在为别人的 Shake-up 当垫子。

---

## 11. 检索范围与来源（2026-09-07）

### 直接相关

- docs.arcprize.org/methodology；toolkit/competition_mode  
- arcprize.org/blog/astra（2026-09-03）  
- ARC-AGI-3 Technical Report  
- arcprize.org/leaderboard/community  
- Tufa Duck writeup / tufalabs.ai/research/duck-harness；Kaggle 717133  
- Tycho arXiv:2607.28287；github.com/NIMI-research/Tycho  
- Retrodict github.com/ryanbbrown/Retrodict  
- Rodionov arXiv:2607.15439；2605.05138  
- occam README  
- EXPERIMENTS.md / A5  
- Kaggle LB 2026-09-07  

### 顶会 / 顶刊 / 预印本（打开范围）

- Javdani et al., AISTATS 2014, Hyperedge Cutting / DRD  
- Rainforth et al., Modern Bayesian Experimental Design, 2023  
- GO-OED, 2024（目标导向 EIG）  
- Atkinson & Fedorov T-optimal；Bayesian discriminating designs  
- Foster et al., Variational BOED, NeurIPS 2019  
- Platt, Strong Inference, *Science* 1964  
- Tang, Key, Ellis, WorldCoder, NeurIPS 2024  
- Tsividis et al., EMPA / Theory-Based RL  
- Ahmed et al., TheoryCoder / TheoryCoder-2, 2025–2026  
- Lee et al., SYNTRA, NeurIPS 2025  
- Pan et al., Iso-Dream, NeurIPS 2022；Iso-Dream++, TPAMI 2023  
- Benac et al., Inverse Transition Learning, 2026（联合 T+R 附录）  
- Katt et al., Factored BA-POMDP  
- Sekar et al., Plan2Explore, ICML 2020；LEXA, NeurIPS 2021  
- Franzen et al., Product of Experts, ICML 2025（**非**已证实的 2026 交互实现）  
- Grimm / Lambert value equivalence  
- Ouyang et al., Practical OED with probabilistic programs, 2016  
- 雷达 ERR / information vs task-driven sensor management  
- Learning Task Automata from unknown environments, 2022  
- Active Reward Machine Inference, 2026  

### 明确标 UNVERIFIED，禁止写进评分器或当事实提交

- 隐藏集约数 110/135 拆分  
- 人类基线是否固定 10 人；5× 动作硬截断  
- Overview 100% cap 与 methodology 1.15 如何落地  
- occam / Schema 隐藏集分数  
- mostik 的 Kaggle 方法与合规  
- Franzen 2026 交互赛实现  
- 精确金牌名次随并队变化  

---

## 12. 对“最完美方案”一句话的最终态度

**DR-JMGI 是当前能确定的最大瓶颈的最本质。**  
**ITE-DRVS 是当前能确定的、直接打在该本质上的最强候选满血方案。**  

它还不是“已经在我方引擎上验证完毕、GPU 恢复即可上传提交”的成品。  
把候选焊成默认提交 agent，会重复铁律 2 和 Tycho Trigger：方向对，目标函数或相变接错，分数更差。

下一步只允许一件事：用真实引擎 + mock LLM 把 J1–J7 做成完整准确的判决实验。任何一条红，停在那一层修到满血，不进提交回路。
