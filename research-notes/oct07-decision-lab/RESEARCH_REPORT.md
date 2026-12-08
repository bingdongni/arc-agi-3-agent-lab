# ARC-AGI-3：金牌目标研究与当前决策

研究截面：2026-10-07，北京时间。目标是最终Private金牌、未见机制适应和可靠执行。**当前决策为HOLD，不上传、不提交、不启动GPU。** 已获得有价值的诊断和可证伪研究方向，但没有独立证据证明任何当前候选具有很高的最终金牌概率。隐藏任务、未来竞争对手和随机轨迹未观测，不能科学地保证金牌或零错误。

本轮保存并校验57份来源快照，合计4,431,655字节；索引241/241个讨论主题元数据，保存18个主题的消息响应；查询26个前排相关账户，返回6份公开Notebook，读取3份源码快照。另沿用并重新对照[10月1日报告](E:/Kaggle/arc3-research-20261001/RESEARCH_REPORT.md)的研究材料，不把重复材料称为新发现。索引不等于读完241帖，消息响应不保证分页和后续回复完整，公开查询不能揭示私有方案。来源、时间及SHA256见[source_manifest.json](E:/Kaggle/arc3-research-20261007/source_manifest.json)；哈希验证完整性，不验证作者论断。

## 1. 目标和比赛前提

**前5%是银牌，不是金牌。** [Kaggle奖牌规则](https://www.kaggle.com/progression/competitions)对1000+队给出金牌名额`10 + floor(N/500)`。本轮网页约3,876队，金牌标记到17名；榜单快照第17名34.30、第18名34.21、第一名55.89。它们都是当时Public成绩，不能当成最终Private门槛，更不能拿demo分数与它们直接比较。

最终截止北京时间**2026-11-03 07:59**，入赛和合队截止**10-27 07:59**。每日最多1次提交、最终最多选2次、队伍最多8人。CPU和GPU Notebook均最多9小时、评测断网。目标大模型硬件为RTX PRO 6000 Blackwell Server Edition、96 GB，`g4-standard-48`；官方还提供CPU等其他运行选择。

25个演示游戏与110个隐藏评测游戏不同，隐藏Public/Private各55。主办方在[729985](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)确认：一次提交已运行两个集合，最终选择后不重跑。不能等最终重新采样改善某次轨迹。

官方提供的引擎/演示文件约48.97 MB、148文件，额外模型权重和runtime才可能很大。本轮没有新下载比赛全量数据、模型或大型runtime，也没有新增环境。全部新增研究文件在E盘。

完整实施相关审查见[RULES_REVIEW.md](E:/Kaggle/arc3-research-20261007/RULES_REVIEW.md)，覆盖比赛专用条款及全部18项一般规则。关键限制包括：Competition Mode每环境单次make、单scorecard、仅关卡reset、不读取进行中scorecard、未玩游戏计零；开放系统/模型/权重、外部资产许可及可获取性、获奖代码和复现交付；禁止人工标注或预测validation/test记录、隐藏源码访问及跨队私下分享。

## 2. 评分机理与直接瓶颈

[当前官方评分](https://docs.arcprize.org/methodology)与本地官方wheel一致。第k关human baseline为h_k、累计计分动作a_k、总关数L：

```text
s_k = min(115, 100*(h_k/a_k)^2)  # 已完成且a_k>0，否则0
W = L*(L+1)/2
S_game = min(sum(k*s_k)/W, 100*sum(k for s_k>0)/W)
S_total = mean(S_game over all evaluated games)
```

115上限在平方后施加，不是`min(1.15,h/a)^2`。在正常正baseline条件下，只完成前m关的游戏最高分为`100*m*(m+1)/(L*(L+1))`。例如8关游戏只完成前3关，即使动作极高效也最多16.67分；完成前6关最高58.33分。因此发现机制后迁移到深关的价值很大，早期探索也必须计分，不能移到免费的发现阶段。

审计执行官方wheel中已核验的纯评分类，512组边界输入吻合；重算以下50条真实游戏记录均与存档得分一致。wheel SHA256为`aeca1663db342e91cb8fc96cf0c83e2fa39db1640bc1298e80a8d522e3af70f3`。

| 已有运行 | demo均分 | 固定完成关数下的最高分 | 完成关数 | 完整游戏 | 零分游戏 | 游戏阶段时长 |
|---|---:|---:|---:|---:|---:|---:|
| base | 42.678 | 46.238 | 97/183 | 8/25 | 2 | 7333秒 |
| schedule | 45.744 | 49.078 | 107/183 | 8/25 | 0 | 7329秒 |

来源：[audit_results.json](E:/Kaggle/arc3-research-20261007/audit_results.json)。固定已完成关数时，纯动作效率优化的平均空间分别只有3.56和3.33分；未完成关卡是更大的直接分数缺口。不能从此反推“更长推理必然有效”，也不能判定所有失败都由同一个认知缺陷导致。

成对目录差值为+3.066，25游戏中11改善、7同分、7下降。demo目录重新加权的2.5–97.5百分位为[-7.965,15.136]，**不是隐藏集置信区间，也不是模块因果收益证据**。每配置只有一次记录，且demo已用于开发。demo45.744不能证明Public34.30以上或Private金牌。

动作数与history全部对齐，记录时间有效；token账有重要差异：base13游戏、schedule11游戏的history+final和solver_note计数不一致，总差分别75,109和119,150 token。重试、回滚或未入history的调用等归因尚未全部完成，不能用动作history直接训练成本/解题hazard估计器。token与得分的相关性也不识别继续计算的因果价值。

## 3. 实现是否完整：本轮发现与修复

已有Kaggle `bingdongni/arc3-fable` 在约6秒报`TypeError: unhashable type: 'dict'`：安装cell中`_ns={{...}}`构造含字典的集合，算法和模型尚未启动。这个失败不评价算法有效性。本轮已修复该安装包装的5处双花括号，两个嵌入算法源码字符串保持不变；没有上传修复。

新增[fable_probe.py](E:/Kaggle/arc3-research-20261007/fable_probe.py)在E盘临时沙箱复制本地Agent，只执行审查过的标准库core/patch和新增方法。五个安装锚点匹配，首次`applied`、重复`already applied`；13个方法及4个外部调用位置存在。合成fixture实际产生indicator提示、pin日志，验证restore/forget以及关闭flag时不发内容。原始Agent未改动，沙箱已清理。这仍没有导入完整Agent、调用模型或运行真实游戏。

同时复现了以下五项反例，结果见[fable_probe_results.json](E:/Kaggle/arc3-research-20261007/fable_probe_results.json)：

| 缺陷 | 实际反例 | 影响 |
|---|---|---|
| 固定边框“noop” | 边缘像素真实变化，却输出`did nothing 1` | 把表征忽略误当动作无效 |
| 检测遗漏变成事实否定 | 未检测到候选小块，文本称没有动作移动指示器 | 缺失证据被错误写成不存在 |
| 预算条语义猜测 | 一段收缩线被描述成耗尽后关卡会reset | 相同视觉模式可有其他机制含义 |
| reset缓存混用 | 新尝试真实bar为12格、剩6格，却复用旧尝试20格、剩17格 | attempt证据污染，错误预算提示 |
| 事实标签过强 | 上述解释仍以harness-computed facts和ACK注入 | 错误先验可能锁定后续计划 |

当前Fable不能作为完整可信候选。安装修复只排除一个工程失败；没有消除这些语义与缓存问题，也没有验证行为收益。保留其代码作为审计证据，不把它判作“无用算法”或直接删除，以免混淆实现失败与方法失败。新候选不能继承这些未经证实的推断。

时限方面，两份本地Notebook原真实提交没有全局软截止，532分钟游戏预算叠加约668秒模型启动存在超9小时风险。本轮在两模式均加全局截止，预留600秒清理，并进一步把起点移到第一个执行单元，避免数据挂载、补丁和初始化后重新计时。记录见[runtime_repair.json](E:/Kaggle/arc3-research-20261007/runtime_repair.json)及[clock_origin_repair.json](E:/Kaggle/arc3-research-20261007/clock_origin_repair.json)。

最终nbformat校验发现新增计时单元的`id`字段不符合两Notebook原有的旧版schema，已仅移除该新增字段、保留原格式版本，并增加回归测试；记录见[clock_cell_schema_repair.json](E:/Kaggle/arc3-research-20261007/clock_cell_schema_repair.json)。尚未测量110游戏的取消/清理尾部及平台首单元前开销，也未验证每个阻塞调用均及时响应截止。修复降低特定风险，不证明不超时。两Notebook通过格式schema、IPython转换、Python编译和已识别静态陷阱检查；这不等于全仓库逐行验证或零bug。

## 4. 前排方案：能知道什么

| 队伍/公开材料 | 本轮Public快照 | 实际可研究内容 | 不能作的推断 |
|---|---:|---|---|
| Tufa Labs | 55.89 | M1 Duck源码、公开讨论 | M1不是当前系统；最新M2未公开 |
| face-of-agi | 37.94 | 约189 KB公开Notebook、模型/数据源元数据 | 6月版本不能绑定当前37.94方案 |
| NVARC3 | 37.51 | Richard Csaky公开Notebook约3.8 KB包装及依赖信息 | 258 MB runtime仅查元数据，未下载；包装不能揭示全部内部设计 |
| Lord Han Solo | 36.61 | 10月2日完整write-up、约17 KB Notebook；M2指明v293与runtime/source版本 | 当前最新版本不等于最好版本；不是最终Private成绩 |
| Daniel Franzen、Lohit Siriki | 见公开M2报告及前轮证据 | 历史、动画、持久模块、跨关证据、缓存、KV与并发 | 开放报告的分数与配置不代表NVARC3等当前秘密系统 |

Tufa在[742801](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/742801)明确不公布M2最新方案，担心大量同配置复制和高方差；最新[746010](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/746010)也有前排作者拒绝披露当前方案的原文。不能用猜测补全私有训练、模型或算法，更不能声称读到了“全部金牌方案”。

[Lord完整write-up](https://www.kaggle.com/writeups/lordhansolo/arc-agi-3-milestone-2)明确：单游戏Agent、Qwen3.8-Flash-Next、单Python工具、持久`save_module`及历史回归测试、卡关策略审计、动画、token历史限制、recurrent/prefix缓存、KV和并发优化。动画抽稀到16帧，并非完整原始动画的无损记忆。作者原文：`I cannot confirm that any of these changes improved the score. That would take A/B tests over many runs, and I did not have the compute for them.` 因此不能将某个模块归因为涨分。浏览器正文核验记录在[BROWSER_NOTES.md](E:/Kaggle/arc3-research-20261007/BROWSER_NOTES.md)；HTTP快照只得页面壳，未冒称完整文本存档。

讨论[743723](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723)报告许多附加模块未带来可分辨收益，世界模型可能未被使用，预测可不优于不变基线；目标误判线索来自作者特定模型/harness，未独立复现。[743319](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743319)和[739047](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739047)提示轨迹微调后长程no-tool-call崩溃与高方差。实施真实性和工具行为是独立于训练损失的评估项。

## 5. Astra、VISTA、AVO、Tycho与Kepler

| 成果 | 已核验事实 | 可迁移机制及边界 |
|---|---|---|
| [GPT-6 Astra官方](https://arcprize.org/blog/astra) | Semi-Private：Standard62.7%、约26K美元；Provider Adapter99.9%、约19K美元 | 持续推理状态、紧凑符号模型；Adapter保留opaque reasoning与compaction，不等于文本摘要；闭源API不能直接断网参赛 |
| [VISTA](https://arxiv.org/abs/2610.02200) | 原文、repo与固定commit的controller/runtime已读取；保留原始帧、按需inspect/history | 视觉证据检索价值；代码依赖闭源CLI，非可直接部署的离线参赛系统；作者不能排除公开游戏污染 |
| [NVIDIA AVO](https://developer.nvidia.com/blog/nvidia-avo-reaches-100-on-arc-agi-3-demonstrating-a-frontier-level-general-purpose-architecture-for-long-horizon-autonomous-agents/) | 25公开游戏、183关、100 RHAE、6,624动作，使用Claude Opus 5 | 长程记忆、工具、反馈与恢复；不是semi-private/private，和VISTA动作比较不是受控消融 |
| [Tycho](https://arxiv.org/abs/2607.28287) | 原文包含可执行模型、主动抽象、不同模型使用策略和成本诊断 | 模型验证与修正；公开任务、闭源模型和预算条件不能移作本赛隐藏提升 |
| [Kepler](https://arxiv.org/html/2610.00834) | 区分discovery、final-attempt、replay，并公开源码泄漏、对照重建harness、repair掩盖坏planner等失败 | 原始证据和执行检查有价值；最终回放高分不能认证第一次适应或符合本赛探索计分，空预测也不能称通过验证 |

这些成果说明系统设计值得研究，尚未建立“某个开放小模型在本赛9小时内达到这些成绩”的迁移证据。也不能把本聊天可用的模型能力当成Kaggle可调用模型能力。

## 6. 跨领域成果的形式映射

检索围绕有限预算下的未知目标/机制辨识、决策相关模型、部分可观测性、程序修正和评估偏差展开。相关性依赖目标和假设的映射，不依赖学科名字相似。

| 研究 | 可迁移的结构 | 在ARC中必须补足的条件 |
|---|---|---|
| [WorldCoder](https://arxiv.org/abs/2402.12275)、[EWM](https://arxiv.org/abs/2605.05138)、[SYNTRA](https://arxiv.org/abs/2509.17393) | 可执行候选、区分输出、反例修订 | 未知目标、隐藏状态、候选类可能全部错、不能任意重置；拟合历史不证明未观测机制正确 |
| [PSR](https://arxiv.org/abs/1207.4167)、主动自动机学习和CEGIS | 用未来实验区分历史/候选，保存反例 | 没有完整等价查询oracle；有限观测与探索代价限制可辨识性 |
| [IDS](https://arxiv.org/abs/1403.5556)、贝叶斯实验设计、[Selecting Computations](https://arxiv.org/abs/1207.5879) | 将信息、决策损失和计算开销联系起来 | LLM权重不是校准后验，停止价值和尾部不由既有删失轨迹自动识别 |
| [ToIA，2026-09](https://arxiv.org/html/2609.19378v1) | 对任务将到达的状态衡量信息价值，复用已有rollout | 已知目标、GP残差和MPPI假设；是方差下降代理，不是精确Bayesian查询价值，也非ARC收益预测 |
| [Value Equivalence，NeurIPS 2020](https://arxiv.org/html/2011.03506v1) | 在指定策略/价值函数集合上保持Bellman更新，从而简化模型 | ARC目标和状态未知；模型简化不能推出原始观测可删除，需要随新目标和机制反例细化 |
| Procgen、Shortcut Learning、GroupDRO | 分离机制/生成器留出，识别捷径与组差异 | 换颜色/随机种子不是未知机制；强制最差组目标可能牺牲比赛均分 |
| [Ladder](https://arxiv.org/abs/1502.04585)与自适应数据分析 | 控制反复用排行榜和留出选型的偏差 | 本赛不提供Ladder协议；应自建冻结评估和限制选型反馈 |

新增Value Equivalence全文核验特别重要：`T_pi v = T'_pi v`仅相对给定Π、V成立。模型的预测准确率、画面重建精度和计划价值可以脱钩。对于新目标，原等价模型也可能失效。因此本候选保留原始证据，只在工作模型中做任务相关抽象，并允许恢复/扩展。

## 7. 首选自主研究方向

**优先验证“行动分歧驱动的原始证据检索、目标/机制验证与开放候选恢复”，主指标是同预算的深关完成率。** 具体可证伪规格见[INNOVATION_SPEC.md](E:/Kaggle/arc3-research-20261007/INNOVATION_SPEC.md)。已有视觉记忆、持久Python、world model和策略审计不声称为新贡献；可能新增的价值是未知目标、带状态损失的查询、模型误设及缓存成本的联合适应效果。

第一性原理上，任务是部分可观测、目标与转移均未知、受动作和计算预算约束的顺序决策。若两个候选在可负担的历史上产生相同观测，却要求不同不可逆承诺，就无法仅凭该历史同时保证两者成功。这也是不能给全新隐藏任务金牌确定性保证的一个具体机制理由。

研究流程如下：

1. 实际控制器继续解题，不以完整世界模型为强制前置条件。
2. 在关键承诺、预测反例或卡关时，生成会选择不同动作的少量目标/机制候选，逐项给出支持证据与否证结果。
3. 优先检索已保存的原始历史/动画，解决已被旧证据回答的分歧；检索失败保持未知。
4. 必要时比较实际探针、继续执行和追加推理。探针效用包含状态破坏、失败、累计动作、后续预算和模型调用成本。
5. 实施前记录预测，实施后用实际结果检验；缺预测明确记为未验证。
6. 全部候选失配时保留反例，区分目标错误、隐藏阶段、观测缺失、程序错误和新机制，扩展候选类。
7. 技能按适用条件与实际支持证据迁移到后续关；失配立即回到观察和局部验证。

在有限候选、正确似然和效用下，可用下面的精确查询价值作为设计参照：

```text
V(q) = sum_y max_pi sum_theta p(theta)*P(y|theta,q)*U_after(theta,y,pi)
       - max_pi sum_theta p(theta)*U_before(theta,pi) - Cost(q)
```

真实ARC并不满足已知正确p、P、U，不能声称按此式实现就最优。已实现的[decision_lab.py](E:/Kaggle/arc3-research-20261007/decision_lab.py)是精确有理数诊断：无关探针1 bit但收益-0.02；目标探针0.469 bit而收益+0.08；相同探针若破坏状态则-0.42；假设较低成本的已有证据检索为+0.095。另覆盖同画面隐藏计数、动画信息、候选全部失配和删失尾部。这些是逻辑反例，不是训练、Agent实现或隐藏泛化成绩。

泛化审查已排除游戏ID调度、固定颜色/HUD语义和当前画面Markov假设，保留开放恢复。但四项核心问题仍未知：开放模型候选质量、区分实验的可辨识与成本、反例后的有效修订、GPU开销是否值得。通过的是“有依据且值得验证”的审查，**没有通过“隐藏高泛化已确认”或“可提交金牌”审查**，也不声称顶会级新颖性已经成立。

## 8. Shake-up的实证及策略含义

仅下载[Shakeup Atlas第9版](https://www.kaggle.com/datasets/georgymamarin/kaggle-shakeup-atlas?datasetVersionNumber=9)的900,817字节比赛级表，未取team_ranks。包含1,157榜单，过滤后351奖牌赛，其中2024年起49赛；351仍含21特殊Private设计，companion进一步剔除后为330。本轮统计按351/49原口径，明确不混用330口径。

| 指标 | 49近期比赛的p10 / 中位 / p90 |
|---|---|
| 全榜Spearman | 0.772 / 0.942 / 0.984 |
| Public前1%留在Private前1%的比例 | 30.4% / 71.4% / 92.9% |
| 任意奖牌区留存 | 31.5% / 63.4% / 95.5% |

这是跨赛未加权描述，不是单队概率，**前1%和任意奖牌区均不是本场金牌区**。即使全榜相关高，极窄前排仍可能大洗牌。ARC Prize 2025前1%15队保留6队、全榜Spearman约0.779，但它是不同比赛，不能校准ARC-AGI-3的Private概率。不同选定提交、并列、样本口径和测试设计均会影响rank change。

前轮对四场比赛的历史榜单截面给出近似金牌留存24/27、15/24、4/17和0/16；其金牌名额按公式代理、读取范围截断，不与本轮全表top1%统计混用。两组证据都支持“程度差异大，前排风险值得管理”，不支持“所有比赛必然大洗牌”或“Public落后必然获益”。

本场Private尚不可见，洗牌程度未知。55游戏的均分中，一个游戏差100分可使榜单分数差1.818分；一个游戏差5分即约0.091分，与本轮17/18名0.09分差接近。这是算术敏感性，不是预测该事件的概率。

提高受益机会的可实施策略是：独立机制留出、反复检查捷径、减少错误目标锁定、保留证据和技能失配恢复、同预算重复、完整运行和慎重最终选型。两份最终提交应有经验证的错误互补性，不为制造“差异”而降低均分；不能做逐游戏oracle选择。Public作为带选择偏差的有限反馈，不能替代留出，也不能用当前低排名当作将来受益证据。

## 9. 时间和GPU的优先级

按当前证据，首选顺序是：

1. 修正/排除证据被错误解释的机制，完成实际模块覆盖与合法接口检查；当前Fable反例已经足以阻止它直接进入提交。
2. 建立并冻结独立机制验证材料和完整记账，再实现小范围的决策相关检索与恢复候选；每次实施前重新做泛化审查。
3. 只有在关键不确定性必须靠模型/GPU实验解决、CPU检查已通过且预算明确时，才投入最小可判别的同预算成对实验。本轮没有启动。
4. 候选取得稳定机制收益后，验证长程、目标硬件、110会话负载、真实官方产物和资产合规，再考虑上传/提交。

当前不优先大规模微调。现有少量、反复开发过的成功轨迹无法证明机制覆盖；训练充分收敛不等于训练数据充分，训练损失低也不能证明长程工具调用稳定。未来引入训练必须包含失败、反例修订、完整工具结束结构和独立机制划分。

工程优化优先紧凑原始证据、工作集、批处理和prefix/recurrent/KV复用，同时实测代价；量化、缓存策略和调度均可能改变模型行为，不能承诺无条件保留所有性能。25demo约2小时粗略放大4.4倍已接近9小时游戏阶段，另有冷启动；这个敏感性计算不预测110任务吞吐，只说明必须做实际压力验证。

## 10. 本轮交付与尚缺证据

已交付规则审查、来源快照与哈希、评分/轨迹/Shake-up分析、两份Notebook局部修复、Fable沙箱覆盖与语义反例、精确决策价值诊断、候选规格及[VALIDATION_PROTOCOL.md](E:/Kaggle/arc3-research-20261007/VALIDATION_PROTOCOL.md)。可执行门槛见[gate.py](E:/Kaggle/arc3-research-20261007/gate.py)及[submission_gate.json](E:/Kaggle/arc3-research-20261007/submission_gate.json)，失败、缺证据或文件变化均保持HOLD，不包含任何平台写入行为。

15项CPU单元测试已通过，覆盖评分边界、IPython单元处理、安装错误反例、两Notebook格式/时限/起点、决策价值以及门槛对缺失/变动/无效证据的拒绝。官方评分交叉核验、Fable实际沙箱及来源哈希检查另已执行；它们各自的验证范围不扩大为全Agent性能保证。

尚缺：完整新Agent、冻结独立机制评估、同预算重复消融、当前完整版本在目标GPU上的长期运行、110游戏尾部、真实提交产物、全部外部资产合规及金牌概率的可信依据。不会把计划、代码存在、demo高分或来源数量填成这些证据。

本轮未上传、未提交、未新增GPU作业；没有保存或展示用户凭据，没有下载大数据/权重，没有启动子代理。后续持续研发以填补上述证据缺口为准，当前成果是具体的研究与诊断进展，尚不是满足最终金牌要求的完整参赛方案。
