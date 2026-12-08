# 浏览器核验记录

研究日期：2026-10-07，北京时间。以下是实际读取网页正文后的摘录，不是由搜索结果生成的事实；页面内容仍需区分官方规定、作者自报与研究者解释。

## 比赛规则

来源：https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/rules

本轮读取了 Competition-Specific Terms、Competition-Specific Rules 和 General Competition Rules 的完整正文，包含全部18项一般规则。未点击入赛、接受规则或提交。

重要原文：

> You may submit a maximum of 1 (1) Submissions per day.
>
> You may select up to two (2) Final Submissions for judging.
>
> The maximum Team size is eight (8).
>
> Submissions are required to have open source system, open source model, and open source weights/parameters, as defined in the checklist from the Open Source AI definition by the Open Source Initiative.
>
> Submissions may not use or incorporate information from hand labeling or human prediction of the validation dataset or test data records.

页面列出获奖许可CC-BY 4.0、数据许可Apache 2.0；外部资产须公开且平等可获取，或满足主办方Reasonableness标准；获奖交付包括训练与推理代码、环境、资源、复现说明及相关许可。一般规则还规定单账户、单队、禁止队伍外私下分享、同分较早提交优先、获奖确认与交付时限、资格和法律条款。

## ARC官方评分与Competition Mode

来源：https://docs.arcprize.org/methodology

来源：https://docs.arcprize.org/toolkit/competition_mode

评分须与官方wheel交叉核对，不能照抄Kaggle Data页旧文字。Competition Mode单环境单次make、单scorecard、仅关卡reset、未玩游戏计零、不读取进行中的scorecard。本轮官方wheel纯评分类在512组边界输入上交叉核对通过。

## Private评测澄清

来源：https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985

浏览器核验回答者Greg Kamradt显示Competition Host标记。回答说明一次提交运行Public和Private全部游戏；最终选择已选提交，不再重跑。消息快照另见`evidence/topic_729985.json`。

## 奖牌与榜单

来源：https://www.kaggle.com/progression/competitions

来源：https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard

1000+队比赛金牌为`10 + floor(N/500)`，银牌前5%。本轮浏览器显示约3,876队，金牌标记截至第17名；API榜单快照第17名34.30、第18名34.21。奖牌范围和榜单分数会随比赛进展变化。

## Lord Han Solo完整write-up

来源：https://www.kaggle.com/writeups/lordhansolo/arc-agi-3-milestone-2

页面标题`ARC-AGI-3 Milestone 2`，副标题`2nd place open source solution`，日期2026-10-02。标题中的名次是开放方案里程碑语境，不是最终Private排名。

正文读取要点：

- 单游戏单Agent、同一Qwen3.8-Flash-Next、单Python工具；定制vLLM同时服务多游戏。
- `save_module`保留带历史观测回归测试的模块，拒绝破坏旧测试的更新。测试通过不认证未观测状态。
- 动画去重与抽稀至16帧，保留首帧和最终帧；最近16条历史保留动画。它不是所有原始动画的永久无损存储。
- 卡关后要求分清观测事实与假设并进行区分实验；因此“增加策略审计/一个实验”已经不是新颖贡献。
- 以token限制历史，截断前只追加，保留prefix cache；保留模型recurrent state跨工具间隔，扩大KV容量与并发。
- 作者明确写道：`I cannot confirm that any of these changes improved the score. That would take A/B tests over many runs, and I did not have the compute for them.`
- 作者强调目标硬件测试和单位开销产出，不能只按单次分数选型。

公开Notebook最新版本另说明M2用v293与指定source/runtime版本；更新后的runtime理论上更快、KV池更大，但至正文发布时未超过最高分。当前公开代码版本不能自动当作最高分版本。

采集器HTTP请求只得到了这个write-up的页面壳；`evidence/lord_writeup.json`不包含正文。这里明确保留浏览器读取记录，避免把30字符的快照误称完整归档。

## Shakeup Atlas

来源：https://www.kaggle.com/datasets/georgymamarin/kaggle-shakeup-atlas?datasetVersionNumber=9

实际读取第9版数据卡。文件`competition_shakeup.csv`标900.82 kB，整数据集64.69 MB。本轮仅取900,817字节的比赛级表，没有取`team_ranks.csv`。

原文分层：1,157场已核验榜单；351场过滤后奖牌比赛；2024年起49场。351中仍包含21场特殊Private设计，companion Notebook剔除后使用330场。队伍两半榜单约五分之一可能对应不同选定提交。

数据卡39.5%、28.9%、43%围绕任意奖牌和铜牌线，不是金牌概率。`spearman_top1pct`等局部相关指标需注意其选定样本口径，本轮比较优先采用留存率，不用局部相关推断全榜可靠性。

## 跨领域检索

实际检索决策相关主动学习、dual control、模型误设，找到2026-09-16的ToIA研究。搜索引擎AI Overview只用作线索；其事实随后以arXiv摘要与全文核验，未将AI Overview当论文证据。

来源：https://arxiv.org/abs/2609.19378

来源：https://arxiv.org/html/2609.19378v1

ToIA借助GP条件协方差和已有MPPI rollout计算面向未来任务状态的方差下降，不是精确Bayesian决策价值；目标已知、状态与残差假设明确。论文的模拟机器人成功率不能移作ARC隐藏任务提升预期。

## Value Equivalence原文核验

来源：https://arxiv.org/abs/2011.03506

来源：https://arxiv.org/html/2011.03506v1

OpenAlex本次针对性查询返回429，未持续重试。随后在浏览器检索并打开arXiv原始页面；原文Submitted on 6 Nov 2020，Comments为NeurIPS-2020。搜索页面出现的“NeurIPS 2026”标签未用于认定论文年份。

读取摘要并采集全文，实际核验value equivalence定义、MDP奖励/转移前提、策略与函数集合的限制、实验流程及相关工作。等价要求为对指定Π、V全部`T_pi v = T'_pi v`，不要求完整转移相同，但不认证未知目标下的等价。ARC状态别名、隐藏阶段和累计动作效用仍须另行处理。实验中的Catch、Four Rooms、Cart-pole结果不转成ARC性能预期。
