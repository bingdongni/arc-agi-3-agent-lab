# ARC Prize 2026 规则审查

审查截面：2026-10-07，北京时间。依据是官方页面正文、官方Competition Mode、官方评分wheel和主办方讨论澄清。这里是实施相关的逐项审查，不取代[完整赛规](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/rules)。本轮没有点击加入、接受协议或提交。

## 一、赛程、计分和执行

| 项目 | 核验结果 | 实施要求 |
|---|---|---|
| 最终截止 | 2026-11-02 23:59 UTC，即北京时间11月3日07:59 | 不把平台排队、上传或本地时间当作截止豁免 |
| 入赛与合队截止 | 2026-10-26 23:59 UTC，即北京时间10月27日07:59 | 与最终提交日分开管理 |
| 提交数量 | 每日最多1次；最终最多选2次 | 不用无必要的提交估计Public运气 |
| 队伍 | 最多8人；只使用一个账户、加入一个队伍 | 合队时还受累计提交数量限制 |
| 时限 | CPU和GPU Notebook均不超过9小时 | 计入启动、模型加载、游戏、取消与输出清理 |
| 联网 | 评测关闭互联网 | 推理依赖必须预先挂载；闭源在线API不能在评测时调用 |
| 硬件 | RTX升级为RTX PRO 6000 Blackwell Server Edition、96 GB，机器`g4-standard-48` | 当前大模型候选按此硬件验证；CPU、T4×2、P100是官方starter列出的其他选择 |
| RTX用途 | 本赛专用、断网 | 不用于无关工作；元数据中的“GPU启用”不足以确认GPU型号 |
| 演示环境 | 25游戏 | 持续开发过的demo不充当独立隐藏机制评估 |
| 隐藏评测 | 110游戏；Public、Private各55 | 不假定只运行55游戏；不根据ID推测分榜 |
| Private计算 | 一次提交已运行Public和Private全部游戏；最终选择后不重跑 | 保留的是该次真实轨迹，不会最终重新采样平均 |
| 文件 | 官方框架产生`submission.parquet` | 保留官方产物，不能以demo占位文件证明真实评测格式正确 |
| 数据体积 | 官方文件清单148文件、约48.97 MB | 与大型外部模型资产区分；本轮不下载全量数据或权重 |
| 奖牌 | 1000+队时金牌`10 + floor(N/500)`；银牌前5% | 以金牌名额为目标，前5%不能写成金牌 |

来源：[概览](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/overview)、[starter](https://docs.arcprize.org/arc-prize-2026.md)、[主办方澄清729985](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/729985)、[奖牌规则](https://www.kaggle.com/progression/competitions)。数据清单证据见上一轮`evidence/file_manifest.json`；GPU精确型号证据见本轮`evidence/hardware.json`及已有作业日志。

## 二、Competition Mode

[官方说明](https://docs.arcprize.org/toolkit/competition_mode)：单scorecard，每个环境只make一次，仅关卡reset，未玩的游戏计零，不读取进行中的scorecard。只能通过允许的接口观察和行动，不读取隐藏实现、调试内存或绕开网关。宏动作仍必须逐个计入真实动作；不能将探索、失败尝试、reset或历史发现成本移出该次评测。

[当前评分方法](https://docs.arcprize.org/methodology)与官方`arc_agi-0.9.8` wheel吻合：已完成关卡且动作数正时，`s_k=min(115,100*(h_k/a_k)^2)`；游戏按关卡序号加权，并受已完成正分关卡权重比例的100分上限约束。不是把动作比率先截断为1.15再平方。比赛总分含未玩游戏的零分。

## 三、比赛专用条款

| 条款 | 必须遵守的内容 |
|---|---|
| 奖励 | 总奖池850,000美元；最终排名奖75,000、两次里程碑75,000、100%条件解锁额外700,000。里程碑已结束，与最终金牌不同 |
| 数据 | 标示Apache 2.0；同时须按赛规保护数据，不向未同意规则的人转发或提供 |
| 开放要求 | 规则明确要求open source system、model、weights/parameters，引用OSI Open Source AI definition及checklist；不能把“可下载权重”自动等同于全部合规 |
| 获奖许可 | 页面列CC-BY 4.0，并规定第三方资产例外和交付义务；逐项核对具体代码、模型、数据的原许可，不替第三方资产承诺改许可 |
| 外部数据与工具 | 公开且平等免费可获取，或满足主办方的Reasonableness标准；公开网页存在不等于自动满足许可、成本和开放要求 |
| 自动建模 | 有适当许可证且能够履行赛规时允许AMLT |
| 获奖交付 | 提供生成获奖提交的完整训练/推理代码、模型材料、环境、资源与复现文档；可能要求访谈和说明 |
| 特殊资格 | Competition Entities相关员工等可参赛，但一般不具备奖金资格；适用个人和雇主政策 |
| 管辖 | 依赛规的California法及指定法院处理 |

闭源系统研究可用于阅读和形成假说，但不意味着可直接用于断网推理。闭源教师轨迹的具体许可、披露及赛规适用须逐资产核验，本轮没有训练、调用教师或认定某资产已合规。

## 四、全部18项一般规则的审查映射

| 一般规则 | 实施和参赛意义 |
|---|---|
| 1. Eligibility | 账户、年龄、居住地、制裁与实体授权资格；不伪造身份信息 |
| 2. Sponsor and Hosting Platform | 遵守主办方赛规以及Kaggle账户条款 |
| 3. Competition Period | 关注官方时间线变动，自行正确换算时区 |
| 4. Competition Entry | 按规定入赛、格式与截止提交；禁止用人工标注或人工预测validation/test记录的信息生成提交 |
| 5. Individuals and Teams | 单账户、单队、真实成员、合队规模与提交数限制；禁止队伍外私下分享 |
| 6. Submission Code Requirements | 禁止跨队私下分享相关代码；公开分享按比赛论坛/Notebook和允许许可证要求执行 |
| 7. Determining Winners | 以Private决定最终结果，同分较早提交优先 |
| 8. Notification and Disqualification | 获奖通知一周响应规则；违规可取消资格、排名与奖牌 |
| 9. Prizes | 奖项受资格和方案合规验证；一般需两周返回领奖文件；按规则分配团队奖金 |
| 10. Taxes | 获奖者承担税务和必要文件义务 |
| 11. General Conditions | 适用相关法律法规 |
| 12. Publicity | 姓名与肖像使用按规则及当地法律执行 |
| 13. Privacy | 平台和主办方处理个人信息的条款；不在研究日志保存凭据或私人信息 |
| 14. Warranty, Indemnity and Release | 具备提交和许可权，不侵犯第三方权利，适用相应责任约定 |
| 15. Internet | 网站、网络、排队等异常不自动免责或延长截止 |
| 16. Right to Cancel, Modify or Disqualify | 主办方可变更、暂停或取消；不得破坏评测和平台 |
| 17. Not an Offer or Contract of Employment | 参赛不构成雇佣承诺 |
| 18. Definitions | Public/Private、Entry、Final Submission和Competition Data按赛规定义解释 |

## 五、没有得到充分澄清的事项

隐藏集合与技术报告中的semi-private集合是否完全对应、跨提交种子和划分细节、隐藏human baseline可用范围、某个第三方教师资产的具体可接受性，不能从现有材料作更强推断。候选方案不将这些不确定信息当作必要输入；论坛匿名经验不替代主办方声明。公开Notebook的“Best Score”显示也可能引发误解，须关联具体提交/版本和作者澄清，而非自动绑定当前队伍最高分。
