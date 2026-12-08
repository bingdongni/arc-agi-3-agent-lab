# ARC-AGI-3 研究交付，2026-10-07

从[RESEARCH_REPORT.md](E:/Kaggle/arc3-research-20261007/RESEARCH_REPORT.md)阅读结论，规则见[RULES_REVIEW.md](E:/Kaggle/arc3-research-20261007/RULES_REVIEW.md)，候选设计见[INNOVATION_SPEC.md](E:/Kaggle/arc3-research-20261007/INNOVATION_SPEC.md)，验证条件见[VALIDATION_PROTOCOL.md](E:/Kaggle/arc3-research-20261007/VALIDATION_PROTOCOL.md)。当前不是可提交Agent，也没有金牌保证。

全部脚本和产物位于E盘；无新模型、环境安装或GPU作业。使用已有Python3.11、numpy、nbformat、IPython、requests、BeautifulSoup和Kaggle客户端。离线检查无需认证，采集器才使用已有Kaggle认证，不显示凭据。脚本运行用`-B`避免新建字节码缓存。

## 已有产物

| 文件 | 作用与边界 |
|---|---|
| `evidence/`、`source_manifest.json` | 来源、获取时间、正文/元数据、SHA256；当前57快照，不代表完整互联网覆盖 |
| `audit_results.json` | 官方评分512边界、50真实游戏、两Notebook静态检查和Atlas统计 |
| `decision_counterexamples.json` | 精确有限模型反例，不是Agent/隐藏评估 |
| `fable_probe_results.json` | 实际沙箱安装和孤立hook覆盖，以及已复现的语义/cache缺陷 |
| `fable_repair.json` | 安装包装的5处双花括号修复；算法字符串未变 |
| `runtime_repair.json`、`clock_origin_repair.json` | 两模式全局软截止及首执行单元起点；未做真实110游戏尾部验证 |
| `clock_cell_schema_repair.json` | 修正新增计时单元的旧版Notebook格式字段问题，并校验格式 |
| `submission_gate.json` | 证据与版本冻结；当前上传/提交HOLD |
| `RESEARCH_CONSTRAINTS.md` | 继续研发的用户约束和科学标准 |

## CPU复核

在本目录执行：

```powershell
python -B -m unittest test_audit test_decision_lab test_gate -v
python -B gate.py --stage research_cpu
python -B gate.py --stage pre_upload
python -B gate.py --stage pre_submit
```

门槛HOLD的退出码为2，是正常拒绝状态；它不启动任务、不上传、不提交。CPU通过仅表示对应诊断有证据，不表示满足更高阶段。通过fixture门槛的单元测试也不认证研究候选的成绩。

需要重新生成分析时：

```powershell
python -B audit.py
python -B decision_lab.py
python -B fable_probe.py
python -B manifest.py
```

这些会更新产物及其时间，旧冻结门槛会因哈希变化保持HOLD，需要逐项审查后更新证据；不能通过重复`--init`清空未通过项。修复命令具有严格旧版本锚点，只用于已经记录的机械修复，不应对已修复Notebook反复执行。

## 后续实验材料

独立机制留出环境、完整新Agent、同预算重复消融、目标GPU长期运行、真实官方提交文件和全部资产合规目前均未验证。报告和协议列出这些缺口；不把现有demo、synthetic fixture或历史硬件日志转换成新候选的验证结果。
