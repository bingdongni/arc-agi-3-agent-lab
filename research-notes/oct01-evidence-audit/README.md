# ARC-AGI-3 研究工作区

- [研究报告](RESEARCH_REPORT.md)：官方规则、成绩目标、历史 Shake-up、瓶颈、文献与决策。
- [创新实验规格](INNOVATION_SPEC.md)：目标与机制辨识、反例修正、跨关迁移和机制留出协议。
- [持久研发约束](RESEARCH_PROTOCOL.md)：资源、合规、泛化审查和上传门槛。
- [提交门槛](submission_gate.json)：当前 HOLD，必要科学与工程证据尚不齐全。
- `analysis_results.json`：可重算的历史榜单与真实运行审计。
- `reference_counterexamples.json`：旧状态抽象与预算承诺的合成反例。
- `evidence/`：只读联网快照，含来源 URL、时间和内容 SHA256。

CPU 工具使用现有 Python 3.11、requests、beautifulsoup4、numpy、pytest、pypdf，不需要 GPU 或新环境安装。`pytest.ini` 把测试临时目录固定在本目录的 `.pytest-temp`，不会使用 C 盘默认临时目录。实际比赛工具链要求 Python 3.12，不能把这里的分析测试当成比赛环境测试。

```powershell
Set-Location E:\Kaggle\arc3-research-20261001
python analyze_evidence.py
python diagnose_reference.py
python -m pytest -q -p no:cacheprovider test_analysis.py
```

`collect_evidence.py --help` 列出只读采集命令。它没有上传、提交、训练或模型下载方法；单个网络文档限制 4 MiB，只保存文本与元数据。PDF 在内存解析，不保留 PDF 二进制。历史榜只支持已核验的覆盖范围，不能把前 200 的 Private 数据当成完整榜。
