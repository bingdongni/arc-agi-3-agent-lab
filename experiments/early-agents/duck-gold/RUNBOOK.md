# ARC Prize 2026 Scientist 研发与发布手册

**v6 重写 2026-08-15**。策略与执行纪律见 `PLAN_GOLD_MEDAL_2026_V5.md`（背景）+ 本仓库 EXPERIMENTS.md（测量台账）+ 已批准的 v6 五平面计划（E 效率 / O 编排 / M 记忆 / V 验证 / R 升级）。

## 当前状态（2026-08-15）

- LB 历史 11 次测量最佳 1.00（07-22）；07-28 后无提交。08-08 两次 save-and-run 崩溃（0.31 / 0.135 公开）根因 = 18 flag 全开 → tok/action 2239-3300（详见 EXPERIMENTS.md §1）。
- **GPU 使用规则（用户指示，硬性）**：30h/周额度只为决定性测量/决定性提升使用；绝不为恢复基线地板单独花额度；LB 提交仅在隐藏分预估 ≥1.4+ 台阶时。
- 每次运行的输出必须用 `fetch_kernel_output.py <label>` 回收并记入 EXPERIMENTS.md（08-08 R1 输出丢失 7 天的教训）。
- Kaggle 凭据只从 `KAGGLE_API_TOKEN` 环境变量读取；不得写入任何文件/日志/notebook。已暴露过的历史 token 必须在 Kaggle 账户侧撤销。

## 运行纪律（每次 GPU 运行）

1. 运行前：假设已登记 EXPERIMENTS.md；本地验证电池全绿；preflight `build` 阶段通过。
2. 上传后立即（Save Version 后 ≤15 分钟）确认实际 GPU = RTX PRO 6000 / compute 12.0（`kaggle_preflight.py attest-gpu`），不匹配立即停该 version。
3. 运行完：`python fetch_kernel_output.py <label> --wait` 回收输出 → 分析（tok/action、动作/局、0 分局、各平面利用率）→ 24h 内回填 EXPERIMENTS.md。
4. 提交（submit）只在 §GPU 使用规则的台阶条件满足时执行，且 submit preflight 必须通过。

## 固定证据链（继承，不变）

1. 冻结 Duck baseline，固定 seed、预算、并发和 runtime。
2. 公开离线环境采集 transition coverage，不使用隐藏数据。
3. 严格 prequential replay；shadow 结果只作模块诊断。
4. 对象 tracking 只接受 `annotation_status=complete` 的真实标注。
5. 同 `game_id/seed` paired trials；promotion report 绑定 metrics、family registry、candidate notebook、kernel id。
6. 四阶段累计 preflight：build → upload → post-upload → submit。

## 本地工具链（命令速查）

> 所有 WSL pytest/验证命令必须加 `PYTHONDONTWRITEBYTECODE=1`，否则 `__pycache__` 会污染 release 树导致 preflight `no_cache` 失败。

```powershell
# 构建与打包
python build_notebook.py <labels...>
python package_dataset.py

# preflight 四阶段
python kaggle_preflight.py check build --notebook-dir notebook --bundle-dir dataset-stage --competition-wheels-dir E:\Kaggle\arc-prize-2026-arc-agi-3\arc_agi_3_wheels --output audit\preflight-build.json
python kaggle_preflight.py attest-gpu --notebook-dir notebook --runtime-log run.log --kernel-id bingdongni/arc3-duck-gold-v1 --output audit\gpu-attestation.json

# kernel 输出回收（每次运行后必做）
$env:KAGGLE_API_TOKEN='...'; python fetch_kernel_output.py <label> --wait

# 本地单测（WSL，防 __pycache__ 污染 release 树）
wsl.exe -e bash -lc 'cd /mnt/e/Kaggle/duck-gold && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/mnt/e/Kaggle/duck-gold/gold-baseline-dataset/stage/src/ARC3-Inference /tmp/arc3venv/bin/python -m pytest tests -q'

# v6 真实引擎验证（零 GPU，25 公开局）
wsl.exe -e bash -lc 'cd /mnt/e/Kaggle/duck-gold/rehearsal && PYTHONDONTWRITEBYTECODE=1 /tmp/arc3venv/bin/python validate_v6.py --actions 150'

# R1/v20 输出分析（吞吐 + P 层利用率）
python analyze_r1.py kernel_logs_<label> --v20-summary kernel_logs_v20/summary.txt
```

## Exactly-once 与最终 parquet（继承，不变）

- POST 动作返回不确定结果 → `AmbiguousActionOutcomeError` 永久锁该游戏后续写入，禁止盲目重试。
- 模型/工具/预算失败必须回退冻结 Duck；回退路径也需演练。
- submission 逐行验证固定列、唯一 row ID、boolean `end_of_game`、有限 score，拒绝离线 placeholder。
- 只有 submit preflight 通过后才执行 competition submit。

## 当前世界的硬约束（速查）

- RTX PRO 6000 96GB / compute 12.0；断网；9h（内部 29,700s 软截止）；1 提交/天；终选 2。
- RHAE：每关 `min((human/agent)^2, 1.15)`；关按 1-index 加权；完成率占方差 84.7%；未完成 = 0。
- 评测经 gateway API（隐藏引擎不可本地实例化 → 纯离线搜索死路，LB 0.44 实证）。
- 合规红线：按局表现事后切换策略 = 注入人类信息 = 无效；一切编排先验通用。
