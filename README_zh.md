# ARC Prize 2026 — ARC-AGI-3：科研探索、系统工程与竞赛开源归档

[![Competition](https://img.shields.io/badge/Kaggle-ARC--AGI--3%20(4%2C926%20Teams)-20BEFF?style=flat-square&logo=kaggle)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
[![Peak Private Score](https://img.shields.io/badge/Peak%20Private%20Score-36.95%20(Rank%20%23100%20%2F%20Top%202.0%25%20%C2%B7%20%E9%93%B6%E7%89%8C%E5%8C%BA)-silver?style=flat-square)](#一成绩表现与kaggle双提交选择机制分析)
[![Official Selected Rank](https://img.shields.io/badge/Official%20Selected-29.06%20(%231866%20%2F%204%2C926)-blue?style=flat-square)](#一成绩表现与kaggle双提交选择机制分析)
[![Verified Tests](https://img.shields.io/badge/Tests%20Verified-517%20Passing-brightgreen?style=flat-square)](#五测试与复现验证)
[![License](https://img.shields.io/badge/License-Apache%202.0-green?style=flat-square)](LICENSE)

[English README](README.md) | 中文说明

本仓库系统整理了我们在 **[ARC Prize 2026 — ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)** 竞赛（全场共 **4,926** 支正式上榜队伍；队伍名 `Ni123456&`，账号 `bingdongni`）历时五个月沉淀的科研笔记、算法加速实现、纯净室求解器、早期自研智能体与生产发布工程体系。

> **成绩核心说明：** 在全部 34 次有效评分提交中，我们在 Private 测试集上取得的最优评估成绩为 **`36.95`（提交 `ref 56816669`）**，在最终 4,926 支队伍的 Private Leaderboard 上对应 **第 #100 名（Top 2.03%，稳居 Top 5% 银牌线 `35.15` 之上 `+1.80` 分）**。由于 Kaggle 赛制**最多仅允许选择 2 次提交**计入最终私榜，且未手动锁定时默认按 **Public 榜最高分** 自动选取了 `57906422`（Public `28.12` / Private `29.06`）与 `57854828`（Public `27.20` / Private `28.45`），导致实际表现更优的 `56816669`（**`36.95`**, Top 100 银牌区）、`56886523`（**`29.93`**）和 `57078143`（**`29.54`**）均未能计入最终名次，官方结算排名显示为 `#1866 / 4,926`（`29.06`）。

除竞赛结果本身外，本仓库更完整展示了从第一性原理出发的**科研方法论、底层算法与系统工程能力、以及从零构建的原创架构能力**——包含在 51,171 帧历史数据上零误差验证的 **8.60×** Tarjan 图割点加速、形式化决策反例推导、严格预注册的多臂交叉对照实验，以及跨三个子项目共 **517 项通过的单元测试**。

---

## 一、成绩表现与 Kaggle 双提交选择机制分析

### 榜单成绩全景对照（共 4,926 支队伍）

| 提交与方案 | Public 分数 | Private 分数 | 对应最终 Private 排名 | 奖牌线对照 | 是否计入结算 |
| --- | ---: | ---: | --- | --- | :---: |
| **`ref 56816669` (`arc3-base-dfranzen`, 10-04)** | 21.49 | **36.95** | **#100 / 4,926（Top 2.03%）** | **银牌区（#246 银牌线 = `35.15`）** | 未选中 |
| `ref 56886523` (`arc3-e-slip/1`, 10-06) | 26.66 | **29.93** | 约 #1637 / 4,926 | — | 未选中 |
| `ref 57078143` (`arc3-ports/1`, 10-11) | 22.41 | **29.54** | 约 #1752 / 4,926 | — | 未选中 |
| **`ref 57906422` (`arc3-speed-final-20261102/1`, 11-02)** | **28.12** | **29.06** | **官方结算 #1866 / 4,926**（Top 37.9%） | — | **自动选中 #1** |
| `ref 57854828` (`arc3-recovery-20261031/1`, 11-01) | 27.20 | 28.45 | 约 #1960 / 4,926 | — | 自动选中 #2 |

**最终 Private Leaderboard 官方基准线：** `#1 (Tufa Labs): 72.56` · `金牌区（约前 19–20 名）: 46.36–46.77` · **`银牌线（Top 5%, #246）: 35.15`** · `铜牌线（Top 10%, #492–493）: 33.83`  
*（第 #99 名为 `36.97`，第 #100 名为 `36.94`，因此 `36.95` 在终榜中准确对应 **#100**。）*

### 为什么双提交上限会在高方差智能体竞赛中放大排名落差？

1. **互不相交的 55 局评估与强双峰方差：**  
   ARC-AGI-3 在共享 9 小时算力预算下分别评估 55 局 Public 与 55 局 Private 未见交互游戏；每关得分呈平方级、深度加权（$W = N(N+1)/2$），通关与否造成极大双峰波动。我们在赛中通过去卷积蒙特卡洛建模（[`NOTES.txt`](experiments/oct-duck-variants/arc3-oct6/NOTES.txt)、[`sim_cutoff.py`](experiments/oct-duck-variants/arc3-oct6/sim_cutoff.py)）实测：**同一配置在 55 局抽样上的单次运行标准差约为 $\text{SD} \approx 3.9$ 分**。
2. **仅允许 2 次 Final 选择带来的“Public 排序选择偏差”：**  
   在只能从 34 次提交中选 2 个入榜的规则下，直接按 Public 榜最高分（`28.12` 与 `27.20`）自动或惯性选版，会系统性漏掉在 Public 抽样偏低但 Private 泛化更强的运行。例如 `56816669` 的 Public 抽样仅 `21.49`，却在 Private 上取得了 **`36.95`（Top 100 银牌区）**；同样，我们自主改进的 `arc3-e-slip`（`29.93`）与 `arc3-ports`（`29.54`）在私榜上也都高于自动选中的后期版本。
3. **坚持科学纪律而非“刷 Public 运气”：**  
   面对 10 月下旬曾出现的三次 `0.00` 异常，我们没有把剩余配额浪费在重复提交同构配置赌 Public 抽样上，而是从底层定位并修复冷启动就绪竞态、实现精确图论加速、并严格通过多臂对照筛查每一项改动，最终稳步恢复到 `28.12 / 29.06`（并在 25 局官方公开验证集上测得 `47.60`）。

---

## 二、核心能力沉淀：科研能力 · 工程能力 · 创新能力

### 1. 科研能力（定量瓶颈建模、理论反例与严格证伪）

- **全链路瓶颈定量归因（[`PLAN_GOLD_MEDAL_2026_V10.md`](research-notes/strategy-evolution/PLAN_GOLD_MEDAL_2026_V10.md)、[`NOTES.txt`](experiments/oct-duck-variants/arc3-oct6/NOTES.txt)）：**  
  基于 25 局完整日志（`4.46M` tokens）做定量解剖，证明已解局与未解局的回合/Token 消耗几乎无异（`43.9` vs. `44.2` 回合、`171k` vs. `182k` tokens），识别出**通关深度杠杆**（每多通 1 关 $\approx +11.64$ demo 分）与**吞吐弹性曲线**（`0.24–0.27`），果断淘汰无效的“文本提示工程”路线。
- **信息价值形式化反例推导（[`decision_lab.py`](research-notes/oct07-decision-lab/decision_lab.py)、[`INNOVATION_SPEC.md`](research-notes/oct07-decision-lab/INNOVATION_SPEC.md)）：**  
  使用精确有理数算术构造反例，严格证明在计分动作不可逆、存在死亡惩罚的环境下，单纯最大化“信息增益”会导致负收益（无关 1-bit 探针净效用 `-0.02`，损伤后续预算的 `0.469`-bit 辨别探针净效用 `-0.42`，而低代价检索既有证据净效用为 `+0.095`）。
- **预注册多臂交叉对照与零假设证伪：**  
  对所有候选特性采用平衡设计（A/B/B/A）+ **20,000 次游戏聚类 Bootstrap 95% 置信区间**检验，**主动拒绝了未跨过统计显著性门槛的高工作量原型**：
  - **跨调用有界数据工作区（[`experiments/bounded-data-workspace/`](experiments/bounded-data-workspace/)）：** 6 臂 25 局实测对照 `39.80` vs. 实验 `36.81`（`-2.99` 分，95% CI `[-10.72, +3.81]`）→ 拒绝合入。
  - **四连通单色掩码对应通道（[`component_evidence_research.py`](final-solution/component_evidence_research.py)）：** 4 臂实测对照 `36.05` vs. 实验 `41.62`（`+5.57` 分，但 95% CI `[-5.24, +17.28]` 跨零）→ 保持在生产主线之外。

### 2. 工程能力（精确算法加速、冷启动可靠性与可审计发布体系）

- **连通分量包含关系的 $O(HW + V + E)$ Tarjan 图割点加速（[`segmentation.py`](final-solution/source/inference/utils/segmentation.py)）：**  
  将原本针对每个分量反复执行全图补集 Flood-Fill 的包含树计算，重构为“虚拟外部节点 + 迭代式 Tarjan low-link 割点/分离器分析”（`_enclosure_parents` / `_containment_children`）。
  - 对全部 **27,476** 个 $\le 6$ 顶点的连通标号图执行独立删点 Oracle 穷举等价性验证；
  - 在 **100 个历史会话 / 25 个公开游戏 / 51,171 帧** 上通过完整输出零差异审计（`all_exact: true`），本地组件 CPU 总耗时从 `7999.89s` 降至 `929.84s`（**8.60× 加速**），单帧 `> 0.5s` 的长尾卡顿从 `1,539` 帧降至 `0` 帧。详见 [`segmentation-full-audit-compact-20261102.json`](final-solution/audit_summaries/segmentation-full-audit-compact-20261102.json)。
- **冷启动模型就绪屏障与故障自愈（[`model_startup.py`](final-solution/source/inference/framework/model_startup.py)、[`health_probe_v2.py`](final-solution/health_probe_v2.py)）：**  
  复现并根治了 10 月下旬生产环境在模型加载期间提前消耗请求重试配额导致的 `0.00` 故障；设计多并发共享就绪屏障、串行化保活 `RESET` 以及每次推理前 `/health` HTTP 200 强校验（实测冷启动诊断 `180/180` 次健康探测全部通过）。
- **哈希绑定构建、资格认证与回放审计链路（[`build.py`](final-solution/build.py)、[`release/runtime.py`](final-solution/release/runtime.py)、[`validate_release.py`](final-solution/validate_release.py)、[`replay.py`](final-solution/replay.py)）：**  
  原生顶层异步编译执行（`ast.PyCF_ALLOW_TOP_LEVEL_AWAIT`）、文件级 SHA-256 归档校验、SQLite UTC-day 提交去重账本与网关输出契约测试（**282 项核心单测 + 24 项子测试全部通过**）。

### 3. 创新能力（纯净室求解架构、符号世界模型与观测优先记忆）

- **纯净室 ARC3 算法库（[`cleanroom-solver/`](cleanroom-solver/)，94/94 单测通过）：**  
  不依赖任何外部大模型框架，从零依据实测引擎接口与官方 RHAE 计分公式构建完整环境封装、状态规范化与纯搜索/策略模块。
- **EME 探索—建模—执行智能体（[`experiments/early-agents/eme/`](experiments/early-agents/eme/)，141/141 单测通过）：**  
  利用比赛规则中“未通关时探索不永久封锁关卡重试”的特性，设计 `Perceive → Explore → Model → Plan → Execute → Adapt` 六阶段世界模型框架。
- **观测优先的有界 Episode 记忆与动作证据摘要（[`episode_notebook.py`](final-solution/source/inference/agent/episode_notebook.py)、[`action_evidence.py`](final-solution/source/inference/agent/action_evidence.py)）：**  
  跨死亡与关卡保留已验证成功动作尾段，将模型自我推理显式隔离为“假设”而非既定规则，并结合位置无关的全色块平移与差分检测（`describe_effect`）提供无偏反馈。
- **进度速率门控与抗注入事实通道（[`experiments/oct-duck-variants/`](experiments/oct-duck-variants/)）：**  
  设计基于关卡进度与剩余时间比率的动态注入门控（`arc3-e-slip/1`, **Private `29.93`**）与抗提示注入的 `LHS_DIFF` 阶段事实通道（`arc3-ports/1`, **Private `29.54`**），两者在 Private 测试集上的实际得分均优于自动选中的终版。

---

## 三、完整提交演进时间线

| 提交 Ref | 日期 (UTC) | Notebook / 方案 | Public | Private | 是否选中 | 阶段说明 |
| --- | --- | --- | ---: | ---: | :---: | --- |
| `57906422` | 2026-11-02 | `arc3-speed-final-20261102/1` | **28.12** | 29.06 | 自动选中 | Tarjan 8.60× 加速 + 健康门控 + Episode 记忆 + Action 证据 |
| `57854828` | 2026-11-01 | `arc3-recovery-20261031/1` | 27.20 | 28.45 | 自动选中 | 修复冷启动就绪屏障与输出契约后的稳定恢复版 |
| `57825216` / `57790670` | 10-30..31 | `arc3-final-20261030/{1,2}` | 0.00 | 0.00 | 未选中 | 冷启动就绪时序与网关输出契约问题（11-01 已修复） |
| `57611161` | 2026-10-25 | `arc3-evidence-m2-v1` | 0.00 | 0.00 | 未选中 | 公开 25 局验证 47.72，提交端失败 |
| `57424314` | 2026-10-20 | `arc3-swift-w4a16-smoke` | 3.51 | 3.73 | 未选中 | Swift-1.5 W4A16 131k 长上下文冒烟测试 |
| `57098152` / `57126339` | 10-12..13 | `arc3-ports/2` | 15.49 / 12.31 | 20.10 / 21.22 | 未选中 | KV CPU 卸载（`OffloadingConnector`，20 并发流） |
| `57078143` | 2026-10-11 | `arc3-ports/1` | 22.41 | **29.54** | 未选中 | `ARC3_PORTS v1`（merge 平台 + LHS-diff 事实通道） |
| `57042002` | 2026-10-10 | `arc3-trackb/1` | 23.65 | 23.61 | 未选中 | Track-B 合并对比 |
| `56886523` | 2026-10-06 | `arc3-e-slip/1` | 26.66 | **29.93** | 未选中 | 进度速率门控注入（`ARC3_ARM_E`） |
| **`56816669`** | **2026-10-04** | **`arc3-base-dfranzen`** | **21.49** | **36.95** | **未选中** | **M2 基线复现 —— 私榜 #100 / 4,926（银牌区）** |
| 6–7 月探索 | 06-12..07-28 | `starter` / `code-gen-agent` / `duck-gold` | 0.12–1.00 | 0.03–1.02 | 未选中 | 早期自研代理原型与基线校准 |

---

## 四、目录结构

- [`final-solution/`](final-solution/)：11 月 1–2 日终版推理架构、Tarjan 算法加速、构建/校验/回放/发布全链路及审计汇总（`audit_summaries/`）。
- [`cleanroom-solver/`](cleanroom-solver/)：独立纯净室 ARC3 环境、RHAE 官方计分参考实现与纯算法求解器。
- [`experiments/`](experiments/)：预注册多臂对照实验（`bounded-data-workspace/`）、10 月变体集（`oct-duck-variants/`）与早期自研智能体（`early-agents/`）。
- [`research-notes/`](research-notes/)：战略演进（`V6–V10`）、瓶颈分析（`BOTTLENECK_*.md`）与决策信息价值反例实验（`oct07-decision-lab/`）。

---

## 五、测试与复现验证

```bash
# 1. 纯净室算法求解器（94 passed）
pytest cleanroom-solver/tests -q

# 2. EME 早期世界模型智能体（141 passed）
pytest experiments/early-agents/eme/tests -q

# 3. 终版核心推理、Tarjan 等价性与发布校验（282 passed, 1 skipped, 24 subtests passed）
cd final-solution
PYTHONPATH=".:source:/path/to/tufa-arc-agi-framework/src" pytest tests source/tests -q
```

> **说明：** `tests/test_speed_startup.py` 中有 5 项及 `new_checks/test_speed_health_startup.py` 中有 2 项发布前门控测试依赖 11 月 2 日发布前的 `pending` 状态或历史本地路径 `D:/Kaggle/arc3-final-20261030/candidates/recovery-20261031`；其余所有核心推理、Tarjan 等价性、Episode 记忆、动作证据及构建/验证测试均可独立全绿通过。
