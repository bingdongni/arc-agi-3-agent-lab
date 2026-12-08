# -*- coding: utf-8 -*-
"""ARC Prize 2026 / ARC-AGI-3 「RHAE」计分的 **纯函数参考实现**。

本模块只做一件事：把官方计分规则精确、无副作用地复刻成可测试的纯函数，
并与本地已安装的官方包 ``arc_agi`` 的实现在数值上逐点对拍。

================================ 真值来源（已独立核对） ================================

[A] 本地官方包源码
    C:\\Users\\29051\\AppData\\Local\\Programs\\Python\\Python311\\
        Lib\\site-packages\\arc_agi\\scorecard.py
    关键行（行号以本机该文件为准）:
      第 161 行      self.actions += actions_taken                    # 累计总动作数
      第 166-177 行  「已完成」关卡：计算并记录单关分
      第 170 行      score = ((baseline_actions / actions_taken) ** 2) * 100
      第 171 行      score = min(score, 115.0)   # Cap at 115          # <-- 上限 115(=1.15*100)
      第 172-173 行  actions_taken <= 0 时 score = 0.0
      第 178-183 行  「未完成」关卡：level_scores.append(0.0)         # 记 0 分
      第 191-208 行  to_score()：单局聚合
      第 197 行      weight = self.level_indices[i]                   # 权重 = 1-based 关卡号
      第 204 行      score = total_score / total_weights              # 加权平均
      第 205 行      max_score = max_weights / total_weights * 100    # 完成度上限
      第 206 行      score = min(score, max_score)                    # 二者取较小
      第 487 行      level_index=level_idx + 1                        # 关卡号从 1 开始
      第 613-616 行  多个 environment 取平均                          # 总分 = 各局均分的平均
    环境元数据：arc_agi/models.py 第 30 行 baseline_actions: Optional[list[int]]
    实证：本地 ft09 环境 metadata.json 的 baseline_actions=[43,12,23,28,65,37]
          —— 逐关(差分)口径、非累计（否则不会先 43 后 12）。

[B] 官方文档 https://docs.arcprize.org/methodology （"ARC-AGI-3 Scoring Methodology"，指标名 RHAE）
      - level_score = (human_baseline_actions / ai_actions) ** 2
      - 单关上限 **1.15x**（文档明确为 1.15，而非 1.0）
      - 单局 = 以 1,2,3,...,n 为权重的加权平均
      - 未完成关卡记 0，且压低单局上限：完成 k/n 关时上限 = (1+..+k)/(1+..+n)
      - 总分 = 各局分数的平均，范围 0%..100%

===================================== 单位约定 =====================================
本模块所有返回值统一为 **分数制(0.0 ~ 1.0)**，即 100% == 1.0。
官方包用的是 **百分制(0 ~ 100)**，二者相差 100 倍；对拍时乘 100 即可。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence, Union

__all__ = ["CAP", "level_score", "game_score", "aggregate"]

# 单关得分上限。官方包第 171 行写死 115.0（百分制），官方文档写作 1.15x。
# 关键：上限施加在 **平方之后** —— 即 min(1.15, ratio**2)，而非 (min(1.15, ratio))**2。
CAP: float = 1.15


def level_score(baseline_actions: int, agent_actions: int) -> float:
    """单关得分 S_l = min(CAP, (baseline_actions / agent_actions) ** 2)。

    返回值域：0.0 ~ 1.15（分数制）。

    退化/越界输入的**显式**行为（对齐官方包语义）：
      * agent_actions <= 0        -> 0.0
            （官方包第 169-173 行：``if actions_taken > 0`` 否则 ``score = 0.0``；
             即使「0 动作通关」也被判 0，属防御性处理）
      * baseline_actions <= 0     -> 0.0
            （比值非正，平方后无意义，显式取 0.0）
      * 其它                      -> min(CAP, ratio**2)，ratio = baseline / agent

    注意上限位置：ratio=2 时结果是 min(1.15, 4)=1.15，
    而不是把 ratio 先截断再平方得到的 1.15**2 = 1.3225。
    """
    # 防御 1：agent 没有有效动作数 -> 0 分（对应包内 actions_taken > 0 的门槛）。
    if agent_actions <= 0:
        return 0.0
    # 防御 2：人类基线非正 -> 0 分（避免 ratio<=0 造成的无意义平方结果）。
    if baseline_actions <= 0:
        return 0.0
    # 主公式：相对人类行动效率，平方惩罚（官方包第 170 行，去掉 *100 的百分制换算）。
    ratio = baseline_actions / agent_actions
    # 上限施加在平方之后：min(1.15, ratio^2)（官方包第 171 行 min(score, 115.0)）。
    return min(CAP, ratio * ratio)


def _triangular(n: int) -> int:
    """返回 1 + 2 + ... + n（权重之和），即 n(n+1)/2；n<=0 时返回 0。"""
    # 权重就是 1-based 关卡号，因此总和是三角数；用整数运算避免浮点误差。
    return n * (n + 1) // 2 if n > 0 else 0


def game_score(
    baseline_actions: Sequence[int],
    agent_actions: Sequence[int],
    levels_completed: int,
) -> float:
    """单局(单游戏)得分 E_e，返回值域 0.0 ~ 1.0。

    规则（**严格忠实复刻**官方包 to_score()，第 191-208 行 + 官方文档）：
        设 n = len(baseline_actions) 为该局总关数；
        k = clamp(levels_completed, 0, n) 为实际通关数；
        第 l 关(1-based)权重 w_l = l；
        通关的前 k 关单关分 S_l = level_score(...)；其余关 S_l = 0；
        weighted = Σ_l w_l * S_l / Σ_l w_l                       # 加权平均(含未过关的 0)
        cap      = (Σ_{l: S_l>0} w_l) / (Σ_{l<=n} w_l)           # 完成度上限
        E_e      = min(weighted, cap)

    ⚠ 关键细节（官方包的实现口径，非文档的简写口径）：
        cap 的分子是「**单关分 S_l 严格大于 0** 的关卡的权重和」，而不是简单地
        「前 k 关的权重和」。见 scorecard.py 第 200-201 行 ``if self.level_scores[i] > 0``。
        例如：某关虽被判为 completed，但其动作数为 0（触发 level_score 的 0 分防御），
        该关就不会被计入 cap 分子，于是 cap 反而变小。
        只有在这一类**退化输入**下，本式才与文档简写 (1+..+k)/(1+..+n) 不同；
        只要每个「已完成关卡」都有 >=1 个动作（现实中的必然情况），
        S_l 必 > 0，两者完全等价。

    退化/越界输入的**显式**行为：
      * baseline_actions 为空        -> 0.0（n=0，无关卡可评）
      * levels_completed <= 0        -> 0.0（cap=0，一关没过）
      * levels_completed > n         -> 截断为 n（不可能完成的关卡不予承认）
      * len(agent_actions) < k       -> 缺失动作数的已过关卡 S_l 记 0（既不进分子也不进 cap 分子）
      * len(agent_actions) > n       -> **多余项直接忽略**（以 baseline 长度为准；
                                        这是相对官方包 "_size mismatch -> 0" 更宽松、
                                        更利于作参考实现的取舍，见 test 中的说明）
    """
    # 取人类基线列表长度作为「总关数 n」（baseline 是逐关的权威定义）。
    n = len(baseline_actions)
    # 边界：没有关卡 -> 0 分（对应包内 level_scores 为空时 score=0.0，第 207-208 行）。
    if n == 0:
        return 0.0

    # 把 levels_completed 截断到 [0, n]：既防负数，也防「过 7 关」而实际只有 6 关。
    k = levels_completed
    if k < 0:
        k = 0
    if k > n:
        k = n

    # 全部关卡的权重之和（1+2+...+n）——即分母 Σ_{l<=n} w_l。
    total_w = _triangular(n)

    # 分子：Σ_l w_l * S_l（未通关或动作缺失的关卡贡献 0）。
    weighted_sum = 0.0
    # cap 的分子：只累加「S_l > 0」的关卡权重；复刻包内 max_weights 的语义（第 200-201 行）。
    positive_w = 0
    # 遍历全部 n 关，保证 on-weight / cap 的口径与包一致（1-based 权重）。
    for i in range(n):  # i 为 0-based 关卡下标
        w = i + 1  # 1-based 关卡号即权重
        # 默认该关记 0 分（未通关、或缺少动作数）。
        s = 0.0
        # 只有在「已通关」且「有对应动作数」时才计算单关分。
        if i < k and i < len(agent_actions):
            s = level_score(baseline_actions[i], agent_actions[i])
        # 累加加权分子（未通关/0 分关卡贡献 0）。
        weighted_sum += w * s
        # 仅当分裂严格为正时，才把它计入完成度上限的分子（对齐 max_weights）。
        if s > 0.0:
            positive_w += w
    # 加权平均（分母是全部关的权重和）。
    weighted = weighted_sum / total_w
    # 完成度上限 cap = Σ_{l:S_l>0} w_l / Σ_{l<=n} w_l（对应包内第 205 行 max_score/100）。
    cap = positive_w / total_w
    # 单局分 = min(加权平均, 完成度上限)（对应包内第 206 行）。
    return min(weighted, cap)


def aggregate(games: Iterable[Union[float, Mapping[str, Any], Sequence[Any]]]) -> float:
    """总分 T = 各局得分的**算术平均**，返回值域 0.0 ~ 1.0。

    参数 ``games`` 中每个元素可以是以下三种之一：
      * 一个数值            —— 视为已经算好的单局分（0.0 ~ 1.0），直接参与平均；
      * 一个 Mapping        —— 需含键 ``baseline_actions`` / ``agent_actions`` /
                              ``levels_completed``，内部调用 game_score 计算；
      * 一个长度 3 的序列   —— 解释为 ``(baseline_actions, agent_actions, levels_completed)``。

    退化输入：``games`` 为空 -> 0.0（对应包内 environment_list 为空时 avg_score=0.0，
    第 617-618 行）。
    """
    # 收集每个游戏(environment)折算后的单局分。
    scores: list[float] = []
    # 逐局处理，按元素类型分派到数值 / 字典 / 三元组。
    for g in games:
        # 已是数值：视为预计算好的单局分。
        if isinstance(g, (int, float)) and not isinstance(g, bool):
            scores.append(float(g))
        # 字典：从键取值算 game_score。
        elif isinstance(g, Mapping):
            scores.append(
                game_score(
                    g["baseline_actions"],  # 逐关人类基线
                    g["agent_actions"],  # 逐关智能体动作数
                    g["levels_completed"],  # 通关数
                )
            )
        # 其它可迭代序列：按 (baseline, agent, levels) 解包。
        else:
            baseline, agent, levels = g[0], g[1], g[2]
            scores.append(game_score(baseline, agent, levels))
    # 空输入 -> 0.0（而非抛异常），与官方包空集合语义一致。
    if not scores:
        return 0.0
    # 算术平均：总分 = mean over games。
    return sum(scores) / len(scores)
