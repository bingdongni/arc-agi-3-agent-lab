# -*- coding: utf-8 -*-
"""tests/test_reference_scoring.py

对 ``spec/reference_scoring.py`` 的单元测试，并与官方 ``arc_agi`` 包**逐点对拍**。

覆盖内容：
  * 官方数据点 : ft09(6 关环境) 过 4 关 -> 47.62%（社区实测值验证）
  * 完成度上限 : n=7 的局过 3 / 6 / 7 关 -> 21.43% / 75% / 100%
  * 效率项     : a=h ->1.0, a=2h ->0.25, a=5h ->0.04, a=h/2 ->1.15(封顶)
  * 越界/退化  : agent=0、空列表、levels_completed>n、len(agent)>n
  * 对拍       : 与包内 EnvironmentScoreCalculator 及 EnvironmentScorecard._calculate_score
                 逐点比较并断言一致（见本文件末尾）。

运行（Python 3.11.9）：
    C:\\Users\\29051\\AppData\\Local\\Programs\\Python\\Python311\\python.exe -m pytest -q tests/test_reference_scoring.py
"""

# 让本测试文件无论从哪个工作目录运行都能 import 到 spec/reference_scoring.py。
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)  # .../arc3-science
_SPEC_DIR = os.path.join(_ROOT, "spec")
if _SPEC_DIR not in sys.path:
    sys.path.insert(0, _SPEC_DIR)

import math  # noqa: E402

from reference_scoring import CAP, aggregate, game_score, level_score  # noqa: E402

# 与官方包对拍所需的实现（本地已安装 arc_agi / arcengine）。
from arc_agi.scorecard import (  # noqa: E402
    Card,
    EnvironmentInfo,
    EnvironmentScoreCalculator,
    EnvironmentScorecard,
)
from arcengine import GameState  # noqa: E402


# --------------------------------------------------------------------------------------
# 辅助：用官方包里的 EnvironmentScoreCalculator 复算单局分（百分制）。
# 这里把「每一关」显式喂给计算器，level_index 用 1-based（对齐 scorecard.py 第 487 行），
# 从而得到一个与参考实现之间、语义完全对齐的对照。
# --------------------------------------------------------------------------------------
def pkg_game_score(baseline_actions, agent_actions, levels_completed):
    """返回官方包口径下的单局分（百分制 0..100）。"""
    calc = EnvironmentScoreCalculator()
    n = len(baseline_actions)
    for i in range(n):  # i: 0-based
        completed = i < levels_completed
        actions = agent_actions[i] if i < len(agent_actions) else 0
        calc.add_level(
            level_index=i + 1,  # 1-based 关卡号（权重）
            completed=completed,
            actions_taken=actions,
            baseline_actions=baseline_actions[i],
        )
    return calc.to_score().score


# ======================================================================================
# 1) 单关分 level_score —— 效率项与上限
# ======================================================================================
def test_level_score_official_data_points():
    """官方文档表格：baseline=10，agent=10/20/100 -> 1.00 / 0.25 / 0.01。"""
    assert level_score(10, 10) == 1.0
    assert level_score(10, 20) == 0.25
    assert math.isclose(level_score(10, 100), 0.01, rel_tol=0, abs_tol=1e-12)


def test_level_score_efficiency_generic():
    """对任意基线 h：a=h ->1.0，a=2h ->0.25，a=5h ->0.04。"""
    assert level_score(37, 37) == 1.0
    assert math.isclose(level_score(37, 74), 0.25, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(level_score(37, 185), 0.04, rel_tol=0, abs_tol=1e-12)


def test_level_score_cap_is_1_15_not_1_32():
    """上限为 1.15（施加在平方之后），不是 (min(1.15,ratio))^2=1.3225。"""
    # a = h/2，ratio=2，ratio^2=4 -> 封顶 1.15（而错误口径会给 1.3225）。
    assert level_score(10, 5) == 1.15
    # 极端高效也不会超过 1.15。
    assert level_score(10, 1) == 1.15
    # 上限值本身。
    assert CAP == 1.15


def test_level_score_degenerate_inputs():
    """退化输入：0 动作、负值、0 基线。"""
    assert level_score(10, 0) == 0.0  # 0 动作 -> 0（对齐包内 actions_taken>0 门槛）
    assert level_score(10, -3) == 0.0  # 负动作 -> 0
    assert level_score(0, 5) == 0.0  # 0 基线 -> 0
    assert level_score(0, 0) == 0.0  # 双 0 -> 0


def test_level_score_monotonic_and_bounded():
    """单调性：给的动作越少（越高效）分数越高，且恒在 [0,1.15]。"""
    assert level_score(10, 5) > level_score(10, 10) > level_score(10, 20) > level_score(10, 100)
    for a in range(1, 200):
        s = level_score(10, a)
        assert 0.0 <= s <= 1.15 + 1e-12


# ======================================================================================
# 2) 单局分 game_score —— 完成度上限（官方「过 4/6 关 -> 47.62%」等）
# ======================================================================================
def test_game_score_ft09_six_levels_four_completed():
    """官方/社区数据点：6 关游戏过 4 关 = (1+2+3+4)/(1+2+3+4+5+6) = 10/21 = 47.62%。"""
    baseline = [43, 12, 23, 28, 65, 37]  # 取自本地 ft09 环境 metadata.json（逐关口径）
    # 高效智能体：每关都优于人类基线，故 weighted 必然 >= cap，结果由完成度上限决定。
    agent = [1, 1, 1, 1, 1, 1]
    gs = game_score(baseline, agent, levels_completed=4)
    assert math.isclose(gs, 10 / 21, rel_tol=0, abs_tol=1e-12)
    assert round(100 * gs, 2) == 47.62  # 社区实测 47.62
    # 完成度上限 = 10/21，且不得被超过。
    assert math.isclose(gs, 10 / 21, rel_tol=0, abs_tol=1e-12)


def test_game_score_completion_cap_n7():
    """n=7 的局过 3/6/7 关分别得 21.43% / 75% / 100%。"""
    baseline = [10] * 7
    agent = [1] * 7  # 全程高效，只受完成度上限约束
    assert round(100 * game_score(baseline, agent, 3), 2) == 21.43  # 6/28
    assert round(100 * game_score(baseline, agent, 6), 2) == 75.00  # 21/28
    assert round(100 * game_score(baseline, agent, 7), 2) == 100.00  # 28/28
    # 精确分数
    assert math.isclose(game_score(baseline, agent, 3), 6 / 28, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(game_score(baseline, agent, 6), 21 / 28, rel_tol=0, abs_tol=1e-12)
    assert game_score(baseline, agent, 7) == 1.0


def test_game_score_efficiency_mix_below_cap():
    """当不同关卡效率混合、加权平均低于完成度上限时，结果取加权平均。"""
    # 2 关全过：第 1 关超高效(封顶 1.15)，第 2 关 ratio=0.5 -> 0.25。
    # weighted = (1.15*1 + 0.25*2)/3 = 1.65/3 = 0.55；cap = (1+2)/(1+2) = 1.0。
    gs = game_score([10, 10], [5, 20], levels_completed=2)
    assert math.isclose(gs, 1.65 / 3, rel_tol=0, abs_tol=1e-12)
    assert gs < 1.0  # 上限没起作用，说明混合效率确实走加权平均分支


def test_game_score_partial_efficiency_six_levels():
    """6 关全过、效率全部持平人类 -> 恰好 1.0（加权平均=cap）。"""
    gs = game_score([10] * 6, [10] * 6, levels_completed=6)
    assert gs == 1.0


def test_game_score_degenerate_and_out_of_range():
    """空列表 / 0 通关 / 通关数超过总关数 / agent 比 baseline 长。"""
    # 空基线 -> 0
    assert game_score([], [], levels_completed=0) == 0.0
    # 一关没过 -> 0（cap=0）
    assert game_score([10, 10, 10], [5, 5, 5], levels_completed=0) == 0.0
    # 通关数 > 总关数 -> 截断为 n（过 5 关但只有 3 关）
    assert game_score([10, 10, 10], [10, 10, 10], levels_completed=5) == \
        game_score([10, 10, 10], [10, 10, 10], levels_completed=3) == 1.0
    # 负通关数 -> 视为 0
    assert game_score([10, 10], [10, 10], levels_completed=-2) == 0.0
    # agent 比 baseline 长 -> 多余项被忽略，与截断后结果一致
    assert game_score([10, 10, 10], [10, 10, 10, 999, 999], levels_completed=3) == 1.0
    # agent 比 baseline 短且通关数 > len(agent) -> 缺失关卡记 0，不会超过完成度上限
    gs = game_score([10, 10, 10], [10], levels_completed=3)
    assert math.isclose(gs, 1 / 6, rel_tol=0, abs_tol=1e-12)  # 只有第 1 关计入 (1/6)


def test_game_score_zero_actions_level():
    """通关但 0 动作 -> 该关记 0（防御性），不会出现除零。"""
    # 第 1 关 0 动作、第 2 关正常；weighted=(0*1 + 1.0*2)/3 = 2/3；cap=(1+2)/3=1.0 -> 2/3
    gs = game_score([10, 10], [0, 10], levels_completed=2)
    assert math.isclose(gs, 2 / 3, rel_tol=0, abs_tol=1e-12)


def test_game_score_monotonic_in_levels_completed():
    """完成度越高，单局分非递减（在固定高效 agent 下严格递增）。"""
    b = [10] * 7
    a = [1] * 7
    seq = [game_score(b, a, k) for k in range(8)]
    assert all(seq[i] < seq[i + 1] for i in range(len(seq) - 1))


# ======================================================================================
# 3) 总分 aggregate
# ======================================================================================
def test_aggregate_empty_is_zero():
    assert aggregate([]) == 0.0


def test_aggregate_mean_of_numbers():
    assert aggregate([1.0]) == 1.0
    assert math.isclose(aggregate([1.0, 0.5, 0.0]), 0.5, rel_tol=0, abs_tol=1e-12)


def test_aggregate_all_games_perfect():
    """所有游戏满分 -> 总分 100%。"""
    games = [[10, 10, 10, 10],[10, 10, 10, 10],[10, 10, 10, 10]]
    agent = [[10, 10, 10, 10]] * 3
    assert aggregate(games_to_scores(games, agent)) == 1.0


def games_to_scores(baseline_list, agent_list):
    """辅助：把多局 baseline/agent 折算成单局分列表（全通关）。"""
    return [
        game_score(b, a, levels_completed=len(b))
        for b, a in zip(baseline_list, agent_list)
    ]


def test_aggregate_accepts_mappings_and_tuples():
    """aggregate 接受数值 / 字典 / 三元组三种元素形式，且彼此一致。"""
    score_num = game_score([10] * 6, [1] * 6, 4)  # 47.62%
    dict_form = {"baseline_actions": [10] * 6, "agent_actions": [1] * 6, "levels_completed": 4}
    tuple_form = ([10] * 6, [1] * 6, 4)
    assert aggregate([score_num]) == aggregate([dict_form]) == aggregate([tuple_form])
    assert math.isclose(aggregate([dict_form, dict_form]), score_num, rel_tol=0, abs_tol=1e-12)


def test_aggregate_mixed_games_value():
    """混合多局的算术平均正确。"""
    g1 = game_score([10] * 4, [10] * 4, 4)  # 1.0 (全过、持平)
    g2 = game_score([10] * 4, [1] * 4, 2)  # cap = 3/10 = 0.3
    g3 = 0.0  # 手动投放一个 0 分
    assert math.isclose(aggregate([g1, g2, g3]), (g1 + g2 + 0.0) / 3, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(g2, 0.3, rel_tol=0, abs_tol=1e-12)


# ======================================================================================
# 4) 与官方包对拍（EnvironmentScoreCalculator）
# ======================================================================================
def test_parity_with_package_calculator_grid():
    """对一组覆盖性用例，逐点断言 reference 的 100*game_score == 包的 calculator 结果。"""
    cases = [
        ([43, 12, 23, 28, 65, 37], [1, 1, 1, 1, 1, 1], 4),  # ft09, 过 4 关
        ([43, 12, 23, 28, 65, 37], [10, 10, 10, 10, 10, 10], 6),  # 全过、持平
        ([10] * 7, [1] * 7, 3),  # n=7 过 3
        ([10] * 7, [1] * 7, 6),  # n=7 过 6
        ([10] * 7, [1] * 7, 7),  # n=7 过 7
        ([10, 10], [5, 20], 2),  # 混合效率
        ([10, 10, 10], [0, 10, 5], 3),  # 含 0 动作关卡（触发 cap 分子 quirk，见下个测试）
        ([55, 8, 40, 33], [55, 4, 80, 20], 3),  # 部分通关 + 混合效率
        ([100] * 5, [500, 250, 125, 60, 30], 5),  # 全程低效但全过
        ([10], [20], 1),  # 单关
    ]
    for baseline, agent, k in cases:
        expected = pkg_game_score(baseline, agent, k)  # 百分制
        got = 100.0 * game_score(baseline, agent, k)  # 参考实现换算到百分制
        assert math.isclose(got, expected, rel_tol=0, abs_tol=1e-9), (baseline, agent, k, got, expected)


def test_package_quirk_zero_action_completed_level():
    """记录官方包的一个实现 quirk：完成度上限的分子只累加「单关分 > 0」的关卡。

    官方包第 200-201 行 ``if self.level_scores[i] > 0`` 用「分>0」近似「已通关」。
    当某关被判 completed 但动作数为 0（level_score 防御性返回 0.0）时，
    该关不会计入 cap 分子，于是 cap 从 6/6=1.0 掉到 5/6≈0.833，反而压低整局分。
    本参考实现忠实复刻该行为（否则无法与包逐点一致）。
    """
    # 第 1 关用 0 个动作「完成」：level_score=0 -> 不进 cap 分子。
    # weighted = (0*1 + 1.0*2 + 1.15*3)/6 = 5.45/6 ≈ 0.9083
    # cap(包口径) = (2+3)/6 = 5/6 ≈ 0.8333  ->  取 min = 5/6
    ref = game_score([10, 10, 10], [0, 10, 5], 3)
    assert math.isclose(ref, 5 / 6, rel_tol=0, abs_tol=1e-12)
    # 与官方包逐点一致（百分比）。
    assert math.isclose(100.0 * ref, pkg_game_score([10, 10, 10], [0, 10, 5], 3),
                        rel_tol=0, abs_tol=1e-9)
    # 对照：若每个已过关都 >=1 动作（现实必然），cap 回到文档口径 6/6=1.0。
    ref_ok = game_score([10, 10, 10], [1, 10, 5], 3)
    assert ref_ok > ref  # 上限不再被人为压低
    assert math.isclose(100.0 * ref_ok,
                        pkg_game_score([10, 10, 10], [1, 10, 5], 3),
                        rel_tol=0, abs_tol=1e-9)


def test_parity_ft09_end_to_end_calculate_score():
    """端到端对拍 EnvironmentScorecard._calculate_score：ft09 过 4 关。"""
    baseline = [43, 12, 23, 28, 65, 37]  # 6 关
    agent = [1, 1, 1, 1, 1, 1]
    # 构造官方 Card：逐关用 1 个动作完成 4 关，累计动作 [1,2,3,4]，随后卡住。
    # actions_by_level 的元素是 (累计通关数, 此时的累计动作数)。
    actions_by_level = [[(1, 1), (2, 2), (3, 3), (4, 4)]]
    card = Card.model_validate(
        {
            "game_id": "ft09-0d8bbf25",
            "total_plays": 1,
            "guids": ["g1"],
            "levels_completed": [4],
            "states": [GameState.GAME_OVER],
            "actions": [4],
            "actions_by_level": actions_by_level,
            "resets": [0],
        }
    )
    env_info = EnvironmentInfo(game_id="ft09-0d8bbf25", title="FT09", baseline_actions=baseline)
    es = EnvironmentScorecard._calculate_score(card, "ft09-0d8bbf25", 0, env_info, None)
    # 官方包结果：47.619...% ；参考实现换算后应完全一致。
    assert math.isclose(es.score, 100.0 * game_score(baseline, agent, 4), rel_tol=0, abs_tol=1e-9)
    assert round(es.score, 2) == 47.62
    # 校验官方包内部的分关记录：前 4 关均被单关上限 115 封顶、后 2 关记为 0。
    assert es.level_scores == [115.0, 115.0, 115.0, 115.0, 0.0, 0.0]
    # 单局分被「完成度上限」10/21 拉回到 47.62%（而非加权平均的 115*10/21≈54.76）。
    assert es.score < 115.0 * 10 / 21


def test_parity_cap_behavior_with_package():
    """验证「单关上限 1.15」在包内确为 min(score, 115.0)，而非 1.3225*100=132.25。"""
    # 单关、远超人类效率：baseline=10, agent=1 -> ratio^2=100 -> 包封顶 115。
    calc = EnvironmentScoreCalculator()
    calc.add_level(level_index=1, completed=True, actions_taken=1, baseline_actions=10)
    pkg = calc.to_score().score  # 单关，cap=max_weights/total_weights*100=100 -> min(115,100)=100
    # 单关全过的局，最高就是 100%（cap=100 生效），说明单关的 1.15 不会让整局超过 100%。
    assert pkg == 100.0
    assert 100.0 * game_score([10], [1], 1) == 100.0
    # 用两关的混合场景才能观察到 1.15 的作用（第 1 关封顶 1.15，第 2 关低效）。
    gs = game_score([10, 10], [1, 100], 2)  # weighted=(1.15*1 + 0.01*2)/3 ≈ 0.39
    pkg2 = pkg_game_score([10, 10], [1, 100], 2)
    assert math.isclose(100.0 * gs, pkg2, rel_tol=0, abs_tol=1e-9)


# ======================================================================================
# 5) 纯函数性质
# ======================================================================================
def test_purity_repeatability():
    """相同输入多次调用结果完全一致（无全局状态）。"""
    args = ([43, 12, 23, 28, 65, 37], [1, 2, 3, 4, 5, 6], 4)
    first = game_score(*args)
    assert all(game_score(*args) == first for _ in range(5))
    # 不改动输入列表
    b = [10] * 4
    a = [1] * 4
    _ = game_score(b, a, 2)
    assert b == [10] * 4 and a == [1] * 4
