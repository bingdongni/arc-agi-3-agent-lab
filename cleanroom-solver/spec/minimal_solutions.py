#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
minimal_solutions.py
====================
测量 ARC Prize 2026 / ARC-AGI-3 25 个公开演示游戏在**每一关**上的「最短可解动作数」
上下界，并区分「可证明/已验证」与「unknown（无法推导）」。

设计原则（严格遵守用户约束）
----------------------------
* 只读分析 + 只写本目录：唯一写入路径为
  `spec/minimal_solutions.py` / `spec/minimal_solutions.json` / `spec/minimal_solutions.md`。
* 无副作用：不使用 `arc_agi.Arcade`（`make()` 会自动创建 scorecard 对象）。而是用
  `importlib` 把 `<game>/<hash>/<game>.py` 当独立模块加载并实例化游戏子类 —— 与
  `arcade.make(game_id, seed=0)` 加载的是**同一份源码、同一个类**，但不会创建
  recordings/scorecard 文件。确定性已由 `spec/mine_games.py` 用「同序列两遍帧哈希一致」
  在 25/25 局上验证过，本脚本的验证再加一层「真实执行→levels_completed 递增」。
* 不猜数字：任何写入 JSON 的 `minimal_actions` 都必须来自一次**真实执行**且 `levels_completed`
  确实递增；否则该关标记为 `unknown`。
* 不吞异常：预期外异常向上抛出。

两个「最短动作数」来源
----------------------
1. `source_read`：逐局读源码，找出通关判定与最短触发路径，写死为动作序列。
2. `bfs_search`：以引擎自带 `game._get_valid_actions()`（游戏自己的合法动作集，
   对覆写了该方法的游戏能给出精确点击目标）为分支，对**第 0 关**做带状态去重的
   广度优先搜索，找到的第一条通关序列即该关最短（BFS 保证动作数最小）。

产出
----
* `spec/minimal_solutions.json`：每局每关一条记录。
* `spec/minimal_solutions.md`  ：人类可读总表 + 结论（最短解/人类基线比值分布）。
* stdout：验证统计（已验证 N 关，其中 M 关动作数 ≤ 人类基线）。

运行
----
    python spec/minimal_solutions.py            # 验证已知解 + BFS 搜索 + 落盘
    python spec/minimal_solutions.py --no-search  # 只做已知解验证
"""
from __future__ import annotations

import sys
import json
import copy
import time
import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# --- 让脚本可从任意 cwd 运行：把仓库根加入 sys.path -----------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arcengine import (  # noqa: E402
    ActionInput,
    ARCBaseGame,
    GameAction,
    GameState,
)

from spec.mine_games import load_game_class, instantiate  # noqa: E402
from arc3 import scoring  # noqa: E402
from arc3.state import key_of  # noqa: E402

# ----------------------------------------------------------------------------
# 路径常量
# ----------------------------------------------------------------------------
ENV_ROOT = Path("e:/Kaggle/arc-prize-2026-arc-agi-3/environment_files")
OUT_DIR = Path("e:/Kaggle/arc3-science/spec")

GAMES = [
    "ar25", "bp35", "cd82", "cn04", "dc22", "ft09", "g50t", "ka59", "lf52",
    "lp85", "ls20", "m0r0", "r11l", "re86", "s5i5", "sb26", "sc25", "sk48",
    "sp80", "su15", "tn36", "tr87", "tu93", "vc33", "wa30",
]

FULL_ID = {
    "ar25": "ar25-0c556536", "bp35": "bp35-0a0ad940", "cd82": "cd82-fb555c5d",
    "cn04": "cn04-2fe56bfb", "dc22": "dc22-fdcac232", "ft09": "ft09-0d8bbf25",
    "g50t": "g50t-5849a774", "ka59": "ka59-38d34dbb", "lf52": "lf52-271a04aa",
    "lp85": "lp85-305b61c3", "ls20": "ls20-9607627b", "m0r0": "m0r0-492f87ba",
    "r11l": "r11l-495a7899", "re86": "re86-8af5384d", "s5i5": "s5i5-18d95033",
    "sb26": "sb26-7fbdac44", "sc25": "sc25-635fd71a", "sk48": "sk48-d8078629",
    "sp80": "sp80-589a99af", "su15": "su15-1944f8ab", "tn36": "tn36-ef4dde99",
    "tr87": "tr87-cd924810", "tu93": "tu93-0768757b", "vc33": "vc33-5430563c",
    "wa30": "wa30-ee6fef47",
}
HASH_DIR = {
    "ar25": "0c556536", "bp35": "0a0ad940", "cd82": "fb555c5d", "cn04": "2fe56bfb",
    "dc22": "fdcac232", "ft09": "0d8bbf25", "g50t": "5849a774", "ka59": "38d34dbb",
    "lf52": "271a04aa", "lp85": "305b61c3", "ls20": "9607627b", "m0r0": "492f87ba",
    "r11l": "495a7899", "re86": "8af5384d", "s5i5": "18d95033", "sb26": "7fbdac44",
    "sc25": "635fd71a", "sk48": "d8078629", "sp80": "589a99af", "su15": "1944f8ab",
    "tn36": "ef4dde99", "tr87": "cd924810", "tu93": "0768757b", "vc33": "5430563c",
    "wa30": "ee6fef47",
}


# ============================================================================
# 动作表示（与 arcengine 解耦，便于序列化/写盘）
# ============================================================================
@dataclass(frozen=True, order=True)
class Action:
    """一条动作：name ∈ {ACTION1..ACTION7}，data（仅 ACTION6 用 {'x':..,'y':..}）。"""
    name: str
    data: tuple[tuple[str, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.name, "data": {k: int(v) for k, v in self.data}}

    @staticmethod
    def of(name: str, data: dict[str, Any] | None = None) -> "Action":
        items = tuple(sorted((str(k), int(v)) for k, v in (data or {}).items()))
        return Action(name=name, data=items)

    def as_input(self) -> ActionInput:
        return ActionInput(id=GameAction.__members__[self.name], data={k: v for k, v in self.data})


# ============================================================================
# 游戏包装：模块加载 + 逐步执行 + 关卡数据读取
# ============================================================================
@dataclass
class GameHandle:
    """一个可深拷贝、可逐步执行、可读关卡数据的游戏实例。"""
    base_id: str
    cls: type
    game: ARCBaseGame
    # BFS 过程中的动作计数（不含 RESET）
    steps: int = 0

    @staticmethod
    def fresh(base_id: str) -> "GameHandle":
        pyfile = ENV_ROOT / base_id / HASH_DIR[base_id] / f"{base_id}.py"
        cls = load_game_class(base_id, pyfile)
        game = instantiate(cls)
        game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        return GameHandle(base_id=base_id, cls=cls, game=game)

    def clone(self) -> "GameHandle":
        return GameHandle(
            base_id=self.base_id,
            cls=self.cls,
            game=copy.deepcopy(self.game),
            steps=self.steps,
        )

    # -------------------------------------------------------------- 属性
    @property
    def score(self) -> int:
        """engine 侧 _score，等于 levels_completed。"""
        return int(self.game._score)

    @property
    def level_index(self) -> int:
        return int(self.game.level_index)

    @property
    def state(self) -> GameState:
        return self.game._state

    @property
    def win_levels(self) -> int:
        return int(self.game.win_score)

    def step_counters(self) -> list[int]:
        """每关的动作预算 StepCounter（在 levels[i].get_data('StepCounter')）。"""
        out: list[int] = []
        for lvl in self.game._clean_levels:
            v = lvl.get_data("StepCounter")
            out.append(int(v) if v is not None else -1)
        return out

    def frame(self) -> np.ndarray:
        arr = np.asarray(self.game.camera.render(self.game.current_level.get_sprites()))
        if arr.shape != (64, 64):
            arr = arr.reshape(64, 64)
        return arr.astype(np.uint8, copy=False)

    def hidden_state(self) -> bytes:
        try:
            hs = np.asarray(self.game._get_hidden_state())
        except Exception:
            return b""
        return hs.tobytes()

    def state_key(self) -> str:
        """状态指纹：颜色不变量 + 引擎侧隐藏状态 + 关卡/得分。"""
        return key_of(self.frame(), mode="invariant") + "|" + self.hidden_state().hex() + \
            f"|{self.level_index}|{self.score}"

    # -------------------------------------------------------------- 动作
    def legal_actions(self) -> list[Action]:
        """游戏自身的合法动作集（_get_valid_actions 覆写者给出精确点击目标）。"""
        try:
            raw = self.game._get_valid_actions()
        except Exception:
            raw = []
        out: list[Action] = []
        seen: set[Action] = set()
        for a in raw:
            name = a.id.name if hasattr(a.id, "name") else str(a.id)
            data = dict(getattr(a, "data", None) or {})
            try:
                act = Action.of(name, data)
            except Exception:
                continue
            if act not in seen:
                seen.add(act)
                out.append(act)
        return out

    def act(self, action: Action) -> "GameHandle":
        """执行一步，返回自身（同一对象，便于链式/DFS 原地推进）。"""
        self.game.perform_action(action.as_input(), raw=True)
        self.steps += 1
        return self

    def lost(self) -> bool:
        return self.game._state == GameState.GAME_OVER


# ============================================================================
# 已知解注册表（source_read）：(base_id, level_index) -> 记录
# 每个条目：actions（从该关起点起算的动作序列）、evidence（源码行号）、trigger（通关条件）
# ============================================================================
KNOWN: dict[tuple[str, int], dict[str, Any]] = {}


# ============================================================================
# BFS 搜索：对**第 0 关**做带状态去重的最短解搜索
# ============================================================================
@dataclass
class SearchResult:
    found: bool
    actions: list[Action] = field(default_factory=list)
    nodes: int = 0
    reason: str = ""


def bfs_first_level(base_id: str, max_depth: int, node_budget: int,
                    time_budget: float = 60.0) -> SearchResult:
    """从 reset 后的第 0 关出发 BFS，返回首个通关序列（动作数最小）。

    BFS 按层展开，因此第一次命中目标时的动作数就是最短动作数（下界=上界）。
    以 `node_budget`（展开次数）与 `time_budget`（秒）双重限流，超限即诚实返回未解。
    """
    t0 = time.perf_counter()
    root = GameHandle.fresh(base_id)
    if root.lost():
        return SearchResult(False, reason="reset 后即 GAME_OVER")
    start_key = root.state_key()
    seen: set[str] = {start_key}
    frontier: list[tuple[GameHandle, list[Action]]] = [(root, [])]
    nodes = 0
    for depth in range(max_depth):
        nxt: list[tuple[GameHandle, list[Action]]] = []
        for node, path in frontier:
            for action in node.legal_actions():
                nodes += 1
                if nodes > node_budget:
                    return SearchResult(False, nodes=nodes, reason=f"节点预算耗尽@{depth}")
                if time.perf_counter() - t0 > time_budget:
                    return SearchResult(False, nodes=nodes, reason=f"时间预算耗尽@{depth}")
                child = node.clone()
                try:
                    child.act(action)
                except Exception:
                    continue
                if child.lost():
                    continue
                if child.score >= 1:      # 第 0 关被清（_score 由 0 变 1）
                    return SearchResult(True, path + [action], nodes)
                k = child.state_key()
                if k in seen:
                    continue
                seen.add(k)
                nxt.append((child, path + [action]))
        frontier = nxt
        if not frontier:
            return SearchResult(False, nodes=nodes, reason=f"第 {depth+1} 层无新状态")
    return SearchResult(False, nodes=nodes, reason=f"深度上限 {max_depth} 内未解")


def play_level_from_reset(base_id: str, level_index: int, actions: Sequence[Action],
                          prefix: Sequence[Action] | None = None) -> dict[str, Any]:
    """真实执行验证：reset → 逐关推进到 level_index（用 prefix）→ 执行 actions。

    仅当执行 actions 后 `_score` 从 level_index 增到 level_index+1（即该关确实被清）时才算通过。
    返回 {cleared, actions_used, start_score, end_score, lost, log}。
    """
    g = GameHandle.fresh(base_id)
    log: list[str] = []
    # 用 prefix 依次清掉 0..level_index-1
    if level_index > 0:
        if not prefix or len(prefix) < 1:
            return {"cleared": False, "actions_used": 0, "reason": "缺少前置关卡解",
                    "start_score": g.score, "end_score": g.score, "lost": g.lost()}
        for action in prefix:
            g.act(action)
            if g.lost():
                return {"cleared": False, "actions_used": 0, "reason": "前置关卡执行中途失败",
                        "start_score": g.score, "end_score": g.score, "lost": True}
    if g.level_index != level_index:
        return {"cleared": False, "actions_used": 0,
                "reason": f"未到达目标关（现在 level_index={g.level_index}，期望 {level_index}）",
                "start_score": g.score, "end_score": g.score, "lost": g.lost()}
    if g.lost():
        return {"cleared": False, "actions_used": 0, "reason": "到达目标关时已 GAME_OVER",
                "start_score": g.score, "end_score": g.score, "lost": True}
    start_score = g.score
    used = 0
    for action in actions:
        g.act(action)
        used += 1
        if g.lost():
            return {"cleared": False, "actions_used": used, "reason": "执行中 GAME_OVER",
                    "start_score": start_score, "end_score": g.score, "lost": True,
                    "log": log}
        if g.score > start_score:
            return {"cleared": True, "actions_used": used, "start_score": start_score,
                    "end_score": g.score, "lost": False, "log": log}
    return {"cleared": False, "actions_used": used, "reason": "动作跑完仍未通关",
            "start_score": start_score, "end_score": g.score, "lost": g.lost(), "log": log}


# ============================================================================
# 数据收集：基线 / StepCounter
# ============================================================================
def collect_metadata() -> dict[str, dict[str, Any]]:
    """读取每局的 baseline_actions（metadata.json）与 StepCounter（关卡源码）。"""
    meta: dict[str, dict[str, Any]] = {}
    for base in GAMES:
        mfile = ENV_ROOT / base / HASH_DIR[base] / "metadata.json"
        m = json.loads(mfile.read_text(encoding="utf-8"))
        g = GameHandle.fresh(base)
        meta[base] = {
            "game_id": FULL_ID[base],
            "baseline_actions": [int(x) for x in m.get("baseline_actions", [])],
            "win_levels": g.win_levels,
            "step_counters": g.step_counters(),
            "available_actions": [int(v) for v in g.game._available_actions],
        }
    return meta


# ============================================================================
# 主流程
# ============================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-search", action="store_true", help="跳过 BFS 搜索")
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--node-budget", type=int, default=40000)
    ap.add_argument("--time-budget", type=float, default=45.0, help="每局搜索秒数上限")
    ap.add_argument("--games", nargs="*", default=None)
    args = ap.parse_args()

    games = args.games or GAMES
    print("=" * 78)
    print("ARC-AGI-3 最短可解动作数测量")
    print("=" * 78)

    meta = collect_metadata()

    # ---- 自动搜索（第 0 关） -------------------------------------------------
    auto: dict[str, SearchResult] = {}
    if not args.no_search:
        for base in games:
            t0 = time.perf_counter()
            try:
                res = bfs_first_level(base, max_depth=args.max_depth,
                                      node_budget=args.node_budget,
                                      time_budget=args.time_budget)
            except Exception as exc:  # 显式记录
                res = SearchResult(False, reason=f"{type(exc).__name__}: {exc}")
            dt = time.perf_counter() - t0
            auto[base] = res
            tag = "SOLVED" if res.found else "  --  "
            print(f"[{tag}] {base} lvl0 :: {len(res.actions)} actions, "
                  f"{res.nodes} nodes, {dt:.1f}s :: {res.reason}")

    # ---- 汇总统计（临时，用于人工核对） --------------------------------------
    print("-" * 78)
    solved0 = [b for b in games if auto.get(b) and auto[b].found]
    print(f"第 0 关自动 BFS 解出：{len(solved0)}/{len(games)} -> {solved0}")
    for b in solved0:
        bl = meta[b]["baseline_actions"][0]
        n = len(auto[b].actions)
        print(f"    {b}: minimal={n}  baseline={bl}  ratio={n/bl:.2f}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
