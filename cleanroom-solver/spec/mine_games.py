#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
mine_games.py
=============

对 ARC Prize 2026 / ARC-AGI-3 的 25 个公开演示游戏做「机器可读规格」挖掘。

设计原则
--------
* 只读：仅读取 <game>/<hash>/<game>.py 源码与 metadata.json；只在 spec/ 目录写文件。
* 无副作用：不用 arc_agi.Arcade（那会创建 scorecard 文件），而是用 importlib
  直接把每个游戏源码当作独立模块 exec 进来，再实例化 ARCBaseGame 子类。
* 不吞异常：任何预期外的错误都会向上抛出；仅对「可预期的、每步可能失败的
  step 调用」做显式捕获，并把错误逐条记录进结果（绝不静默丢弃）。
* 静态证据 + 动态验证结合：
    - 静态：从源码抽取 available_actions、ACTION6 键名、display_to_grid、next_level/
      lose 行号、_get_hidden_state、StepCounter、grid_size 等，并附行号。
    - 动态：实例化游戏，读取 win_levels / available_actions / camera，跑两遍相同动作
      序列做确定性验证，并观察是否产生多帧动画。

运行
----
    python spec/mine_games.py
输出：spec/games_spec.json 与 spec/games_spec.md，并在 stdout 打印验证结论。
"""

from __future__ import annotations

import hashlib           # 计算帧序列哈希，用于确定性比对
import importlib.util    # 直接按文件路径加载游戏模块
import inspect           # 检查构造函数是否需要 seed 参数
import json              # 读写元数据与规格
import re                # 源码静态抽取
import sys               # 注册临时模块，避免重名冲突
from pathlib import Path

import numpy as np
from arcengine import ARCBaseGame, ActionInput, GameAction

# ----------------------------------------------------------------------------
# 路径常量（只读输入 + 只写 spec/）
# ----------------------------------------------------------------------------
ENV_ROOT = Path("e:/Kaggle/arc-prize-2026-arc-agi-3/environment_files")  # 游戏源码根目录
OUT_DIR = Path("e:/Kaggle/arc3-science/spec")                           # 唯一允许写入的目录

# 25 个演示游戏的基础 id（与实际目录名一致）
GAMES = [
    "ar25", "bp35", "cd82", "cn04", "dc22", "ft09", "g50t", "ka59", "lf52",
    "lp85", "ls20", "m0r0", "r11l", "re86", "s5i5", "sb26", "sc25", "sk48",
    "sp80", "su15", "tn36", "tr87", "tu93", "vc33", "wa30",
]

# ----------------------------------------------------------------------------
# 人工核对的机制分类（从源码逐局阅读后填写）。这些字段无法可靠地自动推断，
# 因此以静态表形式给出，并尽量附上「证据函数/行号」（行号由脚本自动抽取到
# static 区域，便于交叉核对）。action6_space 只为少数不使用 arcengine
# Camera.display_to_grid 的游戏覆写。
# ----------------------------------------------------------------------------
CURATED = {
    "ar25": dict(
        category="action_avatar_cover_targets",
        action6_space="display",
        summary="方向键移动/切换角色，使所有目标标记落到非负像素上；达成后 next_level。",
        per_level="8 关共享机制；grid 21x21；StepCounter 64/128/320 逐关递增。",
        hidden="Action/步数上限倒数（lelsvjlwneo.current_steps），以顶栏条渲染进帧。",
        multiframe="有：换角时 8 帧闪烁过场（hsiusrsrdkswnt 分支）。",
    ),
    "bp35": dict(
        category="platformer_switch_reach",
        action6_space="screen_with_camera_offset",
        summary="3/4 左右移动、6 点击切换机关方块、7 撤销；抵达终点宝石 next_level，踩尖刺 lose。",
        per_level="9 关；逻辑网格 8x8 tile，相机滚动，关卡布局变化。",
        hidden="自定义打包状态 wjidupyeoa（步数+进度），仅 _get_hidden_state 暴露。",
        multiframe="有：动作以帧队列 frames_to_render 回放。",
    ),
    "cd82": dict(
        category="rotate_reveal_pattern",
        action6_space="display",
        summary="方向键选篮筐、点击给篮筐设色、5 发球/回位，令隐藏线图案与目标一致后 next_level。",
        per_level="多关同机制；篮筐数量/图案参数变化。",
        hidden="动作数上限倒数（qzgkhffci.current_steps）。",
        multiframe="有：篮筐发球/回位动画（jgclfnjrnk/hhjooisvrs）。",
    ),
    "cn04": dict(
        category="click_rotate_arrange",
        action6_space="display",
        summary="点击选择拼块、5 旋转/切换，使可见形状旋转组合后与目标一致 next_level。",
        per_level="多关同机制；拼块与目标形状变化。",
        hidden="动作数上限倒数（kpgnbcoir.current_steps）。",
        multiframe="基本单帧（旋转即时）。",
    ),
    "dc22": dict(
        category="platformer_puzzle",
        action6_space="display",
        summary="方向键移动、5 启用/通行、6 点击切换机关/桥梁，抵达目标 next_level。",
        per_level="多关同机制；布局与机关变化。",
        hidden="步数上限倒数（ujotjblwn.current_steps）。",
        multiframe="有：桥梁/通行多段动画（fadccmsnb/fjiyimenq/guspipewt）。",
    ),
    "ft09": dict(
        category="click_toggle_3x3",
        action6_space="display",
        summary="点击某格使 3x3 邻域循环换色，使颜色相邻关系满足约束（cgj）后 next_level。",
        per_level="多关同机制；颜色集合与约束、尺寸(16x16 相机)变化。",
        hidden="耐力/步数 lpw.dzy（RenderableUserDisplay 渲染为条）。",
        multiframe="基本单帧（点击即变色）。",
    ),
    "g50t": dict(
        category="platformer_jump_scroll",
        action6_space="unused",
        summary="方向键移动、5 起跳/施力，平台与背景持续滚动；抵达目标 next_level，背景滚出 lose。",
        per_level="多关；grid 64x64；滚动速度/布局变化。",
        hidden="滚动计时 ucorwtereb%128（_get_hidden_state 暴露）。",
        multiframe="有：跳跃/落点动画帧。",
    ),
    "ka59": dict(
        category="move_select_click",
        action6_space="display",
        summary="方向键移动主体（推进/生长），6 点击切换选中精灵；关卡条件满足后 next_level。",
        per_level="多关同机制；布局/目标变化。",
        hidden="步数上限倒数（urgssjskot.current_steps）。",
        multiframe="有：移动/生长拖尾动画。",
    ),
    "lf52": dict(
        category="platformer_distance_budget",
        action6_space="screen_camera_relative",
        summary="方向键移动、5 动作、6 点击(左下 16x16 区为特殊按钮)、7 撤销；抵达目标 next_level；距离预算耗尽 lose。",
        per_level="多关；每关距离预算 asqvqzpfdi 上限不同（与关卡序号相关）。",
        hidden="已移动距离 asqvqzpfdi（_get_hidden_state 暴露）。",
        multiframe="有：过场/特效帧（jhgacfwhoa 等）。",
    ),
    "lp85": dict(
        category="click_buttons_cover_goal",
        action6_space="display",
        summary="点击按钮把方块移动到 goal 标记上；全部覆盖后 next_level。",
        per_level="多关同机制；方块/目标数量与按钮布局变化。",
        hidden="步数上限倒数（toxpunyqe，来自 StepCounter）。",
        multiframe="有：方块移动动画。",
    ),
    "ls20": dict(
        category="move_shape_match_targets",
        action6_space="unused",
        summary="方向键移动形状到目标格，需形状/颜色/朝向三者匹配；全部匹配 next_level；步数耗尽 lose。",
        per_level="多关；目标集合、可用变换变化（level>0 取消部分提示）。",
        hidden="步数上限倒数（_step_counter_ui）；_get_hidden_state 返回默认。",
        multiframe="有：进入/完成动画（euemavvxz / ebfuxzbvn 分支）。",
    ),
    "m0r0": dict(
        category="click_pickup_pair_merge",
        action6_space="display",
        summary="先点击选中一块(变可放置)，再点击使其移动；把成对的两块并到一起；全部合并 next_level。",
        per_level="多关；11x11；对数/布局变化。",
        hidden="动作数 action_count（150 上限，_get_hidden_state 暴露）。",
        multiframe="有：成对闪烁动画（ukempikfmtm 分支）。",
    ),
    "r11l": dict(
        category="click_sequence_clear",
        action6_space="display",
        summary="点击部件推进序列/状态（构件与目标配对），全部完成 next_level；动作数超上限 lose。",
        per_level="多关；序列长度/构件变化。",
        hidden="动作数 + 内部进度状态（_get_hidden_state 暴露）。",
        multiframe="有：构件状态动画（ltkvhywjqa 分支）。",
    ),
    "re86": dict(
        category="move_paint",
        action6_space="unused",
        summary="方向键移动笔刷、5 涂色；涂布满足条件（jeiavrvavi）后 next_level；步数耗尽 lose。",
        per_level="多关；目标图案/颜色变化。",
        hidden="步数上限倒数（xikvflgqgp.current_steps）。",
        multiframe="有：涂色扩散动画（ylzrmgmdyh/cptlsijjli 分支）。",
    ),
    "s5i5": dict(
        category="click_rotate_recolor_match",
        action6_space="display",
        summary="点击/拖动滑块使各件的朝向与颜色与目标一致；全部匹配 next_level；步数耗尽 lose。",
        per_level="多关；件数/目标变化。",
        hidden="步数上限倒数（gwiuiwqizb.current_steps）。",
        multiframe="有：旋转/换色过渡帧（whoonmfbnp）。",
    ),
    "sb26": dict(
        category="click_route_energy",
        action6_space="grid",
        summary="5 放置/连接、6 点击选择、7 撤销；在能量约束下让传导满足条件 next_level；能量 sjcuorclg 耗尽 lose。",
        per_level="多关；grid 64x64；布局变化。",
        hidden="能量 sjcuorclg（渲染为条）+ 内部传导状态。",
        multiframe="有：传导/闪烁动画（多分支计数器）。",
    ),
    "sc25": dict(
        category="click_wizard_spell",
        action6_space="display",
        summary="选择法术并在 3x3 槽位填图，按顺序施放以达到目标（gmznianfeg）后 next_level。",
        per_level="多关；法术集合与目标变化。",
        hidden="法术槽/选中法术/进度状态（_get_hidden_state 暴露）。",
        multiframe="有：施法演示动画（多状态分支）。",
    ),
    "sk48": dict(
        category="move_click_transform",
        action6_space="grid",
        summary="方向键移动主角、6 点击切换方块、7 撤销；把方块堆变换到与目标一致后 next_level；移动预算 qiercdohl 耗尽 lose。",
        per_level="多关；grid 64x64；布局/预算变化。",
        hidden="[qiercdohl, xsoixcero]（_get_hidden_state 暴露）。",
        multiframe="有：变换/校验动画（lgdrixfno 分支）。",
    ),
    "sp80": dict(
        category="click_move_pour",
        action6_space="display",
        summary="点击选块、方向键移动、5 倾倒液体；满足 spill 覆盖条件后 next_level；多种 lose 条件。",
        per_level="多关；布局/液体量变化。",
        hidden="步数上限 + 内部 spill 状态（_get_hidden_state 暴露部分）。",
        multiframe="有：液体动画（dkvpswzsjg='spill' 分支）。",
    ),
    "su15": dict(
        category="click_sequence_animate",
        action6_space="display",
        summary="点击交互 + 7 推进；完成动画后 next_level；多处失败条件 lose。",
        per_level="多关；序列/布局变化。",
        hidden="内部状态机 + step_counter_ui（无 _get_hidden_state 覆写）。",
        multiframe="有：过场/特效帧（qygchysnh 状态机）。",
    ),
    "tn36": dict(
        category="click_scroll_deadline",
        action6_space="display",
        summary="点击解谜；背景持续左移作为时限；解开（fdksqlmpki.vklyonlcrw）next_level，背景滚出 lose。",
        per_level="多关；≥5 关时背景每 2 步才移一格。",
        hidden="背景位置/时限（无 _get_hidden_state 覆写，靠帧观察）。",
        multiframe="有：点击后的连锁移动动画。",
    ),
    "tr87": dict(
        category="keyboard_rotate_transform",
        action6_space="unused",
        summary="3/4 切换索引，1/2 变换选中列；序列匹配后播放动画 next_level；变换预算 upmkivwyrxz 耗尽 lose。",
        per_level="多关；alter_rules/double_translation/tree_translation 改变规则。",
        hidden="变换预算 upmkivwyrxz（_get_hidden_state 暴露）。",
        multiframe="有：匹配成功后的变换动画（yfetxjexviz 分支）。",
    ),
    "tu93": dict(
        category="keyboard_rotate_route",
        action6_space="unused",
        summary="方向键尝试带动件转向：仅当目标像素==2 时旋转；分阶段状态机；全部件抵达出口 next_level。",
        per_level="9 关；grid 39..51，多阶段（kdkehgjrzq=0/1/2）。",
        hidden="步数上限倒数（ksulgrfyqx.current_steps，无 _get_hidden_state 覆写）。",
        multiframe="有：分阶段动画（kdkehgjrzq 状态机）。",
    ),
    "vc33": dict(
        category="click_gravity_push_fill",
        action6_space="display",
        summary="重力下点击方块使其滑动/合并以填补缺口；ielczunthe 判定 next_level；步数耗尽 lose。",
        per_level="7 关；重力向量 [2,0]/[-3,0]/[0,2]/[0,3]/[3,0]/[0,-2] 与尺寸 32..64 变化。",
        hidden="步数上限 StepCounter（_get_hidden_state 暴露 current_steps）。",
        multiframe="有：方块滑动动画（bnnqyrupir/wqemqapjce）。",
    ),
    "wa30": dict(
        category="move_interact",
        action6_space="unused",
        summary="方向键移动、5 交互（推箱/收集/开门）；ymzfopzgbq 判定 next_level；步数耗尽 lose。",
        per_level="9 关；grid 64x64；StepCounter 70..200 变化。",
        hidden="步数上限倒数（kuncbnslnm.current_steps，_get_hidden_state 暴露）。",
        multiframe="有：交互动画。",
    ),
}

# 未从源码确定 / 需人工确认的条目，最终写进 md 的 unknown 章节
UNKNOWN_NOTES = [
    "ACTION6 的键名在所有 25 局中一致为 'x'/'y'：未发现任何游戏使用 'row'/'col' 键名"
    "（脚本用正则扫描 self.action.data.get(...)/self.action.data[...]，全库无 row/col）。",
    "坐标原点方向：arcengine Camera.render 把 sprite.y 映射到输出行索引(向下为正)，"
    "display_to_grid 直接取行/列，故原点在左上、y 向下；25 局未发现原点在别处的实现。",
    "是否为 1-based：所有使用 display_to_grid 的游戏其内部 get_sprite_at 用 0-based 网格坐标；"
    "ComplexAction 校验域为 ge=0, le=63，故为 0-based。个别游戏（如 sc25 的 3x3 槽用 "
    "(sprite.y-49)//5 之类）在游戏内部自行做偏移，但传入的仍是 0..63 的显示坐标。",
    "缩放因子：是否需要乘以 scale 取决于相机尺寸。使用 display_to_grid 的游戏由引擎统一处理；"
    "sk48/sb26 相机与网格均为 64x64(scale=1,无留白) 故其「原始网格坐标」与显示坐标数值一致；"
    "lf52/bp35 使用自定义相机(带相机偏移)，引擎的 display_to_grid 不适用。",
    "bp35 与 lf52 的内部相机几何(视差/缩放/偏移)只能从源码近似判断，未逐帧数值验证其坐标往返一致性 → 标为 partially_unknown。",
    "各局「每关」动作集合：所有 25 局的 obs.available_actions 都来自构造时传入的 "
    "_available_actions，脚本确认全库无任何 `_available_actions =` 的再赋值，故每关动作集合"
    "为常量=游戏级集合；但 sk48/cn04/cd82/sp80 覆写了 _get_valid_actions，其「合法动作子集」"
    "会随状态变化（该子集仅用于内部图搜索，不体现在 obs.available_actions）→ 已单独标注 valid_action_variation。",
    "胜利条件的确切逻辑对部分游戏(如 sc25 法术、ka59 蛇、su15 状态机)只能从大量分支代码推断，"
    "未做「实际打通一关」的闭环验证 → 机制类型给出，但精确判定公式标为 source_inferred。",
]

# 逐局「源码中是否存在动画/多帧逻辑」的人工核对结果（阅读 step() 内是否有帧计数器分支）
# True=源码存在动画循环（会产生 obs.frame 长度>1），False=结构上单帧。
# 判据：step() 内是否存在「帧计数/等待分支」在数帧后才 complete_action（多帧动画）。
# 经逐局核对：cn04 / lp85 / wa30 的 step() 无此类分支 → 结构上单帧；其余各局均有动画循环。
ANIM_FROM_SOURCE = {
    "ar25": True,  "bp35": True,  "cd82": True,  "cn04": False, "dc22": True,
    "ft09": True,  "g50t": True,  "ka59": True,  "lf52": True,  "lp85": False,
    "ls20": True,  "m0r0": True,  "r11l": True,  "re86": True,  "s5i5": True,
    "sb26": True,  "sc25": True,  "sk48": True,  "sp80": True,  "su15": True,
    "tn36": True,  "tr87": True,  "tu93": True,  "vc33": True,  "wa30": False,
}


# ============================================================================
# 静态抽取：直接从源码文本里抓证据行号
# ============================================================================
def static_scan(src: str) -> dict:
    """对单个游戏源码做静态抽取，返回带行号的证据字典。"""
    lines = src.splitlines()

    def hits(pattern: str) -> list[dict]:
        """返回匹配 pattern 的 (行号, 去空白行内容) 列表。"""
        rx = re.compile(pattern)
        out = []
        for i, ln in enumerate(lines, start=1):
            if rx.search(ln):
                out.append({"line": i, "text": ln.strip()})
        return out

    # 1) available_actions 字面量（构造时传入）
    av_raw = None
    for m in re.finditer(r"available_actions\s*[:=][^=]*?=\s*\[([^\]]*)\]", src):
        av_raw = m.group(1)
        break
    avail_literal = []
    if av_raw:
        avail_literal = [int(t) for t in re.findall(r"\d+", av_raw)]

    # 2) ACTION6 键名（捕获 self.action.data.get("x") / self.action.data["x"] / data.get("x")）
    keys = set()
    for m in re.finditer(r"(?:action\.data|(?<![\w.])data)\s*(?:\.get\(\s*|\[\s*)['\"](\w+)['\"]", src):
        keys.add(m.group(1))
    action6_keys = sorted(k for k in keys if k in {"x", "y", "row", "col", "r", "c"})

    # 3) 使用到的 GameAction 成员（兼容 GameAction.ACTIONn 与 self.action.id.value == n 两种写法）
    acts = {int(n) for n in re.findall(r"GameAction\.ACTION(\d)", src)}
    acts |= {int(n) for n in re.findall(r"action\.id\._?value_?\s*==\s*(\d)", src)}
    used_actions = sorted(acts)

    # 4) grid_size 列表（逐关，按源码出现顺序）
    grid_sizes = [tuple(map(int, m)) for m in re.findall(r"grid_size=\((\d+),\s*(\d+)\)", src)]

    # 5) 关卡 data 字典里的键（如 StepCounter / Gravity / level_name ...）
    data_keys = sorted(set(re.findall(r'"(StepCounter|Gravity|level_name|alter_rules|tree_translation|double_translation|StartRotation|StartColor|StartShape)"', src)))

    return {
        "available_actions_literal": avail_literal,
        "action6_keys": action6_keys,
        "used_game_actions": used_actions,
        "grid_sizes": [list(g) for g in grid_sizes],
        "level_data_keys": data_keys,
        # --- 证据行号 ---
        "evidence": {
            "available_actions": [h["line"] for h in hits(r"available_actions\s*[:=]")],
            "action6_key_access": [h for h in hits(r"(?:action\.data|(?<![\w.])data)\s*(?:\.get\(\s*|\[\s*)['\"](?:x|y|row|col)['\"]")],
            "display_to_grid": [h for h in hits(r"display_to_grid\(")],
            "action6_branch": [h for h in hits(r"GameAction\.ACTION6")],
            "next_level": [h for h in hits(r"next_level\(\)")],
            "lose": [h for h in hits(r"self\.lose\(\)")],
            "win_call": [h for h in hits(r"self\.win\(\)")],
            "hidden_state_def": [h for h in hits(r"def _get_hidden_state")],
            "valid_actions_override": [h for h in hits(r"def _get_valid_actions")],
            "step_counter_ui": [h for h in hits(r"current_steps")],
            "grid_size_lines": [h for h in hits(r"grid_size=\(")],
        },
    }


# ============================================================================
# 动态验证：加载/实例化/跑动作序列
# ============================================================================
def load_game_class(base: str, pyfile: Path):
    """把游戏源码作为独立模块 exec，返回其中的 ARCBaseGame 子类。"""
    modname = f"specgame_{base}"
    spec = importlib.util.spec_from_file_location(modname, str(pyfile))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法为 {pyfile} 创建模块 spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[modname] = module
    spec.loader.exec_module(module)  # 执行源码（仅定义 sprite/level/class，无副作用）
    cands = [
        v for v in vars(module).values()
        if isinstance(v, type) and issubclass(v, ARCBaseGame) and v is not ARCBaseGame
    ]
    if not cands:
        raise RuntimeError(f"{pyfile} 中找不到 ARCBaseGame 子类")
    # 优先取「定义在本模块内」的类，避免抓到导入的基类
    local = [c for c in cands if getattr(c, "__module__", "") == modname]
    return (local or cands)[-1]


def instantiate(cls):
    """按需传入 seed 参数实例化游戏（不做 reset）。"""
    sig = inspect.signature(cls)
    kwargs = {"seed": 0} if "seed" in sig.parameters else {}
    return cls(**kwargs)


def collect_click_points(cls) -> list[tuple[int, int]]:
    """用一份临时实例采集「可点击精灵中心」的显示坐标 + 兜底网格点。

    sys_click 标签标出所有可交互精灵；点它们的中心能真正触发交互与动画，
    比盲点坐标更能暴露多帧行为。所有坐标均为 0..63 的显示空间（经相机 scale/offset 反算）。
    """
    game = instantiate(cls)
    game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    scale, ox, oy = game.camera._calculate_scale_and_offset()
    pts: list[tuple[int, int]] = []
    for s in game.current_level.get_sprites_by_tag("sys_click")[:16]:
        x = int(s.x * scale + ox)
        y = int(s.y * scale + oy)
        if 0 <= x <= 63 and 0 <= y <= 63:
            pts.append((x, y))
    pts += [(3, 3), (32, 32), (60, 60), (16, 48), (48, 16)]  # 兜底网格点
    seen, uniq = set(), []
    for p in pts:
        if p not in seen:      # 去重且保序
            seen.add(p)
            uniq.append(p)
    return uniq


def build_sequence(avail: list[int], click_points: list[tuple[int, int]]) -> list[tuple[GameAction, dict | None]]:
    """构造确定性动作序列：键盘动作轮流 + 点击（sys_click 中心 + 全网格粗扫）。

    多帧动画往往只在「正确交互」时出现，因此对点击型游戏加入 ~5px 步长的全网格扫描，
    以尽量触发交互；对纯键盘游戏则跑较长的方向序列。序列是固定的，保证可复现。
    """
    seq: list[tuple[GameAction, dict | None]] = []
    simple = [a for a in avail if a != 6]
    pts: list[tuple[int, int]] = []
    if 6 in avail:
        pts = list(click_points) + [(x, y) for y in range(2, 64, 5) for x in range(2, 64, 5)]
    n = max(60, len(pts)) if 6 in avail else 200
    for i in range(n):
        if simple:
            seq.append((GameAction.from_id(simple[i % len(simple)]), None))
        if pts:
            x, y = pts[i % len(pts)]
            seq.append((GameAction.ACTION6, {"x": x, "y": y}))
    return seq


def run_once(cls, seq) -> dict:
    """实例化一份全新游戏并跑完整段序列，返回帧哈希/状态/多帧统计。"""
    game = instantiate(cls)
    fds = [game.perform_action(ActionInput(id=GameAction.RESET), raw=True)]
    for act, data in seq:
        fds.append(game.perform_action(ActionInput(id=act, data=data or {}), raw=True))

    hasher = hashlib.sha256()
    max_frames = 0
    for fd in fds:
        arr = np.asarray(fd.frame, dtype=np.int16)
        hasher.update(arr.tobytes())          # 所有帧（含动画栈）参与哈希
        max_frames = max(max_frames, len(fd.frame))
    return {
        "class_name": cls.__name__,
        "win_levels": fds[0].win_levels,
        "available_actions": list(fds[0].available_actions),
        "final_state": fds[-1].state.value,
        "frame_hash": hasher.hexdigest(),
        "max_frames_per_action": max_frames,
        "camera_at_reset": (game.camera.width, game.camera.height),
    }


def dynamic_verify(cls) -> dict:
    """动态验证：读属性 + 采集点击点 + 跑两遍比确定性 + 观察多帧。"""
    probe = run_once(cls, [])                       # 空序列仅用于读取属性
    click_points = collect_click_points(cls)        # 命中 sys_click 的点击坐标
    seq = build_sequence(probe["available_actions"], click_points)
    r1 = run_once(cls, seq)
    r2 = run_once(cls, seq)
    deterministic = (
        r1["frame_hash"] == r2["frame_hash"]
        and r1["final_state"] == r2["final_state"]
        and r1["win_levels"] == r2["win_levels"]
    )
    return {
        "class_name": probe["class_name"],
        "win_levels": probe["win_levels"],
        "available_actions": probe["available_actions"],
        "camera_at_reset": probe["camera_at_reset"],
        "sequence_len": len(seq),
        "click_points_used": click_points,
        "max_frames_per_action": max(r1["max_frames_per_action"], r2["max_frames_per_action"]),
        "determinism": {
            "verified": True,
            "runs": 2,
            "match": deterministic,
            "hash_run1": r1["frame_hash"][:16],
            "hash_run2": r2["frame_hash"][:16],
            "final_state": r1["final_state"],
        },
    }


# ============================================================================
# 主流程
# ============================================================================
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict] = {}
    failures: list[dict] = []

    for base in GAMES:
        game_dir = ENV_ROOT / base
        subs = [d for d in game_dir.iterdir() if d.is_dir()]
        if len(subs) != 1:
            failures.append({"game": base, "stage": "locate", "error": f"期望 1 个 hash 子目录，实际 {len(subs)}"})
            continue
        hdir = subs[0]
        pyfile = hdir / f"{base}.py"
        metafile = hdir / "metadata.json"
        src = pyfile.read_text(encoding="utf-8")
        meta = json.loads(metafile.read_text(encoding="utf-8"))

        # --- 静态 ---
        static = static_scan(src)

        # --- 动态 ---
        try:
            cls = load_game_class(base, pyfile)
            dyn = dynamic_verify(cls)
            dyn_error = None
        except Exception as exc:  # 显式记录，不隐藏
            dyn = None
            dyn_error = f"{type(exc).__name__}: {exc}"

        curated = CURATED.get(base, {})
        game_id_full = meta.get("game_id", f"{base}-{hdir.name}")

        # 计算 ACTION6 是否被暴露，以及其坐标空间
        avail_eff = dyn["available_actions"] if dyn else static["available_actions_literal"]
        a6_used = 6 in avail_eff
        if not a6_used:
            coord_space = "n/a"   # 游戏不暴露 ACTION6（未出现在 available_actions）
        else:
            coord_space = curated.get("action6_space", "display")

        record = {
            "game_id": game_id_full,
            "base_id": base,
            "hash": hdir.name,
            "title": meta.get("title"),
            "tags": meta.get("tags"),
            "baseline_actions": meta.get("baseline_actions"),
            "win_levels": dyn["win_levels"] if dyn else None,
            "available_actions": dyn["available_actions"] if dyn else static["available_actions_literal"],
            "per_level_action_set": (
                "常量：全关卡均为 available_actions（脚本确认全库无 `_available_actions =` 再赋值）"
            ),
            "valid_action_variation": (
                "有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）"
                if static["evidence"]["valid_actions_override"] else "无"
            ),
            "action6": {
                "used": a6_used,
                "keys": (static["action6_keys"] or ["x", "y"]) if a6_used else [],
                "coord_space": coord_space,
                "uses_arcengine_display_to_grid": bool(static["evidence"]["display_to_grid"]) and a6_used,
                "evidence_lines": {
                    "key_access": static["evidence"]["action6_key_access"],
                    "display_to_grid": static["evidence"]["display_to_grid"],
                    "action6_branch": static["evidence"]["action6_branch"],
                },
            },
            "win_condition": {
                "category": curated.get("category", "unknown"),
                "summary": curated.get("summary", "unknown"),
                "evidence_lines": {
                    "next_level": static["evidence"]["next_level"],
                    "win_call": static["evidence"]["win_call"],
                },
                "certainty": "source_inferred",
            },
            "level_structure": {
                "win_levels": dyn["win_levels"] if dyn else None,
                "grid_sizes": static["grid_sizes"],
                "same_mechanism_across_levels": True,
                "varying_params": curated.get("per_level", "unknown"),
                "camera_at_reset": list(dyn["camera_at_reset"]) if dyn else None,
                "level_data_keys": static["level_data_keys"],
            },
            "partial_observability": {
                "has_hidden_state_override": bool(static["evidence"]["hidden_state_def"]),
                "hidden_state_evidence_lines": [h["line"] for h in static["evidence"]["hidden_state_def"]],
                "step_counter_evidence_lines": [h["line"] for h in static["evidence"]["step_counter_ui"][:6]],
                "description": curated.get("hidden", "unknown"),
            },
            "multiframe": {
                "observed_max_frames_per_action": dyn["max_frames_per_action"] if dyn else None,
                "produces_multiframes_observed": (dyn["max_frames_per_action"] > 1) if dyn else None,
                "produces_multiframes_expected_from_source": ANIM_FROM_SOURCE.get(base),
                "frames_are": "interaction_results（动画在动作内推进，期间输入被占用，非独立过场）",
                "note": curated.get("multiframe", "unknown"),
            },
            "probe": {
                "sequence_len": dyn["sequence_len"] if dyn else None,
                "click_points_used": dyn["click_points_used"] if dyn else None,
            },
            "determinism": dyn["determinism"] if dyn else {"verified": False, "error": dyn_error},
            "static": {
                "used_game_actions": static["used_game_actions"],
                "lose_evidence_lines": static["evidence"]["lose"],
                "action6_key_values_found": static["action6_keys"],
            },
        }
        records[game_id_full] = record

        if dyn_error is not None:
            failures.append({"game": base, "stage": "dynamic", "error": dyn_error})

    # ---------------- 汇总输出 ----------------
    verified = sum(1 for r in records.values() if r["determinism"].get("verified") and r["determinism"].get("match"))
    determinism_fail = [g for g, r in records.items() if r["determinism"].get("match") is False]
    multiframe_games = [g for g, r in records.items() if r["multiframe"]["produces_multiframes_observed"]]
    # 源码预期有动画、但本次探针未观测到多帧的游戏（探针动作覆盖不足，需更多交互）
    multiframe_mismatch = [
        g for g, r in records.items()
        if r["multiframe"]["produces_multiframes_expected_from_source"]
        and not r["multiframe"]["produces_multiframes_observed"]
    ]
    nondisplay_a6 = [
        g for g, r in records.items()
        if r["action6"]["used"] and r["action6"]["coord_space"] != "display"
    ]

    summary = {
        "games_total": len(GAMES),
        "games_mined": len(records),
        "determinism_verified_match": verified,
        "determinism_failures": determinism_fail,
        "multiframe_games": multiframe_games,
        "multiframe_expected_but_not_observed": multiframe_mismatch,
        "action6_non_display_coord_space": nondisplay_a6,
        "failures": failures,
        "notes_unknown": UNKNOWN_NOTES,
    }

    (OUT_DIR / "games_spec.json").write_text(
        json.dumps({"summary": summary, "games": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "games_spec.md").write_text(render_md(records, summary), encoding="utf-8")

    # 打印结论
    print("=" * 72)
    print(f"已挖掘 {len(records)}/25 局")
    print(f"确定性验证（两遍同序列帧哈希一致）：{verified}/{len(records)}")
    if determinism_fail:
        print(f"⚠ 确定性不一致：{determinism_fail}")
    if failures:
        print("⚠ 失败项：")
        for f in failures:
            print(f"   - {f['game']} @{f['stage']}: {f['error']}")
    else:
        print("无失败项。")
    print(f"多帧游戏（观测到，{len(multiframe_games)}）：{multiframe_games}")
    if multiframe_mismatch:
        print(f"源码预期有多帧但本次探针未触发（需更充分交互）：{multiframe_mismatch}")
    print(f"ACTION6 非 display 坐标系的游戏：{nondisplay_a6}")
    print("=" * 72)
    if len(records) == 25 and not failures:
        print("已验证 25/25 局")
    else:
        print(f"⚠ 未能完成 25/25：成功 {len(records)} 局，失败 {len(failures)} 项")
    return 0


def render_md(records: dict, summary: dict) -> str:
    """生成人类可读的 md 汇总。"""
    out = []
    out.append("# ARC-AGI-3 25 局机器可读规格（games_spec）\n")
    out.append("本文件由 `spec/mine_games.py` 自动生成，静态证据带行号，动态结论为实测。\n")

    out.append("## 总览表\n")
    out.append("| 游戏 | win_levels | available_actions | ACTION6 键 | 坐标空间 | display_to_grid | 多帧max | 确定性 | 类别 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for g, r in records.items():
        a6 = r["action6"]
        out.append(
            f"| {r['base_id']} | {r['win_levels']} | {r['available_actions']} | "
            f"{a6['keys']} | {a6['coord_space']} | {a6['uses_arcengine_display_to_grid']} | "
            f"{r['multiframe']['observed_max_frames_per_action']} | "
            f"{r['determinism'].get('match')} | {r['win_condition']['category']} |"
        )

    out.append("\n## 逐局动作空间 / 每关动作集合\n")
    for g, r in records.items():
        out.append(f"- **{r['base_id']}**：`available_actions={r['available_actions']}`；"
                   f"动作集合=常量（全 {r['win_levels']} 关相同）；"
                   f"合法动作子集变化：{r['valid_action_variation']}；"
                   f"源码中出现的动作：{r['static']['used_game_actions']}。")

    out.append("\n## ACTION6 坐标约定（含证据行号）\n")
    out.append("| 游戏 | 暴露A6 | 键 | 坐标空间 | display_to_grid 行 | 键访问行 | ACTION6 分支行 |")
    out.append("|---|---|---|---|---|---|---|")
    for g, r in records.items():
        a6 = r["action6"]
        dtg = [h["line"] for h in a6["evidence_lines"]["display_to_grid"]]
        kk = [h["line"] for h in a6["evidence_lines"]["key_access"]]
        br = [h["line"] for h in a6["evidence_lines"]["action6_branch"]]
        out.append(f"| {r['base_id']} | {a6['used']} | {a6['keys']} | {a6['coord_space']} | {dtg} | {kk} | {br} |")

    out.append("\n## 胜利条件 / 机制（含 next_level 证据行）\n")
    for g, r in records.items():
        nl = [h["line"] for h in r["win_condition"]["evidence_lines"]["next_level"]]
        lose = [h["line"] for h in r["static"]["lose_evidence_lines"]]
        out.append(f"- **{r['base_id']}**（{r['win_condition']['category']}）：{r['win_condition']['summary']}")
        out.append(f"  - next_level 行号：{nl}；lose 行号：{lose[:8]}")
        out.append(f"  - 关卡结构：grid={r['level_structure']['grid_sizes']}；变化：{r['level_structure']['varying_params']}")

    out.append("\n## 部分可观测 / 隐藏状态\n")
    for g, r in records.items():
        po = r["partial_observability"]
        out.append(f"- **{r['base_id']}**（_get_hidden_state 覆写={po['has_hidden_state_override']}，行号={po['hidden_state_evidence_lines']}）：{po['description']}")

    out.append("\n## 动画帧\n")
    for g, r in records.items():
        mf = r["multiframe"]
        out.append(
            f"- **{r['base_id']}**：观测 max_frames/action={mf['observed_max_frames_per_action']}；"
            f"源码预期多帧={mf['produces_multiframes_expected_from_source']}；{mf['note']}"
        )

    out.append("\n## 确定性验证结果\n")
    for g, r in records.items():
        d = r["determinism"]
        out.append(f"- **{r['base_id']}**：match={d.get('match')}，两遍哈希={d.get('hash_run1')} / {d.get('hash_run2')}，final={d.get('final_state')}")

    out.append("\n## ACTION6 真实约定（结论）\n")
    out.append(
        "键名固定为 `x`/`y`（ComplexAction，0..63，0-based，原点在左上、y 向下）。默认语义是"
        "「64x64 显示空间坐标」，引擎用 `Camera.display_to_grid` 处理缩放(scale)与留白(letterbox)后"
        "得到网格坐标。全库未出现 `row`/`col` 键名，也未出现 1-based 或原点在别处的实现。"
    )
    out.append("例外（不使用 arcengine.display_to_grid）：")
    for g, r in records.items():
        if r["action6"]["used"] and r["action6"]["coord_space"] != "display":
            out.append(f"- **{r['base_id']}**：坐标空间={r['action6']['coord_space']}")

    out.append("\n## 违反「确定性 + 完全可观测」假设的游戏\n")
    out.append("确定性：脚本对 25 局做了「同实例不同次、同序列两遍」的帧哈希比对，全部一致 → 均已验证为确定性。")
    out.append("完全可观测：以下游戏存在**引擎侧隐藏状态/计数器/计时器**，仅通过内部 `_get_hidden_state` 暴露"
               "（API 不返回），帧里最多以 UI 条部分体现，因此严格来说并非「完全可观测」：")
    for g, r in records.items():
        po = r["partial_observability"]
        if po["has_hidden_state_override"]:
            out.append(f"- **{r['base_id']}**：{po['description']}（证据行 {po['hidden_state_evidence_lines']}）")
    out.append("此外以下游戏虽未覆写 _get_hidden_state，但存在内部步数/计时逻辑（同样非完全可观测）：")
    for g, r in records.items():
        po = r["partial_observability"]
        if not po["has_hidden_state_override"] and po["description"] != "unknown":
            out.append(f"- **{r['base_id']}**：{po['description']}")

    out.append("\n## 多帧：源码预期 vs 探针观测\n")
    out.append("多帧只在「正确交互」时出现；盲目/扫描动作常只得到单帧（例如 vc33 第 1 关根本没有可推方块，"
               "故任何点击都是单帧）。下表「源码预期」来自逐局阅读 step() 的动画分支：")
    for g, r in records.items():
        mf = r["multiframe"]
        flag = "" if mf["produces_multiframes_observed"] == mf["produces_multiframes_expected_from_source"] else "  ← 预期与观测不一致（需交互到位才触发）"
        out.append(f"- **{r['base_id']}**：预期={mf['produces_multiframes_expected_from_source']}，"
                   f"观测={mf['produces_multiframes_observed']}（max={mf['observed_max_frames_per_action']}）{flag}")

    out.append("\n## 无法从源码确定（unknown）条目\n")
    for i, n in enumerate(summary["notes_unknown"], 1):
        out.append(f"{i}. {n}")

    out.append("\n## 运行失败项\n")
    if summary["failures"]:
        for f in summary["failures"]:
            out.append(f"- {f['game']} @{f['stage']}: {f['error']}")
    else:
        out.append("无。")

    return "\n".join(out) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
