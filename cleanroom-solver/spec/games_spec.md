# ARC-AGI-3 25 局机器可读规格（games_spec）

本文件由 `spec/mine_games.py` 自动生成，静态证据带行号，动态结论为实测。

## 总览表

| 游戏 | win_levels | available_actions | ACTION6 键 | 坐标空间 | display_to_grid | 多帧max | 确定性 | 类别 |
|---|---|---|---|---|---|---|---|---|
| ar25 | 8 | [1, 2, 3, 4, 5, 6, 7] | ['x', 'y'] | display | True | 1 | True | action_avatar_cover_targets |
| bp35 | 9 | [3, 4, 6, 7] | ['x', 'y'] | screen_with_camera_offset | False | 5 | True | platformer_switch_reach |
| cd82 | 6 | [1, 2, 3, 4, 5, 6] | ['x', 'y'] | display | True | 15 | True | rotate_reveal_pattern |
| cn04 | 6 | [1, 2, 3, 4, 5, 6] | ['x', 'y'] | display | True | 1 | True | click_rotate_arrange |
| dc22 | 6 | [1, 2, 3, 4, 6] | ['x', 'y'] | display | True | 1 | True | platformer_puzzle |
| ft09 | 6 | [6] | ['x', 'y'] | display | True | 5 | True | click_toggle_3x3 |
| g50t | 7 | [1, 2, 3, 4, 5] | [] | n/a | False | 10 | True | platformer_jump_scroll |
| ka59 | 7 | [1, 2, 3, 4, 6] | ['x', 'y'] | display | True | 1 | True | move_select_click |
| lf52 | 10 | [1, 2, 3, 4, 6, 7] | ['x', 'y'] | screen_camera_relative | False | 16 | True | platformer_distance_budget |
| lp85 | 8 | [6] | ['x', 'y'] | display | True | 1 | True | click_buttons_cover_goal |
| ls20 | 7 | [1, 2, 3, 4] | [] | n/a | False | 6 | True | move_shape_match_targets |
| m0r0 | 6 | [1, 2, 3, 4, 5, 6] | ['x', 'y'] | display | True | 1 | True | click_pickup_pair_merge |
| r11l | 6 | [6] | ['x', 'y'] | display | True | 3 | True | click_sequence_clear |
| re86 | 8 | [1, 2, 3, 4, 5] | [] | n/a | False | 1 | True | move_paint |
| s5i5 | 8 | [6] | ['x', 'y'] | display | True | 1 | True | click_rotate_recolor_match |
| sb26 | 8 | [5, 6, 7] | ['x', 'y'] | grid | False | 42 | True | click_route_energy |
| sc25 | 6 | [1, 2, 3, 4, 6] | ['x', 'y'] | display | True | 22 | True | click_wizard_spell |
| sk48 | 8 | [1, 2, 3, 4, 6, 7] | ['x', 'y'] | grid | False | 2 | True | move_click_transform |
| sp80 | 6 | [1, 2, 3, 4, 5, 6] | ['x', 'y'] | display | True | 22 | True | click_move_pour |
| su15 | 9 | [6, 7] | ['x', 'y'] | display | True | 5 | True | click_sequence_animate |
| tn36 | 7 | [6] | ['x', 'y'] | display | True | 7 | True | click_scroll_deadline |
| tr87 | 6 | [1, 2, 3, 4] | [] | n/a | False | 1 | True | keyboard_rotate_transform |
| tu93 | 9 | [1, 2, 3, 4] | [] | n/a | False | 8 | True | keyboard_rotate_route |
| vc33 | 7 | [6] | ['x', 'y'] | display | True | 1 | True | click_gravity_push_fill |
| wa30 | 9 | [1, 2, 3, 4, 5] | [] | n/a | False | 1 | True | move_interact |

## 逐局动作空间 / 每关动作集合

- **ar25**：`available_actions=[1, 2, 3, 4, 5, 6, 7]`；动作集合=常量（全 8 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[1, 2, 3, 4, 5, 6, 7]。
- **bp35**：`available_actions=[3, 4, 6, 7]`；动作集合=常量（全 9 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[1, 2, 3, 4, 5, 6, 7]。
- **cd82**：`available_actions=[1, 2, 3, 4, 5, 6]`；动作集合=常量（全 6 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[1, 2, 3, 4, 5, 6]。
- **cn04**：`available_actions=[1, 2, 3, 4, 5, 6]`；动作集合=常量（全 6 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[1, 2, 3, 4, 5, 6]。
- **dc22**：`available_actions=[1, 2, 3, 4, 6]`；动作集合=常量（全 6 关相同）；合法动作子集变化：无；源码中出现的动作：[1, 2, 3, 4, 5, 6]。
- **ft09**：`available_actions=[6]`；动作集合=常量（全 6 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[0, 6]。
- **g50t**：`available_actions=[1, 2, 3, 4, 5]`；动作集合=常量（全 7 关相同）；合法动作子集变化：无；源码中出现的动作：[1, 2, 3, 4, 5]。
- **ka59**：`available_actions=[1, 2, 3, 4, 6]`；动作集合=常量（全 7 关相同）；合法动作子集变化：无；源码中出现的动作：[1, 2, 3, 4, 6]。
- **lf52**：`available_actions=[1, 2, 3, 4, 6, 7]`；动作集合=常量（全 10 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[1, 2, 3, 4, 5, 6, 7]。
- **lp85**：`available_actions=[6]`；动作集合=常量（全 8 关相同）；合法动作子集变化：无；源码中出现的动作：[6]。
- **ls20**：`available_actions=[1, 2, 3, 4]`；动作集合=常量（全 7 关相同）；合法动作子集变化：无；源码中出现的动作：[1, 2, 3, 4]。
- **m0r0**：`available_actions=[1, 2, 3, 4, 5, 6]`；动作集合=常量（全 6 关相同）；合法动作子集变化：无；源码中出现的动作：[1, 2, 3, 4, 6]。
- **r11l**：`available_actions=[6]`；动作集合=常量（全 6 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[6]。
- **re86**：`available_actions=[1, 2, 3, 4, 5]`；动作集合=常量（全 8 关相同）；合法动作子集变化：无；源码中出现的动作：[1, 2, 3, 4, 5]。
- **s5i5**：`available_actions=[6]`；动作集合=常量（全 8 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[6]。
- **sb26**：`available_actions=[5, 6, 7]`；动作集合=常量（全 8 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[5, 6, 7]。
- **sc25**：`available_actions=[1, 2, 3, 4, 6]`；动作集合=常量（全 6 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[1, 2, 3, 4, 6]。
- **sk48**：`available_actions=[1, 2, 3, 4, 6, 7]`；动作集合=常量（全 8 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[1, 2, 3, 4, 6, 7]。
- **sp80**：`available_actions=[1, 2, 3, 4, 5, 6]`；动作集合=常量（全 6 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[1, 2, 3, 4, 5, 6]。
- **su15**：`available_actions=[6, 7]`；动作集合=常量（全 9 关相同）；合法动作子集变化：有：覆写了 _get_valid_actions，合法动作子集会随状态变化（仅内部图搜索使用）；源码中出现的动作：[6, 7]。
- **tn36**：`available_actions=[6]`；动作集合=常量（全 7 关相同）；合法动作子集变化：无；源码中出现的动作：[6]。
- **tr87**：`available_actions=[1, 2, 3, 4]`；动作集合=常量（全 6 关相同）；合法动作子集变化：无；源码中出现的动作：[1, 2, 3, 4]。
- **tu93**：`available_actions=[1, 2, 3, 4]`；动作集合=常量（全 9 关相同）；合法动作子集变化：无；源码中出现的动作：[1, 2, 3, 4]。
- **vc33**：`available_actions=[6]`；动作集合=常量（全 7 关相同）；合法动作子集变化：无；源码中出现的动作：[6]。
- **wa30**：`available_actions=[1, 2, 3, 4, 5]`；动作集合=常量（全 9 关相同）；合法动作子集变化：无；源码中出现的动作：[1, 2, 3, 4, 5]。

## ACTION6 坐标约定（含证据行号）

| 游戏 | 暴露A6 | 键 | 坐标空间 | display_to_grid 行 | 键访问行 | ACTION6 分支行 |
|---|---|---|---|---|---|---|
| ar25 | True | ['x', 'y'] | display | [1773] | [1771, 1772] | [1770] |
| bp35 | True | ['x', 'y'] | screen_with_camera_offset | [] | [4522] | [4519, 4571] |
| cd82 | True | ['x', 'y'] | display | [531] | [644] | [641, 761, 774] |
| cn04 | True | ['x', 'y'] | display | [1043] | [1041, 1042] | [1040] |
| dc22 | True | ['x', 'y'] | display | [10649] | [10647, 10648] | [10641] |
| ft09 | True | ['x', 'y'] | display | [2351] | [2348, 2349] | [2515] |
| g50t | False | [] | n/a | [2830] | [2830] | [] |
| ka59 | True | ['x', 'y'] | display | [41435] | [41433, 41434] | [41431] |
| lf52 | True | ['x', 'y'] | screen_camera_relative | [] | [5810, 5830] | [5809, 5860] |
| lp85 | True | ['x', 'y'] | display | [21377] | [21375, 21376] | [21374] |
| ls20 | False | [] | n/a | [] | [] | [] |
| m0r0 | True | ['x', 'y'] | display | [717] | [715, 716] | [714] |
| r11l | True | ['x', 'y'] | display | [1810] | [] | [1396, 1807] |
| re86 | False | [] | n/a | [] | [] | [] |
| s5i5 | True | ['x', 'y'] | display | [2197] | [2195, 2196] | [2033, 2039, 2045, 2193] |
| sb26 | True | ['x', 'y'] | grid | [] | [883, 884] | [759, 1139, 1148] |
| sc25 | True | ['x', 'y'] | display | [2611] | [2608, 2609] | [1728, 1729, 1730, 1731, 1732, 1733, 1734, 1735, 1736, 2606] |
| sk48 | True | ['x', 'y'] | grid | [] | [726, 727] | [724, 982] |
| sp80 | True | ['x', 'y'] | display | [660] | [833, 834, 868, 869] | [657, 832, 867] |
| su15 | True | ['x', 'y'] | display | [1094] | [1092, 1093] | [949, 1091] |
| tn36 | True | ['x', 'y'] | display | [2622] | [2622] | [2601] |
| tr87 | False | [] | n/a | [] | [] | [] |
| tu93 | False | [] | n/a | [] | [] | [] |
| vc33 | True | ['x', 'y'] | display | [2089] | [2087, 2088] | [2085] |
| wa30 | False | [] | n/a | [] | [] | [] |

## 胜利条件 / 机制（含 next_level 证据行）

- **ar25**（action_avatar_cover_targets）：方向键移动/切换角色，使所有目标标记落到非负像素上；达成后 next_level。
  - next_level 行号：[1691]；lose 行号：[1751, 1767]
  - 关卡结构：grid=[[21, 21], [21, 21], [21, 21], [21, 21], [21, 21], [21, 21], [21, 21], [21, 21]]；变化：8 关共享机制；grid 21x21；StepCounter 64/128/320 逐关递增。
- **bp35**（platformer_switch_reach）：3/4 左右移动、6 点击切换机关方块、7 撤销；抵达终点宝石 next_level，踩尖刺 lose。
  - next_level 行号：[4476]；lose 行号：[4091, 4168, 4187, 4237, 4478]
  - 关卡结构：grid=[[8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8]]；变化：9 关；逻辑网格 8x8 tile，相机滚动，关卡布局变化。
- **cd82**（rotate_reveal_pattern）：方向键选篮筐、点击给篮筐设色、5 发球/回位，令隐藏线图案与目标一致后 next_level。
  - next_level 行号：[731]；lose 行号：[611]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关同机制；篮筐数量/图案参数变化。
- **cn04**（click_rotate_arrange）：点击选择拼块、5 旋转/切换，使可见形状旋转组合后与目标一致 next_level。
  - next_level 行号：[1031]；lose 行号：[1037]
  - 关卡结构：grid=[[20, 20], [20, 20], [20, 20], [20, 20], [20, 20], [20, 20]]；变化：多关同机制；拼块与目标形状变化。
- **dc22**（platformer_puzzle）：方向键移动、5 启用/通行、6 点击切换机关/桥梁，抵达目标 next_level。
  - next_level 行号：[10860]；lose 行号：[10563, 10821, 10833, 10837, 10865]
  - 关卡结构：grid=[[64, 44], [64, 48], [64, 48], [64, 48], [64, 64], [64, 64]]；变化：多关同机制；布局与机关变化。
- **ft09**（click_toggle_3x3）：点击某格使 3x3 邻域循环换色，使颜色相邻关系满足约束（cgj）后 next_level。
  - next_level 行号：[2405]；lose 行号：[2410]
  - 关卡结构：grid=[[32, 32], [32, 32], [32, 32], [32, 32], [32, 32], [32, 32]]；变化：多关同机制；颜色集合与约束、尺寸(16x16 相机)变化。
- **g50t**（platformer_jump_scroll）：方向键移动、5 起跳/施力，平台与背景持续滚动；抵达目标 next_level，背景滚出 lose。
  - next_level 行号：[2784]；lose 行号：[2788]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；grid 64x64；滚动速度/布局变化。
- **ka59**（move_select_click）：方向键移动主体（推进/生长），6 点击切换选中精灵；关卡条件满足后 next_level。
  - next_level 行号：[41443]；lose 行号：[41202, 41445]
  - 关卡结构：grid=[[45, 45], [63, 63], [54, 54], [54, 54], [63, 63], [63, 63], [63, 63]]；变化：多关同机制；布局/目标变化。
- **lf52**（platformer_distance_budget）：方向键移动、5 动作、6 点击(左下 16x16 区为特殊按钮)、7 撤销；抵达目标 next_level；距离预算耗尽 lose。
  - next_level 行号：[5742]；lose 行号：[5746, 5750, 5754, 5758]
  - 关卡结构：grid=[[8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8], [8, 8]]；变化：多关；每关距离预算 asqvqzpfdi 上限不同（与关卡序号相关）。
- **lp85**（click_buttons_cover_goal）：点击按钮把方块移动到 goal 标记上；全部覆盖后 next_level。
  - next_level 行号：[21413]；lose 行号：[21417]
  - 关卡结构：grid=[[32, 19], [41, 41], [39, 31], [57, 57], [27, 32], [60, 64], [48, 36], [63, 63]]；变化：多关同机制；方块/目标数量与按钮布局变化。
- **ls20**（move_shape_match_targets）：方向键移动形状到目标格，需形状/颜色/朝向三者匹配；全部匹配 next_level；步数耗尽 lose。
  - next_level 行号：[1957]；lose 行号：[1963]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；目标集合、可用变换变化（level>0 取消部分提示）。
- **m0r0**（click_pickup_pair_merge）：先点击选中一块(变可放置)，再点击使其移动；把成对的两块并到一起；全部合并 next_level。
  - next_level 行号：[849]；lose 行号：[711]
  - 关卡结构：grid=[[11, 11], [13, 13], [13, 13], [11, 11], [15, 15], [13, 13]]；变化：多关；11x11；对数/布局变化。
- **r11l**（click_sequence_clear）：点击部件推进序列/状态（构件与目标配对），全部完成 next_level；动作数超上限 lose。
  - next_level 行号：[1694]；lose 行号：[1738, 1798]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；序列长度/构件变化。
- **re86**（move_paint）：方向键移动笔刷、5 涂色；涂布满足条件（jeiavrvavi）后 next_level；步数耗尽 lose。
  - next_level 行号：[2138]；lose 行号：[2140]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；目标图案/颜色变化。
- **s5i5**（click_rotate_recolor_match）：点击/拖动滑块使各件的朝向与颜色与目标一致；全部匹配 next_level；步数耗尽 lose。
  - next_level 行号：[2249]；lose 行号：[2251]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；件数/目标变化。
- **sb26**（click_route_energy）：5 放置/连接、6 点击选择、7 撤销；在能量约束下让传导满足条件 next_level；能量 sjcuorclg 耗尽 lose。
  - next_level 行号：[783]；lose 行号：[815, 865]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；grid 64x64；布局变化。
- **sc25**（click_wizard_spell）：选择法术并在 3x3 槽位填图，按顺序施放以达到目标（gmznianfeg）后 next_level。
  - next_level 行号：[1834]；lose 行号：[1874, 2669]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；法术集合与目标变化。
- **sk48**（move_click_transform）：方向键移动主角、6 点击切换方块、7 撤销；把方块堆变换到与目标一致后 next_level；移动预算 qiercdohl 耗尽 lose。
  - next_level 行号：[694]；lose 行号：[722, 743]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；grid 64x64；布局/预算变化。
- **sp80**（click_move_pour）：点击选块、方向键移动、5 倾倒液体；满足 spill 覆盖条件后 next_level；多种 lose 条件。
  - next_level 行号：[725]；lose 行号：[696, 721, 844]
  - 关卡结构：grid=[[16, 16], [16, 16], [16, 16], [20, 20], [20, 20], [20, 20]]；变化：多关；布局/液体量变化。
- **su15**（click_sequence_animate）：点击交互 + 7 推进；完成动画后 next_level；多处失败条件 lose。
  - next_level 行号：[1034]；lose 行号：[1069, 1071, 1081]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；序列/布局变化。
- **tn36**（click_scroll_deadline）：点击解谜；背景持续左移作为时限；解开（fdksqlmpki.vklyonlcrw）next_level，背景滚出 lose。
  - next_level 行号：[2592]；lose 行号：[2596]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；≥5 关时背景每 2 步才移一格。
- **tr87**（keyboard_rotate_transform）：3/4 切换索引，1/2 变换选中列；序列匹配后播放动画 next_level；变换预算 upmkivwyrxz 耗尽 lose。
  - next_level 行号：[971]；lose 行号：[999]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：多关；alter_rules/double_translation/tree_translation 改变规则。
- **tu93**（keyboard_rotate_route）：方向键尝试带动件转向：仅当目标像素==2 时旋转；分阶段状态机；全部件抵达出口 next_level。
  - next_level 行号：[1242]；lose 行号：[1244, 1249]
  - 关卡结构：grid=[[39, 39], [45, 45], [45, 45], [51, 51], [49, 49], [45, 45], [45, 45], [42, 42], [51, 51]]；变化：9 关；grid 39..51，多阶段（kdkehgjrzq=0/1/2）。
- **vc33**（click_gravity_push_fill）：重力下点击方块使其滑动/合并以填补缺口；ielczunthe 判定 next_level；步数耗尽 lose。
  - next_level 行号：[2104]；lose 行号：[2106]
  - 关卡结构：grid=[[32, 32], [32, 32], [52, 52], [64, 64], [64, 64], [64, 64], [48, 48]]；变化：7 关；重力向量 [2,0]/[-3,0]/[0,2]/[0,3]/[3,0]/[0,-2] 与尺寸 32..64 变化。
- **wa30**（move_interact）：方向键移动、5 交互（推箱/收集/开门）；ymzfopzgbq 判定 next_level；步数耗尽 lose。
  - next_level 行号：[1234]；lose 行号：[1236]
  - 关卡结构：grid=[[64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64]]；变化：9 关；grid 64x64；StepCounter 70..200 变化。

## 部分可观测 / 隐藏状态

- **ar25**（_get_hidden_state 覆写=False，行号=[]）：Action/步数上限倒数（lelsvjlwneo.current_steps），以顶栏条渲染进帧。
- **bp35**（_get_hidden_state 覆写=True，行号=[4579]）：自定义打包状态 wjidupyeoa（步数+进度），仅 _get_hidden_state 暴露。
- **cd82**（_get_hidden_state 覆写=True，行号=[777]）：动作数上限倒数（qzgkhffci.current_steps）。
- **cn04**（_get_hidden_state 覆写=True，行号=[1162]）：动作数上限倒数（kpgnbcoir.current_steps）。
- **dc22**（_get_hidden_state 覆写=True，行号=[10872]）：步数上限倒数（ujotjblwn.current_steps）。
- **ft09**（_get_hidden_state 覆写=True，行号=[2500]）：耐力/步数 lpw.dzy（RenderableUserDisplay 渲染为条）。
- **g50t**（_get_hidden_state 覆写=True，行号=[2835]）：滚动计时 ucorwtereb%128（_get_hidden_state 暴露）。
- **ka59**（_get_hidden_state 覆写=True，行号=[41114]）：步数上限倒数（urgssjskot.current_steps）。
- **lf52**（_get_hidden_state 覆写=True，行号=[5868]）：已移动距离 asqvqzpfdi（_get_hidden_state 暴露）。
- **lp85**（_get_hidden_state 覆写=False，行号=[]）：步数上限倒数（toxpunyqe，来自 StepCounter）。
- **ls20**（_get_hidden_state 覆写=True，行号=[2040]）：步数上限倒数（_step_counter_ui）；_get_hidden_state 返回默认。
- **m0r0**（_get_hidden_state 覆写=True，行号=[688]）：动作数 action_count（150 上限，_get_hidden_state 暴露）。
- **r11l**（_get_hidden_state 覆写=True，行号=[1420]）：动作数 + 内部进度状态（_get_hidden_state 暴露）。
- **re86**（_get_hidden_state 覆写=True，行号=[1861]）：步数上限倒数（xikvflgqgp.current_steps）。
- **s5i5**（_get_hidden_state 覆写=True，行号=[2022]）：步数上限倒数（gwiuiwqizb.current_steps）。
- **sb26**（_get_hidden_state 覆写=True，行号=[1126]）：能量 sjcuorclg（渲染为条）+ 内部传导状态。
- **sc25**（_get_hidden_state 覆写=True，行号=[2532]）：法术槽/选中法术/进度状态（_get_hidden_state 暴露）。
- **sk48**（_get_hidden_state 覆写=True，行号=[962]）：[qiercdohl, xsoixcero]（_get_hidden_state 暴露）。
- **sp80**（_get_hidden_state 覆写=True，行号=[848]）：步数上限 + 内部 spill 状态（_get_hidden_state 暴露部分）。
- **su15**（_get_hidden_state 覆写=False，行号=[]）：内部状态机 + step_counter_ui（无 _get_hidden_state 覆写）。
- **tn36**（_get_hidden_state 覆写=False，行号=[]）：背景位置/时限（无 _get_hidden_state 覆写，靠帧观察）。
- **tr87**（_get_hidden_state 覆写=True，行号=[1101]）：变换预算 upmkivwyrxz（_get_hidden_state 暴露）。
- **tu93**（_get_hidden_state 覆写=False，行号=[]）：步数上限倒数（ksulgrfyqx.current_steps，无 _get_hidden_state 覆写）。
- **vc33**（_get_hidden_state 覆写=True，行号=[1822]）：步数上限 StepCounter（_get_hidden_state 暴露 current_steps）。
- **wa30**（_get_hidden_state 覆写=True，行号=[877]）：步数上限倒数（kuncbnslnm.current_steps，_get_hidden_state 暴露）。

## 动画帧

- **ar25**：观测 max_frames/action=1；源码预期多帧=True；有：换角时 8 帧闪烁过场（hsiusrsrdkswnt 分支）。
- **bp35**：观测 max_frames/action=5；源码预期多帧=True；有：动作以帧队列 frames_to_render 回放。
- **cd82**：观测 max_frames/action=15；源码预期多帧=True；有：篮筐发球/回位动画（jgclfnjrnk/hhjooisvrs）。
- **cn04**：观测 max_frames/action=1；源码预期多帧=False；基本单帧（旋转即时）。
- **dc22**：观测 max_frames/action=1；源码预期多帧=True；有：桥梁/通行多段动画（fadccmsnb/fjiyimenq/guspipewt）。
- **ft09**：观测 max_frames/action=5；源码预期多帧=True；基本单帧（点击即变色）。
- **g50t**：观测 max_frames/action=10；源码预期多帧=True；有：跳跃/落点动画帧。
- **ka59**：观测 max_frames/action=1；源码预期多帧=True；有：移动/生长拖尾动画。
- **lf52**：观测 max_frames/action=16；源码预期多帧=True；有：过场/特效帧（jhgacfwhoa 等）。
- **lp85**：观测 max_frames/action=1；源码预期多帧=False；有：方块移动动画。
- **ls20**：观测 max_frames/action=6；源码预期多帧=True；有：进入/完成动画（euemavvxz / ebfuxzbvn 分支）。
- **m0r0**：观测 max_frames/action=1；源码预期多帧=True；有：成对闪烁动画（ukempikfmtm 分支）。
- **r11l**：观测 max_frames/action=3；源码预期多帧=True；有：构件状态动画（ltkvhywjqa 分支）。
- **re86**：观测 max_frames/action=1；源码预期多帧=True；有：涂色扩散动画（ylzrmgmdyh/cptlsijjli 分支）。
- **s5i5**：观测 max_frames/action=1；源码预期多帧=True；有：旋转/换色过渡帧（whoonmfbnp）。
- **sb26**：观测 max_frames/action=42；源码预期多帧=True；有：传导/闪烁动画（多分支计数器）。
- **sc25**：观测 max_frames/action=22；源码预期多帧=True；有：施法演示动画（多状态分支）。
- **sk48**：观测 max_frames/action=2；源码预期多帧=True；有：变换/校验动画（lgdrixfno 分支）。
- **sp80**：观测 max_frames/action=22；源码预期多帧=True；有：液体动画（dkvpswzsjg='spill' 分支）。
- **su15**：观测 max_frames/action=5；源码预期多帧=True；有：过场/特效帧（qygchysnh 状态机）。
- **tn36**：观测 max_frames/action=7；源码预期多帧=True；有：点击后的连锁移动动画。
- **tr87**：观测 max_frames/action=1；源码预期多帧=True；有：匹配成功后的变换动画（yfetxjexviz 分支）。
- **tu93**：观测 max_frames/action=8；源码预期多帧=True；有：分阶段动画（kdkehgjrzq 状态机）。
- **vc33**：观测 max_frames/action=1；源码预期多帧=True；有：方块滑动动画（bnnqyrupir/wqemqapjce）。
- **wa30**：观测 max_frames/action=1；源码预期多帧=False；有：交互动画。

## 确定性验证结果

- **ar25**：match=True，两遍哈希=f98fe2947eae98f7 / f98fe2947eae98f7，final=GAME_OVER
- **bp35**：match=True，两遍哈希=394aed41522a2b9f / 394aed41522a2b9f，final=GAME_OVER
- **cd82**：match=True，两遍哈希=1f926701b80b655f / 1f926701b80b655f，final=GAME_OVER
- **cn04**：match=True，两遍哈希=8ac8c4c02e66db87 / 8ac8c4c02e66db87，final=GAME_OVER
- **dc22**：match=True，两遍哈希=ae1e92e6ad066a82 / ae1e92e6ad066a82，final=GAME_OVER
- **ft09**：match=True，两遍哈希=dd6f3f3bd0a27b77 / dd6f3f3bd0a27b77，final=NOT_FINISHED
- **g50t**：match=True，两遍哈希=cc25f16eb5214a58 / cc25f16eb5214a58，final=GAME_OVER
- **ka59**：match=True，两遍哈希=f28efe2da7b8f54d / f28efe2da7b8f54d，final=GAME_OVER
- **lf52**：match=True，两遍哈希=847840c305ee0be4 / 847840c305ee0be4，final=GAME_OVER
- **lp85**：match=True，两遍哈希=09ca74e6e921937a / 09ca74e6e921937a，final=NOT_FINISHED
- **ls20**：match=True，两遍哈希=bfcb49e53466585b / bfcb49e53466585b，final=GAME_OVER
- **m0r0**：match=True，两遍哈希=0d26f0813007f7b9 / 0d26f0813007f7b9，final=GAME_OVER
- **r11l**：match=True，两遍哈希=d049f7ce0c1f16ec / d049f7ce0c1f16ec，final=GAME_OVER
- **re86**：match=True，两遍哈希=a437a0aa4c0011ce / a437a0aa4c0011ce，final=GAME_OVER
- **s5i5**：match=True，两遍哈希=1fd0a85c1b4b794a / 1fd0a85c1b4b794a，final=GAME_OVER
- **sb26**：match=True，两遍哈希=436736dc4e8544df / 436736dc4e8544df，final=GAME_OVER
- **sc25**：match=True，两遍哈希=9b3a3a11ae8991d7 / 9b3a3a11ae8991d7，final=GAME_OVER
- **sk48**：match=True，两遍哈希=f49a517db0f990c5 / f49a517db0f990c5，final=NOT_FINISHED
- **sp80**：match=True，两遍哈希=225339a801c6a245 / 225339a801c6a245，final=GAME_OVER
- **su15**：match=True，两遍哈希=79ed631e7ec34ec0 / 79ed631e7ec34ec0，final=GAME_OVER
- **tn36**：match=True，两遍哈希=62b4fe49e3ba5a3b / 62b4fe49e3ba5a3b，final=GAME_OVER
- **tr87**：match=True，两遍哈希=5f9516c25de08cf9 / 5f9516c25de08cf9，final=GAME_OVER
- **tu93**：match=True，两遍哈希=55e197db30285318 / 55e197db30285318，final=GAME_OVER
- **vc33**：match=True，两遍哈希=0691da3fc5c6736b / 0691da3fc5c6736b，final=GAME_OVER
- **wa30**：match=True，两遍哈希=9cc8a93f38bb3dc6 / 9cc8a93f38bb3dc6，final=GAME_OVER

## ACTION6 真实约定（结论）

键名固定为 `x`/`y`（ComplexAction，0..63，0-based，原点在左上、y 向下）。默认语义是「64x64 显示空间坐标」，引擎用 `Camera.display_to_grid` 处理缩放(scale)与留白(letterbox)后得到网格坐标。全库未出现 `row`/`col` 键名，也未出现 1-based 或原点在别处的实现。
例外（不使用 arcengine.display_to_grid）：
- **bp35**：坐标空间=screen_with_camera_offset
- **lf52**：坐标空间=screen_camera_relative
- **sb26**：坐标空间=grid
- **sk48**：坐标空间=grid

## 违反「确定性 + 完全可观测」假设的游戏

确定性：脚本对 25 局做了「同实例不同次、同序列两遍」的帧哈希比对，全部一致 → 均已验证为确定性。
完全可观测：以下游戏存在**引擎侧隐藏状态/计数器/计时器**，仅通过内部 `_get_hidden_state` 暴露（API 不返回），帧里最多以 UI 条部分体现，因此严格来说并非「完全可观测」：
- **bp35**：自定义打包状态 wjidupyeoa（步数+进度），仅 _get_hidden_state 暴露。（证据行 [4579]）
- **cd82**：动作数上限倒数（qzgkhffci.current_steps）。（证据行 [777]）
- **cn04**：动作数上限倒数（kpgnbcoir.current_steps）。（证据行 [1162]）
- **dc22**：步数上限倒数（ujotjblwn.current_steps）。（证据行 [10872]）
- **ft09**：耐力/步数 lpw.dzy（RenderableUserDisplay 渲染为条）。（证据行 [2500]）
- **g50t**：滚动计时 ucorwtereb%128（_get_hidden_state 暴露）。（证据行 [2835]）
- **ka59**：步数上限倒数（urgssjskot.current_steps）。（证据行 [41114]）
- **lf52**：已移动距离 asqvqzpfdi（_get_hidden_state 暴露）。（证据行 [5868]）
- **ls20**：步数上限倒数（_step_counter_ui）；_get_hidden_state 返回默认。（证据行 [2040]）
- **m0r0**：动作数 action_count（150 上限，_get_hidden_state 暴露）。（证据行 [688]）
- **r11l**：动作数 + 内部进度状态（_get_hidden_state 暴露）。（证据行 [1420]）
- **re86**：步数上限倒数（xikvflgqgp.current_steps）。（证据行 [1861]）
- **s5i5**：步数上限倒数（gwiuiwqizb.current_steps）。（证据行 [2022]）
- **sb26**：能量 sjcuorclg（渲染为条）+ 内部传导状态。（证据行 [1126]）
- **sc25**：法术槽/选中法术/进度状态（_get_hidden_state 暴露）。（证据行 [2532]）
- **sk48**：[qiercdohl, xsoixcero]（_get_hidden_state 暴露）。（证据行 [962]）
- **sp80**：步数上限 + 内部 spill 状态（_get_hidden_state 暴露部分）。（证据行 [848]）
- **tr87**：变换预算 upmkivwyrxz（_get_hidden_state 暴露）。（证据行 [1101]）
- **vc33**：步数上限 StepCounter（_get_hidden_state 暴露 current_steps）。（证据行 [1822]）
- **wa30**：步数上限倒数（kuncbnslnm.current_steps，_get_hidden_state 暴露）。（证据行 [877]）
此外以下游戏虽未覆写 _get_hidden_state，但存在内部步数/计时逻辑（同样非完全可观测）：
- **ar25**：Action/步数上限倒数（lelsvjlwneo.current_steps），以顶栏条渲染进帧。
- **lp85**：步数上限倒数（toxpunyqe，来自 StepCounter）。
- **su15**：内部状态机 + step_counter_ui（无 _get_hidden_state 覆写）。
- **tn36**：背景位置/时限（无 _get_hidden_state 覆写，靠帧观察）。
- **tu93**：步数上限倒数（ksulgrfyqx.current_steps，无 _get_hidden_state 覆写）。

## 多帧：源码预期 vs 探针观测

多帧只在「正确交互」时出现；盲目/扫描动作常只得到单帧（例如 vc33 第 1 关根本没有可推方块，故任何点击都是单帧）。下表「源码预期」来自逐局阅读 step() 的动画分支：
- **ar25**：预期=True，观测=False（max=1）  ← 预期与观测不一致（需交互到位才触发）
- **bp35**：预期=True，观测=True（max=5）
- **cd82**：预期=True，观测=True（max=15）
- **cn04**：预期=False，观测=False（max=1）
- **dc22**：预期=True，观测=False（max=1）  ← 预期与观测不一致（需交互到位才触发）
- **ft09**：预期=True，观测=True（max=5）
- **g50t**：预期=True，观测=True（max=10）
- **ka59**：预期=True，观测=False（max=1）  ← 预期与观测不一致（需交互到位才触发）
- **lf52**：预期=True，观测=True（max=16）
- **lp85**：预期=False，观测=False（max=1）
- **ls20**：预期=True，观测=True（max=6）
- **m0r0**：预期=True，观测=False（max=1）  ← 预期与观测不一致（需交互到位才触发）
- **r11l**：预期=True，观测=True（max=3）
- **re86**：预期=True，观测=False（max=1）  ← 预期与观测不一致（需交互到位才触发）
- **s5i5**：预期=True，观测=False（max=1）  ← 预期与观测不一致（需交互到位才触发）
- **sb26**：预期=True，观测=True（max=42）
- **sc25**：预期=True，观测=True（max=22）
- **sk48**：预期=True，观测=True（max=2）
- **sp80**：预期=True，观测=True（max=22）
- **su15**：预期=True，观测=True（max=5）
- **tn36**：预期=True，观测=True（max=7）
- **tr87**：预期=True，观测=False（max=1）  ← 预期与观测不一致（需交互到位才触发）
- **tu93**：预期=True，观测=True（max=8）
- **vc33**：预期=True，观测=False（max=1）  ← 预期与观测不一致（需交互到位才触发）
- **wa30**：预期=False，观测=False（max=1）

## 无法从源码确定（unknown）条目

1. ACTION6 的键名在所有 25 局中一致为 'x'/'y'：未发现任何游戏使用 'row'/'col' 键名（脚本用正则扫描 self.action.data.get(...)/self.action.data[...]，全库无 row/col）。
2. 坐标原点方向：arcengine Camera.render 把 sprite.y 映射到输出行索引(向下为正)，display_to_grid 直接取行/列，故原点在左上、y 向下；25 局未发现原点在别处的实现。
3. 是否为 1-based：所有使用 display_to_grid 的游戏其内部 get_sprite_at 用 0-based 网格坐标；ComplexAction 校验域为 ge=0, le=63，故为 0-based。个别游戏（如 sc25 的 3x3 槽用 (sprite.y-49)//5 之类）在游戏内部自行做偏移，但传入的仍是 0..63 的显示坐标。
4. 缩放因子：是否需要乘以 scale 取决于相机尺寸。使用 display_to_grid 的游戏由引擎统一处理；sk48/sb26 相机与网格均为 64x64(scale=1,无留白) 故其「原始网格坐标」与显示坐标数值一致；lf52/bp35 使用自定义相机(带相机偏移)，引擎的 display_to_grid 不适用。
5. bp35 与 lf52 的内部相机几何(视差/缩放/偏移)只能从源码近似判断，未逐帧数值验证其坐标往返一致性 → 标为 partially_unknown。
6. 各局「每关」动作集合：所有 25 局的 obs.available_actions 都来自构造时传入的 _available_actions，脚本确认全库无任何 `_available_actions =` 的再赋值，故每关动作集合为常量=游戏级集合；但 sk48/cn04/cd82/sp80 覆写了 _get_valid_actions，其「合法动作子集」会随状态变化（该子集仅用于内部图搜索，不体现在 obs.available_actions）→ 已单独标注 valid_action_variation。
7. 胜利条件的确切逻辑对部分游戏(如 sc25 法术、ka59 蛇、su15 状态机)只能从大量分支代码推断，未做「实际打通一关」的闭环验证 → 机制类型给出，但精确判定公式标为 source_inferred。

## 运行失败项

无。
