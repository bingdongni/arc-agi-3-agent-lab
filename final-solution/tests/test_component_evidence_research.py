import pytest

from component_evidence_research import components, unique_mask_shifts


def pair(color=3):
    before = [[0]*14 for _ in range(12)]
    after = [[0]*14 for _ in range(12)]
    # A same-color, stationary HUD-like strip defeats whole-color translation.
    for c in range(14):
        before[0][c] = after[0][c] = color
    for r,c in [(4,3),(5,3),(5,4)]:
        before[r][c] = color
        after[r+2][c+3] = color
    return before,after


@pytest.mark.parametrize('color', range(1,16))
def test_correspondences_survive_same_color_static_hud(color):
    before,after = pair(color)
    shifts = [s for s in unique_mask_shifts(before,after) if s.before.color == color]
    assert len(shifts) == 1 and shifts[0].delta == (2,3)
    assert len(shifts[0].before.shape) == 3
    shifted = {(r+2,c+3) for r,c in shifts[0].before.points}
    assert shifted == shifts[0].after.points


def test_duplicate_masks_do_not_imply_object_identity():
    before = [[0]*12 for _ in range(12)]
    after = [[0]*12 for _ in range(12)]
    before[2][2] = before[7][7] = 3
    after[3][2] = after[7][7] = 3
    assert not [s for s in unique_mask_shifts(before,after) if s.before.color == 3]


def test_split_or_merged_shape_is_not_a_translation():
    before,after = pair()
    after[6][7] = 3
    assert not [s for s in unique_mask_shifts(before,after) if s.before.color == 3]


def test_stationary_mask_is_not_movement():
    before,_ = pair()
    assert unique_mask_shifts(before,before) == []


@pytest.mark.parametrize('transform,expected', [
    (lambda g: [row[::-1] for row in g], (2,-3)),
    (lambda g: g[::-1], (-2,3)),
    (lambda g: [list(row) for row in zip(*g)], (3,2)),
])
def test_geometric_transform_equivariance(transform,expected):
    before,after = pair()
    shifts = [s for s in unique_mask_shifts(transform(before),transform(after)) if s.before.color == 3]
    assert len(shifts) == 1 and shifts[0].delta == expected


def test_invalid_and_shape_changed_inputs_are_explicit():
    with pytest.raises(ValueError):
        components([[1,2],[1]])
    assert unique_mask_shifts([[1]],[[1,1]]) == []


def test_colored_components_partition_all_pixels_without_area_filter():
    grid = [[1,1,0],[1,0,2],[3,0,2]]
    points = [point for masks in components(grid,max_area=9).values()
              for mask in masks for point in mask.points]
    assert len(points) == len(set(points)) == 9
