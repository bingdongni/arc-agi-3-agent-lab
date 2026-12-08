from __future__ import annotations

import numpy as np
import pytest

from arcengine import Camera, Level, RenderableUserDisplay, Sprite

from inference.scientist.engine_truth import EngineIdentityRegistry, project_engine_frame


class _Interface(RenderableUserDisplay):
    def render_interface(self, frame):
        output = frame.copy()
        output[0, 0:2] = 11
        return output

    def clone(self):
        return _Interface()


class _Game:
    def __init__(self, camera, sprites):
        self.camera = camera
        self.current_level = Level(sprites=sprites, grid_size=(camera.width, camera.height))


def test_project_engine_frame_handles_scale_occlusion_and_interface() -> None:
    lower = Sprite(pixels=[[8, 8], [8, 8]], name="lower", x=0, y=0, layer=0)
    upper = Sprite(pixels=[[9]], name="upper", x=1, y=1, layer=1)
    camera = Camera(width=2, height=2, background=5, letter_box=4, interfaces=[_Interface()])
    grid, objects, diagnostics = project_engine_frame(_Game(camera, [upper, lower]))
    assert grid[0][0:2] == (11, 11)
    assert grid[31][31] == 8
    assert grid[63][63] == 9
    by_name = {item.name: item for item in objects}
    assert (63, 63) in by_name["upper"].cells
    assert (63, 63) not in by_name["lower"].cells
    assert by_name["_Interface"].zone == "hud"
    assert diagnostics["camera"]["scale"] == 32


def test_engine_identity_registry_is_stable_and_episode_scoped() -> None:
    sprite = Sprite(pixels=[[8]], name="player")
    camera = Camera(width=64, height=64)
    _grid, objects, _diagnostics = project_engine_frame(_Game(camera, [sprite]))
    registry = EngineIdentityRegistry()
    first = registry.track_id(objects[0])
    assert registry.track_id(objects[0]) == first
    registry.next_episode()
    assert registry.track_id(objects[0]) != first


def test_projection_rejects_engine_renderer_disagreement(monkeypatch) -> None:
    sprite = Sprite(pixels=[[8]], name="player")
    camera = Camera(width=64, height=64)
    original = camera._raw_render

    def wrong(sprites):
        output = original(sprites)
        output[0, 0] = 3
        return output

    monkeypatch.setattr(camera, "_raw_render", wrong)
    with pytest.raises(ValueError, match="raw renderer disagrees"):
        project_engine_frame(_Game(camera, [sprite]))
