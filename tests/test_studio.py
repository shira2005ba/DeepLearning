from types import SimpleNamespace

import pytest

studio = pytest.importorskip("throw_catch.studio")


@pytest.mark.parametrize(
    ("wheel", "studio_distance", "expected"),
    [
        (1, 4.0, 1.0),  # forward: Studio would zoom out, we zoom in
        (-1, 1.0, 4.0),  # back: Studio would zoom in, we zoom out
        (0, 3.0, 3.0),  # no scrolling: keep what Studio did
    ],
)
def test_scroll_direction_is_reversed(monkeypatch, wheel, studio_distance, expected):
    camera = SimpleNamespace(distance=2.0)

    def studio_zoom(self):
        camera.distance = studio_distance

    monkeypatch.setattr(studio.app.App, "handle_mouse_events", studio_zoom)
    monkeypatch.setattr(
        studio.app.inputs.imgui, "GetIO", lambda: SimpleNamespace(MouseWheel=wheel)
    )
    app = studio.StudioApp()
    app.viewer = SimpleNamespace(camera=camera)

    app.handle_mouse_events()

    assert camera.distance == pytest.approx(expected)
