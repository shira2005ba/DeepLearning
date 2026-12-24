from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from throw_catch.scene import build_model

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


def test_reset_returns_to_the_ready_pose():
    model = build_model()
    data = mujoco.MjData(model)  # starts with straight arms, not in the ready pose
    sent = []
    app = studio.StudioApp()
    app.viewer = SimpleNamespace(
        model=model, data=data, send_to_sim=sent.append, get_sim_snapshots=list
    )

    app.reset_physics()

    ready = model.key("ready")
    np.testing.assert_allclose(data.qpos, ready.qpos)
    np.testing.assert_allclose(data.ctrl, ready.ctrl)
    assert [event.key for event in sent] == [ready.id]
