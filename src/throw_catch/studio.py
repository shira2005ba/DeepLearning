"""The interactive window: MuJoCo Studio with the scroll direction reversed."""

import mujoco
from mujoco.studio import app, launch_native
from mujoco.studio.viewer_protocol import ViewerConfig

# In MuJoCo 4.2.0 Studio's default mode crashes on startup ("Target not found"):
# its Python renderer cannot draw straight to a window. This mode draws to an
# image first and does open a normal window on Windows, despite its name.
GRAPHICS_MODE = "opengl_headless"


class StudioApp(app.App):
    """Scrolling forward zooms in and scrolling back zooms out.

    Studio 4.2 does the opposite and has no setting for it. If a later MuJoCo
    version changes its direction, remove this class and use app.App.
    """

    def handle_mouse_events(self) -> None:
        camera = self.viewer.camera
        before = camera.distance
        super().handle_mouse_events()
        # Only zooming changes the distance; rotating and panning do not.
        if app.inputs.imgui.GetIO().MouseWheel and camera.distance > 0:
            camera.distance = before * before / camera.distance


def open_viewer(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Show the simulation in a window and run it until the window is closed."""
    config = ViewerConfig(
        title="Throw and catch", width=1280, height=800, gfx=GRAPHICS_MODE
    )
    launch_native.run(
        config, model=model, data=data, plugins=[StudioApp(), *app.SIM_PLUGINS]
    )
