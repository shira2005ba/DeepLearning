"""The interactive window: MuJoCo Studio trimmed down to what this project uses."""

from dataclasses import dataclass

import mujoco
from mujoco.studio import app, launch_native, messages, plugin, sim, ux
from mujoco.studio.app.inputs import imgui
from mujoco.studio.viewer_protocol import ViewerConfig

from throw_catch.actions import ACTIONS, ActionPlayer

# In MuJoCo 4.2.0 Studio's default mode crashes on startup ("Target not found"):
# its Python renderer cannot draw straight to a window. This mode draws to an
# image first and does open a normal window on Windows, despite its name.
GRAPHICS_MODE = "opengl_headless"

SECTION = int(imgui.TreeNodeFlags.SpanAvailWidth) | int(imgui.TreeNodeFlags.Framed)
OPEN_SECTION = SECTION | int(imgui.TreeNodeFlags.DefaultOpen)


@dataclass(frozen=True)
class ActionEvent(messages.Event):
    """Sent from the window to the simulation when an action button is pressed."""

    arm: str
    action: str


class ActionPlugin(plugin.SimPlugin):
    """Runs the actions inside the simulation loop."""

    def __init__(self) -> None:
        self._player: ActionPlayer | None = None

    @messages.handler
    def _on_model(self, event: messages.PostModelEvent) -> None:
        self._player = ActionPlayer(event.model)

    @messages.handler
    def _on_action(self, event: ActionEvent) -> bool:
        self._player.start(self.handle.data, event.arm, event.action)
        return True

    @messages.handler
    def _on_reset(self, _: messages.ResetEvent) -> None:
        self._player.stop()

    @messages.handler
    def _on_pre_step(self, event: messages.PreStepEvent) -> None:
        self._player.update(event.data)


class StudioApp(app.App):
    """Studio with one small panel, natural scrolling and a useful Reset.

    Studio has no settings for these, so this overrides parts of app.App. Check
    it when upgrading MuJoCo; pyproject.toml pins the version for that reason.
    """

    @messages.handler
    def _start_dark(self, _: app.InitEvent) -> None:
        # Studio reopens with the last used theme. Always start dark instead; the
        # View menu still switches it while the window is open.
        self.viewer.dispatch(plugin.ThemeEvent(theme=ux.GuiTheme.DARK))

    def handle_mouse_events(self) -> None:
        """Scroll forward to zoom in and back to zoom out; Studio does the opposite."""
        camera = self.viewer.camera
        before = camera.distance
        super().handle_mouse_events()
        # Only zooming changes the distance; rotating and panning do not.
        if imgui.GetIO().MouseWheel and camera.distance > 0:
            camera.distance = before * before / camera.distance

    def reset_physics(self) -> None:
        """Go back to the ready pose; Studio would straighten the arms instead."""
        self.ux_state.key_idx = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "ready"
        )
        super().reset_physics()

    def build_gui(self) -> None:
        """Draw everything around the 3D view. Replaces app.App.build_gui."""
        ux.setup_theme(self.theme)
        self.viewer.show_status_bar = True
        self._workspace_rect = ux.configure_docking_layout(
            show_toolbar=False,
            status_bar_height=self._status_bar_bottom_inset() or ux.status_bar_height(),
        )

        with self._send_if_changes():
            self._menu_bar()
            if self.config.show_view_gizmo:
                ux.view_gizmo_gui(
                    self.model,
                    self.data,
                    self.viewer.camera,
                    self.ux_state,
                    self._workspace_rect,
                )
            if self.config.show_options:
                self._panel()
            self._forward_single_step()
            if self.config.show_console:
                self._console()
            self._status_bar()
        self.viewer.camera_index = self.ux_state.camera_index

    def _menu_bar(self) -> None:
        if not imgui.BeginMainMenuBar():
            return
        if imgui.BeginMenu("File"):
            if imgui.MenuItem("Quit"):
                self.close()
            imgui.EndMenu()
        if imgui.BeginMenu("View"):
            config = self.config
            if imgui.MenuItem("Panel", "Tab", config.show_options):
                config.show_options = not config.show_options
            imgui.Separator()
            changed, theme = ux.theme_menu_gui(self.theme)
            if changed:
                self.viewer.dispatch(plugin.ThemeEvent(theme=theme))
            imgui.EndMenu()
        imgui.EndMainMenuBar()

    def _panel(self) -> None:
        _, self.config.show_options = imgui.Begin("Options", self.config.show_options)
        if imgui.TreeNodeEx("Simulation", OPEN_SECTION):
            self._simulation_section()
            imgui.TreePop()
        for arm, name in (("a", "Left arm"), ("b", "Right arm")):
            if imgui.TreeNodeEx(name, OPEN_SECTION):
                for action in ACTIONS:
                    if imgui.Button(f"{action}##{arm}"):
                        self.step_control_state.set_pause_state(sim.PauseState.UNPAUSED)
                        self.viewer.send_to_sim(ActionEvent(arm, action))
                    if action != ACTIONS[-1]:
                        imgui.SameLine()
                imgui.TreePop()
        if imgui.TreeNodeEx("Joint sliders", SECTION):
            with self.viewer.send_if_changes(
                lambda: messages.StateEvent.from_data(
                    self.model, self.data, int(mujoco.mjtState.mjSTATE_CTRL)
                )
            ):
                ux.controls_gui(self.model, self.data, self.viewer.vis_options)
            imgui.TreePop()
        imgui.End()

    def _simulation_section(self) -> None:
        if imgui.Button("Reset"):
            self.reset_physics()
        imgui.SetItemTooltip("Back to the ready pose, ball in the left cup (Backspace)")
        imgui.SameLine()
        if imgui.Button("Center camera"):
            self.align_camera()
        ux.step_control_gui(self.step_control_state, self.ux_state)
        if imgui.Button("Step back"):
            self._step(-1)
        imgui.SetItemTooltip("Pause and go back one physics step (0.002 s)")
        imgui.SameLine()
        if imgui.Button("Step forward"):
            self._step(1)
        imgui.SetItemTooltip("Pause and go forward one physics step (0.002 s)")
        ux.timeline_scrubber_gui(
            self.model, self.data, self.step_control_state, self.ux_state
        )

    def _step(self, direction: int) -> None:
        """Pause, then move one recorded state back or forward.

        History index 0 is the newest state and older ones are negative.
        Stepping forward from the newest state simulates one more step.
        """
        self.step_control_state.set_pause_state(sim.PauseState.NORMAL_PAUSED)
        index = self.ux_state.history_index + direction
        if index > 0:
            self.step_control_state.request_single_step()
        elif index > -self.ux_state.history_size:
            self.ux_state.history_index = index

    def _console(self) -> None:
        _, self.config.show_console = imgui.Begin("Console", self.config.show_console)
        ux.console_gui()
        imgui.End()

    def _status_bar(self) -> None:
        """Counts errors and warnings; clicking them opens the console."""
        window = self.viewer.status_bar_window
        if ux.begin_status_bar_window(ux.StatusBarAlignment.RIGHT, window):
            self.config.show_console = ux.console_status_gui(self.config.show_console)
            ux.end_status_bar_window()


def open_viewer(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Show the simulation in a window and run it until the window is closed."""
    config = ViewerConfig(
        title="Throw and catch", width=1280, height=800, gfx=GRAPHICS_MODE
    )
    launch_native.run(
        config, model=model, data=data, plugins=[StudioApp(), ActionPlugin(), *app.SIM_PLUGINS]
    )
