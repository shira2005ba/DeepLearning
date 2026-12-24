"""Example motions for trying out the scene: throw the ball up, wave, pour it out.

These are scripted, not learned. Each motion is a list of joint angles over time
that starts and ends in the ready pose.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from throw_catch.scene import NUM_JOINTS, READY_QPOS, ball_in_cup, put_ball_in_cup

# The arm's position controllers trail a moving target by this many seconds
# (their damping divided by their stiffness), so targets are sent this far ahead.
CONTROLLER_LAG = 0.1

# How fast an arm moves to the ready pose before a motion, in radians per second.
APPROACH_SPEED = 1.0
SETTLE_TIME = 0.4

ACTIONS = ("Throw up", "Wave", "Pour out")


@dataclass(frozen=True)
class Motion:
    times: np.ndarray  # seconds, increasing from 0
    qpos: np.ndarray  # one row of joint angles per time
    needs_ball: bool = False

    def target(self, time: float) -> np.ndarray:
        return np.array([np.interp(time, self.times, joint) for joint in self.qpos.T])


def curve(points: list[tuple[float, float, float]], times: np.ndarray) -> np.ndarray:
    """A smooth curve through (time, value, speed) points."""
    t, value, speed = np.array(points).T
    i = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 2)
    span = t[i + 1] - t[i]
    s = (times - t[i]) / span
    return (
        (1 + 2 * s) * (1 - s) ** 2 * value[i]
        + s * (1 - s) ** 2 * span * speed[i]
        + s**2 * (3 - 2 * s) * value[i + 1]
        + s**2 * (s - 1) * span * speed[i + 1]
    )


def joint_motion(changes: dict[int, list[tuple[float, float]]], **kwargs) -> Motion:
    """Move single joints through (time, angle away from ready) points, stopping at each."""
    duration = max(points[-1][0] for points in changes.values())
    times = np.arange(0, duration + 0.01, 0.01)
    qpos = np.tile(READY_QPOS, (len(times), 1))
    for joint, points in changes.items():
        qpos[:, joint - 1] += curve([(t, angle, 0.0) for t, angle in points], times)
    return Motion(times, qpos, **kwargs)


def lift_motion(
    model: mujoco.MjModel,
    heights: list[tuple[float, float, float]],
    reaches: list[tuple[float, float, float]],
    **kwargs,
) -> Motion:
    """Move an upright cup through (time, distance, speed) points.

    Heights are upwards and reaches away from the arm's base, both in metres
    from the ready pose.
    """
    times = np.arange(0, heights[-1][0] + 0.01, 0.01)
    data = mujoco.MjData(model)
    site = model.site("a_cup_center").id
    joints = [model.joint(f"a_joint{i + 1}") for i in range(NUM_JOINTS)]
    qpos_index = [joint.qposadr[0] for joint in joints]
    dof_index = [joints[i].dofadr[0] for i in (1, 3, 5)]
    jacobian = np.zeros((3, model.nv))

    def cup_position(q):
        data.qpos[qpos_index] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        return data.site_xpos[site].copy()

    q = READY_QPOS.copy()
    ready = cup_position(q)
    forward = data.body("a_link0").xmat.reshape(3, 3)[:, 0].copy()
    up = np.array([0.0, 0.0, 1.0])
    rows = []
    for height, reach in zip(curve(heights, times), curve(reaches, times)):
        # Shoulder (2) and elbow (4) place the cup; wrist (6) = 2 - 4 + constant
        # keeps it upright. Newton's method finds the angles.
        for _ in range(8):
            error = ready + height * up + reach * forward - cup_position(q)
            mujoco.mj_jacSite(model, data, jacobian, None, site)
            j2, j4, j6 = (jacobian[:, i] for i in dof_index)
            system = np.array([[axis @ (j2 + j6), axis @ (j4 - j6)] for axis in (forward, up)])
            d2, d4 = np.linalg.solve(system, [forward @ error, up @ error])
            q[[1, 3, 5]] += [d2, d4, d2 - d4]
        rows.append(q.copy())
    return Motion(times, np.array(rows), **kwargs)


def throw_up_motion(model: mujoco.MjModel) -> Motion:
    """Throw the ball about 20 to 30 cm up and catch it again.

    The cup is pulled in towards the base, where the arm has more room to move
    up, then accelerates and brakes hard so that the ball flies on without it.
    The numbers come from a search for a throw that is caught wherever the ball
    lies in the cup. The speed is a target that the arm does not fully reach.
    """
    release, stop, wait, end = 1.09, 1.14, 1.64, 2.04
    return lift_motion(
        model,
        heights=[
            (0, 0, 0),
            (0.7, -0.12, 0),
            (release, 0.2, 4.55),
            (stop, 0.291, 0),
            (wait, 0.241, 0),
            (end, 0, 0),
            (end + 0.5, 0, 0),
        ],
        reaches=[(0, 0, 0), (0.6, -0.44, 0), (end, -0.44, 0), (end + 0.5, 0, 0)],
        needs_ball=True,
    )


def wave_motion() -> Motion:
    """Swing the arm from side to side with the cup upright, so a ball stays in."""
    return joint_motion({1: [(0, 0), (0.6, 0.35), (1.6, -0.35), (2.6, 0.35), (3.2, 0)]})


def pour_out_motion() -> Motion:
    """Turn the cup over so that the ball falls out."""
    return joint_motion({7: [(0, 0), (1.0, -2.2), (1.6, -2.2), (2.6, 0)]}, needs_ball=True)


@dataclass
class _Running:
    motion: Motion
    start_time: float
    start_target: np.ndarray
    approach: float  # seconds spent moving to the ready pose first
    begun: bool = False


class ActionPlayer:
    """Plays the motions by setting the arms' joint targets as the simulation runs."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self._model = model
        self._motions = {
            "Throw up": throw_up_motion(model),
            "Wave": wave_motion(),
            "Pour out": pour_out_motion(),
        }
        self._actuators = {
            arm: [model.actuator(f"{arm}_actuator{i + 1}").id for i in range(NUM_JOINTS)]
            for arm in ("a", "b")
        }
        self._running: dict[str, _Running] = {}

    def start(self, data: mujoco.MjData, arm: str, action: str) -> None:
        """Start an action, replacing whatever that arm is doing."""
        target = data.ctrl[self._actuators[arm]].copy()
        distance = np.abs(target - READY_QPOS).max()
        approach = distance / APPROACH_SPEED + SETTLE_TIME if distance > 1e-3 else 0.0
        self._running[arm] = _Running(self._motions[action], data.time, target, approach)

    def stop(self) -> None:
        self._running.clear()

    def is_running(self, arm: str) -> bool:
        return arm in self._running

    def update(self, data: mujoco.MjData) -> None:
        """Set the joint targets for the current time. Call before each step."""
        for arm, run in list(self._running.items()):
            elapsed = data.time - run.start_time
            if elapsed < 0:  # the simulation was reset or stepped back
                del self._running[arm]
                continue
            time = elapsed - run.approach
            if time < 0:
                moving = max(run.approach - SETTLE_TIME, 1e-6)
                part = min(elapsed / moving, 1.0)
                target = run.start_target + part * (READY_QPOS - run.start_target)
            else:
                if not run.begun:
                    run.begun = True
                    if run.motion.needs_ball and not ball_in_cup(self._model, data, arm):
                        put_ball_in_cup(self._model, data, arm)
                target = run.motion.target(time + CONTROLLER_LAG)
                if time > run.motion.times[-1]:
                    del self._running[arm]
            data.ctrl[self._actuators[arm]] = target
