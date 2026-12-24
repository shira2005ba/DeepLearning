"""Milestone M1.1: the MuJoCo scene with two Panda arms, two cups and a ball.

World frame: z is up and the floor is z = 0. With the default config the arms
stand on the x axis, 2 m apart, facing each other: arm A looks along +x and
arm B along -x.

Everything that belongs to an arm is prefixed with "a_" or "b_", for example
"a_joint1", "b_actuator7" or "a_cup_center". The ball is "ball".
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

PANDA_XML = Path(__file__).parent / "assets" / "franka_emika_panda" / "panda_nohand.xml"

ARMS = ("a", "b")
NUM_JOINTS = 7

# Elbow bent, wrist turned so the flange is horizontal and the cup opens upwards.
READY_QPOS = np.array([0.0, 0.0, 0.0, -np.pi / 2, 0.0, np.pi, np.pi / 4])


@dataclass(frozen=True)
class BasePose:
    """Where an arm stands on the floor: x and y in metres, yaw in radians."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class SceneConfig:
    """Scene parameters, in SI units."""

    base_a: BasePose = BasePose(-1.0, 0.0, 0.0)
    base_b: BasePose = BasePose(1.0, 0.0, np.pi)

    ball_radius: float = 0.03
    ball_mass: float = 0.05

    cup_radius: float = 0.07  # inner radius
    cup_depth: float = 0.10
    cup_wall: float = 0.005
    cup_mass: float = 0.15

    timestep: float = 0.002


def build_model(config: SceneConfig = SceneConfig()) -> mujoco.MjModel:
    """Compile the scene. Its "ready" keyframe has the ball resting in cup A."""
    spec = mujoco.MjSpec()
    spec.modelname = "throw_catch"
    spec.option.timestep = config.timestep
    # Attaching a model does not carry over its solver options, so these repeat
    # what the Panda model was tuned with.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.impratio = 10

    _add_surroundings(spec)
    for arm, base in zip(ARMS, (config.base_a, config.base_b)):
        _add_arm(spec, arm, base, config)
    _add_ball(spec, config)
    spec.add_key(name="ready")

    model = spec.compile()
    _fill_ready_keyframe(model)
    return model


def reset(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Put both arms in the ready pose with the ball resting in cup A."""
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    mujoco.mj_forward(model, data)


def put_ball_in_cup(model: mujoco.MjModel, data: mujoco.MjData, arm: str) -> None:
    """Rest the ball, not moving, on the bottom of an arm's cup."""
    cup = data.site(f"{arm}_cup_center")
    up = cup.xmat.reshape(3, 3)[:, 2]
    half_depth = model.geom(f"{arm}_cup_wall0").size[2]
    height = model.geom("ball").size[0] - half_depth
    ball = data.joint("ball_free")
    ball.qpos = [*(cup.xpos + height * up), 1, 0, 0, 0]
    ball.qvel = 0


def ball_in_cup(model: mujoco.MjModel, data: mujoco.MjData, arm: str) -> bool:
    """Whether the ball's center is inside an arm's cup."""
    cup = data.site(f"{arm}_cup_center")
    offset = cup.xmat.reshape(3, 3).T @ (data.body("ball").xpos - cup.xpos)
    radius = np.linalg.norm(model.geom(f"{arm}_cup_wall0").pos[:2])
    half_depth = model.geom(f"{arm}_cup_wall0").size[2]
    return bool(np.linalg.norm(offset[:2]) < radius and abs(offset[2]) < half_depth)


def _add_surroundings(spec: mujoco.MjSpec) -> None:
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.rgba.haze = [0.10, 0.16, 0.34, 1]
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.10, 0.16, 0.34],
        rgb2=[0.02, 0.04, 0.12],
        width=256,
        height=256 * 6,
    )
    spec.add_texture(
        name="grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.12, 0.18, 0.32],
        rgb2=[0.15, 0.22, 0.38],
        width=300,
        height=300,
    )
    textures = [""] * mujoco.mjtTextureRole.mjNTEXROLE
    textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.add_material(name="grid", textures=textures, texrepeat=[2, 2], texuniform=True)

    world = spec.worldbody
    world.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid"
    )
    world.add_light(name="top", pos=[0, -1, 4], dir=[0, 0.25, -1])
    # Looks along +y, so arm A is on the left and arm B on the right.
    world.add_camera(name="overview", pos=[0, -2.3, 2.0], xyaxes=[1, 0, 0, 0, 0.5, 0.85], fovy=45)


def _add_arm(spec: mujoco.MjSpec, arm: str, base: BasePose, config: SceneConfig) -> None:
    panda = mujoco.MjSpec.from_file(str(PANDA_XML))
    # Its "home" keyframe only covers one arm; the scene defines its own.
    for key in list(panda.keys):
        panda.delete(key)
    _add_cup(panda.body("attachment"), config)

    frame = spec.worldbody.add_frame(
        pos=[base.x, base.y, 0], quat=[np.cos(base.yaw / 2), 0, 0, np.sin(base.yaw / 2)]
    )
    frame.attach_body(panda.body("link0"), f"{arm}_", "")


def _add_cup(flange: mujoco.MjsBody, config: SceneConfig) -> None:
    """Mount a cup on the flange, opening at a right angle to the flange axis.

    MuJoCo collides a mesh as its convex hull, which would close the cup's
    opening, so the wall is a ring of thin boxes instead.
    """
    segments = 16
    wall = config.cup_wall
    outer_radius = config.cup_radius + wall
    bracket = 0.03
    green = [0.10, 0.50, 0.42, 0.4]  # see-through, so the ball inside stays visible
    # Share the mass by a rough surface-area split: a third base, the rest wall.
    base_mass = config.cup_mass / 3
    segment_mass = (config.cup_mass - base_mass) / segments

    # The quaternion turns the cup's axis (its local z) onto the flange's -x axis.
    cup = flange.add_body(
        name="cup",
        pos=[config.cup_depth / 2, 0, bracket + outer_radius],
        quat=[np.sqrt(0.5), 0, -np.sqrt(0.5), 0],
    )
    cup.add_geom(
        name="cup_base",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[outer_radius, wall / 2, 0],
        pos=[0, 0, wall / 2],
        mass=base_mass,
        rgba=green,
    )
    centre_radius = config.cup_radius + wall / 2
    half_width = outer_radius * np.tan(np.pi / segments)
    for i in range(segments):
        angle = 2 * np.pi * i / segments
        cup.add_geom(
            name=f"cup_wall{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[wall / 2, half_width, config.cup_depth / 2],
            pos=[
                centre_radius * np.cos(angle),
                centre_radius * np.sin(angle),
                wall + config.cup_depth / 2,
            ],
            quat=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)],
            mass=segment_mass,
            rgba=green,
        )
    flange.add_geom(
        name="cup_bracket",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.02, bracket / 2, 0],
        pos=[0, 0, bracket / 2],
        mass=0.02,
        rgba=[0.2, 0.2, 0.22, 1],
    )
    # The z axis of this site points out of the cup's opening.
    cup.add_site(name="cup_center", pos=[0, 0, wall + config.cup_depth / 2], size=[0.005] * 3)


def _add_ball(spec: mujoco.MjSpec, config: SceneConfig) -> None:
    ball = spec.worldbody.add_body(name="ball", pos=[0, 0, 1])
    ball.add_freejoint(name="ball_free")
    ball.add_geom(
        name="ball",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[config.ball_radius, 0, 0],
        mass=config.ball_mass,
        condim=6,  # adds rolling friction, so the ball settles instead of rolling forever
        friction=[0.8, 0.005, 0.0005],
        rgba=[1.0, 0.45, 0.05, 1],
    )


def _fill_ready_keyframe(model: mujoco.MjModel) -> None:
    data = mujoco.MjData(model)
    for arm in ARMS:
        for i in range(NUM_JOINTS):
            data.joint(f"{arm}_joint{i + 1}").qpos = READY_QPOS[i]
            data.actuator(f"{arm}_actuator{i + 1}").ctrl = READY_QPOS[i]
    mujoco.mj_forward(model, data)

    put_ball_in_cup(model, data, "a")

    key = model.key("ready")
    key.qpos[:] = data.qpos
    key.ctrl[:] = data.ctrl
