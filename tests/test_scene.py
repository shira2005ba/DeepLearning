import mujoco
import numpy as np
import pytest

from throw_catch.scene import ARMS, NUM_JOINTS, READY_QPOS, BasePose, SceneConfig, build_model, reset


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture
def data(model):
    data = mujoco.MjData(model)
    reset(model, data)
    return data


def step(model, data, seconds):
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    assert not any(w.number for w in data.warning), "MuJoCo reported a physics warning"


def arm_qpos(data, arm):
    return np.array([data.joint(f"{arm}_joint{i + 1}").qpos[0] for i in range(NUM_JOINTS)])


def touching(model, data):
    """Names of the bodies in contact, as a set of pairs."""
    return {
        frozenset(model.body(model.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
        for c in data.contact
    }


def test_has_two_arms_and_a_free_ball(model):
    assert model.nu == 2 * NUM_JOINTS
    assert model.nq == 2 * NUM_JOINTS + 7  # a free joint has 3 position + 4 rotation values
    assert model.joint("ball_free").type == mujoco.mjtJoint.mjJNT_FREE


def test_ready_pose_is_inside_the_joint_limits(model):
    for arm in ARMS:
        for i, q in enumerate(READY_QPOS):
            low, high = model.joint(f"{arm}_joint{i + 1}").range
            assert low < q < high


def test_cups_open_upwards_and_face_each_other(data):
    a, b = (data.site(f"{arm}_cup_center") for arm in ARMS)
    for cup in (a, b):
        np.testing.assert_allclose(cup.xmat.reshape(3, 3)[:, 2], [0, 0, 1], atol=1e-6)
    assert -1 < a.xpos[0] < 0 < b.xpos[0] < 1
    np.testing.assert_allclose(a.xpos * [-1, -1, 1], b.xpos, atol=1e-6)


def test_ready_pose_only_touches_ball_and_cup(model, data):
    assert touching(model, data) <= {frozenset({"ball", "a_cup"})}


def test_arms_hold_still_and_ball_stays_in_cup(model, data):
    step(model, data, 3.0)
    for arm in ARMS:
        np.testing.assert_allclose(arm_qpos(data, arm), READY_QPOS, atol=0.02)
    offset = data.body("ball").xpos - data.site("a_cup_center").xpos
    assert np.linalg.norm(offset[:2]) < SceneConfig().cup_radius
    assert touching(model, data) == {frozenset({"ball", "a_cup"})}


def test_ball_dropped_into_cup_b_is_caught(model, data):
    cup = data.site("b_cup_center").xpos.copy()
    data.joint("ball_free").qpos[:3] = cup + [0, 0, 0.4]
    step(model, data, 3.0)
    assert frozenset({"ball", "b_cup"}) in touching(model, data)
    assert np.linalg.norm(data.body("ball").xpos - data.site("b_cup_center").xpos) < 0.08


def test_ball_in_flight_follows_a_parabola(model, data):
    start, velocity, seconds = np.array([0, 0, 1.0]), np.array([0.5, 0, 2.0]), 0.4
    data.joint("ball_free").qpos[:3] = start
    data.joint("ball_free").qvel[:3] = velocity
    step(model, data, seconds)
    expected = start + velocity * seconds + 0.5 * model.opt.gravity * seconds**2
    np.testing.assert_allclose(data.body("ball").xpos, expected, atol=0.005)


@pytest.mark.parametrize("arm", ARMS)
def test_commands_move_only_the_commanded_arm(model, data, arm):
    other = "b" if arm == "a" else "a"
    data.actuator(f"{arm}_actuator1").ctrl = 0.5
    step(model, data, 2.0)
    assert arm_qpos(data, arm)[0] == pytest.approx(0.5, abs=0.02)
    assert arm_qpos(data, other)[0] == pytest.approx(0.0, abs=0.02)


def test_base_poses_are_configurable():
    model = build_model(SceneConfig(base_a=BasePose(-0.8, 0.3, 0.4)))
    data = mujoco.MjData(model)
    reset(model, data)
    np.testing.assert_allclose(data.body("a_link0").xpos, [-0.8, 0.3, 0])
    step(model, data, 1.0)
    assert touching(model, data) == {frozenset({"ball", "a_cup"})}
