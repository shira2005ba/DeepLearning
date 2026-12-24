import mujoco
import numpy as np
import pytest

from throw_catch.actions import ACTIONS, ActionPlayer
from throw_catch.scene import (
    ARMS,
    NUM_JOINTS,
    READY_QPOS,
    BasePose,
    SceneConfig,
    ball_in_cup,
    build_model,
    reset,
)


@pytest.fixture(scope="module")
def model():
    return build_model()


def play(model, data, player, arm, update_every=1):
    """Run until the action ends, plus one second. Returns the ball's height above the cup."""
    highest, step, end = -1.0, 0, None
    while end is None or data.time < end:
        if step % update_every == 0:
            player.update(data)
            if end is None and not player.is_running(arm):
                end = data.time + 1.0
        mujoco.mj_step(model, data)
        height = data.body("ball").xpos[2] - data.site(f"{arm}_cup_center").xpos[2]
        highest = max(highest, height)
        step += 1
    assert not any(w.number for w in data.warning)
    return highest


def arm_ctrl(data, arm):
    return np.array([data.actuator(f"{arm}_actuator{i + 1}").ctrl[0] for i in range(NUM_JOINTS)])


@pytest.fixture
def data(model):
    data = mujoco.MjData(model)
    reset(model, data)
    return data


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("update_every", [1, 2, 5])  # the window sometimes skips steps
def test_throw_up_leaves_the_cup_and_is_caught(model, data, arm, update_every):
    player = ActionPlayer(model)
    for _ in range(4):  # the ball lands somewhere else in the cup each time
        player.start(data, arm, "Throw up")
        assert play(model, data, player, arm, update_every) > 0.15
        assert ball_in_cup(model, data, arm)


@pytest.mark.parametrize(("action", "keeps_ball"), [("Wave", True), ("Pour out", False)])
def test_wave_keeps_the_ball_and_pour_out_drops_it(model, data, action, keeps_ball):
    player = ActionPlayer(model)
    player.start(data, "a", action)
    play(model, data, player, "a")
    assert ball_in_cup(model, data, "a") == keeps_ball


@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("arm", ARMS)
def test_actions_stay_within_limits_and_end_ready(model, data, arm, action):
    data.actuator(f"{arm}_actuator1").ctrl = 0.8  # start away from the ready pose
    player = ActionPlayer(model)
    for i, angles in enumerate(player._motions[action].qpos.T):
        low, high = model.joint(f"{arm}_joint{i + 1}").range
        assert low < angles.min() and angles.max() < high
    player.start(data, arm, action)
    play(model, data, player, arm)
    np.testing.assert_allclose(arm_ctrl(data, arm), READY_QPOS, atol=1e-6)


def test_both_arms_can_act_at_once(model, data):
    player = ActionPlayer(model)
    player.start(data, "a", "Throw up")
    player.start(data, "b", "Wave")
    play(model, data, player, "b")
    assert ball_in_cup(model, data, "a")


def test_reset_cancels_an_action(model, data):
    player = ActionPlayer(model)
    for _ in range(100):
        mujoco.mj_step(model, data)
    player.start(data, "a", "Wave")
    reset(model, data)
    player.update(data)
    assert not player.is_running("a")
    np.testing.assert_allclose(arm_ctrl(data, "a"), READY_QPOS)


def test_throw_works_with_other_base_poses():
    model = build_model(SceneConfig(base_a=BasePose(-0.9, 0.2, 0.5)))
    data = mujoco.MjData(model)
    reset(model, data)
    player = ActionPlayer(model)
    player.start(data, "a", "Throw up")
    assert play(model, data, player, "a") > 0.15
    assert ball_in_cup(model, data, "a")
