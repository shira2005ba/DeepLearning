# Guide for coding agents

Two simulated Franka Panda arms, each holding a cup, learn to throw a ball to each
other and catch it, using multi-agent reinforcement learning (MAPPO) in MuJoCo.
This is a student team's final project. Setup, usage and the file layout are in
[README.md](README.md); this file holds what you need to change the code safely.

## Keep this file current

You are expected to maintain this file. In the same commit as your change:

- Update anything here or in `README.md` that your change made untrue.
- Update **Status** when a milestone starts or finishes.
- Add a decision, a convention, or a problem that cost real time and that the code
  does not make obvious. Say why, not only what.
- Remove what no longer applies. Keep it short: no change log (Git has that), no
  session notes, and nothing already clear from the code or the README.

`CLAUDE.md` only imports this file, so edit this one.

## Status

| Milestone | State |
| --- | --- |
| M1.1 MuJoCo scene: two arms, cups, ball | Done |
| M1.2 PettingZoo and Gymnasium wrappers | Not started |
| M1.3 Random starts and reach limits | Not started |
| M1.4 Environment tests | Not started |

Later milestones: single-arm training with Stable-Baselines3 (M2), MAPPO with
BenchMARL and TorchRL (M3), rallies (M4), vision (M5), evaluation (M6), demo (M7).
Different team members own different milestones. Do only the one you were asked for.

## Commands

```
uv sync                                               # install
uv run pytest                                         # all tests, a few seconds
uv run throw-catch-scene --snapshot outputs/scene.png # picture, no window
uv run throw-catch-scene                              # interactive window
```

If `uv` is not found, try `python -m uv`. Before you say a viewer change works, run
the last command: the tests do not open the window.

## Workflow

- Branch from `develop` and open pull requests into `develop`.
- Add packages with `uv add`, and commit `pyproject.toml` together with `uv.lock`.
- Put generated files in `outputs/`, `runs/` or `checkpoints/`; Git ignores them.
- Do not edit `src/throw_catch/assets/`. It is an unmodified copy of the MuJoCo
  Menagerie model; change the arms in `scene.py` through `MjSpec` instead.

## Conventions

- SI units and radians. z is up. Quaternions are w, x, y, z.
- Arm A is on the left at x = -1 facing +x; arm B is on the right facing -x. Names in
  the model start with `a_` or `b_`; the ball is `ball`.
- `ctrl` is a target joint angle, one per joint, tracked by position actuators.
- Look things up by name (`data.joint("a_joint1")`), not by a hard-coded index.
- Start episodes with `scene.reset()`. Plain `mj_resetData` leaves the arms straight,
  outside their joint limits, with the ball in mid-air.

## Things to know

**Scene**
- The ball only rests in the cup; nothing holds it. The release command in the design
  needs a hold-and-release mechanism, which does not exist yet.
- The cup wall is a ring of boxes because MuJoCo collides a mesh as its convex hull,
  which would close the opening.
- Arm bases are fixed when the model is compiled, which takes about 0.3 s.
- The ball and cup sizes and the 2 m between the arms were chosen by us, not given by
  the design document.

**Arm control**
- The arms trail a moving target by about 0.1 s (actuator damping / stiffness).
  `actions.py` sends targets that far ahead.
- In the ready pose the cup can only rise about 15 cm before the arm runs out of
  reach. The scripted throw pulls the cup towards the base first for that reason.
- The numbers in `throw_up_motion` come from a search and are sensitive to timing and
  to where the ball lies in the cup. After changing the ball, cup, arm or timestep,
  rerun the tests and expect to search again.

**Viewer (`studio.py`)**
- It overrides internals of MuJoCo Studio, so MuJoCo is pinned to 4.2. Recheck the
  whole file when upgrading.
- `GRAPHICS_MODE = "opengl_headless"` is deliberate. Studio's default mode crashes in
  4.2.0 with "Target not found". Despite the name it opens a visible window on
  Windows, so do not use it for hidden test runs. It is untested on macOS and Linux.
- The window and the simulation run on separate threads with separate `MjData`. Send
  an event to change the simulation, as `ActionEvent` does.
- The panel is small on purpose. Ask before adding controls.
