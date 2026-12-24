# DeepLearning
DeepLearning- hamiclala lemihal

**Final project: learning to throw and catch between two robot arms.** Two
simulated Franka Panda arms, each holding a cup, learn to pass a ball to each
other with multi-agent reinforcement learning. Everything runs in the
[MuJoCo](https://mujoco.org) physics simulator.

![The simulated scene: two Panda arms holding cups, with the ball in the left cup](docs/scene.png)

**Status:** the MuJoCo scene (milestone M1.1) is done. Next is M1.2, the PettingZoo
and Gymnasium wrappers.

## Set up your computer

You need [Git](https://git-scm.com/downloads) and
[uv](https://docs.astral.sh/uv/), which manages the packages and also downloads
the right Python version (3.12). You do not need a GPU for this milestone, and
there is no separate MuJoCo install.

**1. Install uv** (once per computer), then open a new terminal.

Windows (PowerShell):

```powershell
winget install --id astral-sh.uv -e
```

macOS or Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Get the code.** On Windows, choose a short folder path; very long ones make
Git fail with "Filename too long".

```
git clone https://github.com/shira2005ba/DeepLearning.git
cd DeepLearning
git switch develop
```

**3. Install the packages.** This creates a `.venv` folder with the exact
versions listed in `uv.lock`.

```
uv sync
```

**4. Check that it works.** All tests should pass.

```
uv run pytest
```

## Look at the scene

Open the interactive 3D viewer:

```
uv run throw-catch-scene
```

This opens MuJoCo Studio with only the controls we need. Drag with the left mouse
button to rotate and with the right button to move. Scroll forward to zoom in and
back to zoom out. **Reset** (or Backspace) returns to the ready pose, and Space
pauses.

Each arm has example actions: **Throw up** (throws the ball and catches it),
**Wave** and **Pour out**. Throw up and Pour out first put the ball in that arm's
cup if it is somewhere else. They are scripted, not learned.

Or save a picture without opening a window:

```
uv run throw-catch-scene --snapshot outputs/scene.png
```

## Use the scene from Python

```python
import mujoco
from throw_catch.scene import build_model, reset

model = build_model()
data = mujoco.MjData(model)
reset(model, data)                      # ready pose, ball resting in cup A

data.actuator("a_actuator1").ctrl = 0.5 # target angle for arm A's first joint, in radians
for _ in range(500):                    # 500 steps of 2 ms = 1 second
    mujoco.mj_step(model, data)

print(data.body("ball").xpos)           # ball position (x, y, z) in metres
```

Names start with `a_` or `b_` for the arm they belong to. Sizes, masses and the
arms' base positions are set in `SceneConfig`.

## Project layout

| Path | What it is |
| --- | --- |
| `src/throw_catch/scene.py` | Builds the scene: two arms, two cups, the ball |
| `src/throw_catch/actions.py` | The example actions |
| `src/throw_catch/view.py` | The `throw-catch-scene` command |
| `src/throw_catch/studio.py` | The interactive window |
| `src/throw_catch/assets/` | The Panda robot model |
| `tests/` | Automated tests |
| `pyproject.toml`, `uv.lock` | Dependencies and their exact versions |

## Working on the project

- Branch from `develop` and open a pull request into `develop`.
- Coding agents read [AGENTS.md](AGENTS.md) and keep it up to date.
- Add a package with `uv add <name>`, and commit both `pyproject.toml` and
  `uv.lock`.
- In PyCharm or VS Code, select the Python interpreter inside `.venv`.

## Troubleshooting

- **`uv` is not recognized:** open a new terminal after installing it. If you
  installed it with pip, use `python -m uv` in place of `uv`.
- **`--snapshot` fails on a Linux server without a screen:** set
  `MUJOCO_GL=egl` (with a GPU) or `MUJOCO_GL=osmesa` (without) first.

## Credits

The Panda model comes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/franka_emika_panda)
(commit `0b8773a`), unmodified, under the Apache 2.0 license included next to it.
Only the files used by `panda_nohand.xml` are copied.
