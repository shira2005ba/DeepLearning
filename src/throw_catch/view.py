"""Open the scene in MuJoCo Studio, or save a picture of it."""

import argparse
from pathlib import Path

import mujoco

from throw_catch.scene import build_model, reset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot",
        type=Path,
        metavar="FILE",
        help="render one picture to FILE without opening a window",
    )
    args = parser.parse_args()

    model = build_model()
    data = mujoco.MjData(model)
    reset(model, data)

    if args.snapshot:
        save_snapshot(model, data, args.snapshot)
        print(f"Saved {args.snapshot}")
    else:
        from throw_catch.studio import open_viewer

        open_viewer(model, data)


def save_snapshot(model: mujoco.MjModel, data: mujoco.MjData, path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=720, width=1280) as renderer:
        renderer.update_scene(data, camera="overview")
        Image.fromarray(renderer.render()).save(path)


if __name__ == "__main__":
    main()
