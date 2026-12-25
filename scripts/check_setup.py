"""Check that this computer can run the project.

uv run python scripts/check_setup.py arms     two Panda arms move; saves a picture and a video
uv run python scripts/check_setup.py window   opens the live 3D window for a few seconds
uv run python scripts/check_setup.py agent    asks Claude one question through your Claude plan
"""

import sys
import time
from pathlib import Path

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def make_env(offscreen: bool):
    import robosuite as suite

    return suite.make(
        "TwoArmLift",
        robots=["Panda", "Panda"],
        env_configuration="opposed",
        has_renderer=False,
        has_offscreen_renderer=offscreen,
        use_camera_obs=False,
        control_freq=20,
        horizon=1000,
        seed=0,
    )


def check_arms() -> None:
    import imageio.v2 as imageio
    import numpy as np

    env = make_env(offscreen=True)
    obs = env.reset()
    start = [obs[f"robot{i}_eef_pos"].copy() for i in (0, 1)]

    # Each arm takes 7 numbers: move xyz, rotate xyz, gripper. Push both arms straight up.
    assert env.action_dim == 14, f"expected 14 action numbers, got {env.action_dim}"
    action = np.zeros(env.action_dim)
    action[[2, 9]] = 0.5

    env.step(np.zeros(env.action_dim))  # first step compiles code, so keep it out of the timing
    steps, step_seconds, frames = 40, 0.0, []
    for _ in range(steps):
        t = time.perf_counter()
        obs = env.step(action)[0]
        step_seconds += time.perf_counter() - t
        frames.append(env.sim.render(width=640, height=480, camera_name="frontview")[::-1])

    rises = [obs[f"robot{i}_eef_pos"][2] - start[i][2] for i in (0, 1)]
    env.close()

    OUTPUTS.mkdir(exist_ok=True)
    imageio.imwrite(OUTPUTS / "arms.png", frames[-1])
    imageio.mimwrite(OUTPUTS / "arms.mp4", frames, fps=20)

    print(f"hands rose {rises[0] * 100:.1f} cm and {rises[1] * 100:.1f} cm")
    print(f"simulation ran at {steps / 20 / step_seconds:.1f}x real time (physics only)")
    assert min(rises) > 0.05, "an arm did not move up as commanded"
    assert frames[-1].std() > 5, "the rendered picture is blank"
    print("ARMS OK")


def check_window() -> None:
    import mujoco
    import mujoco.viewer

    env = make_env(offscreen=False)
    env.reset()
    model, data = env.sim.model._model, env.sim.data._data
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.geomgroup[0] = 0  # hide the plain shapes used only for collisions
        end, frames = time.time() + 4, 0
        while viewer.is_running() and time.time() < end:
            mujoco.mj_step(model, data)
            viewer.sync()
            frames += 1
    assert frames > 10, "the window closed straight away"
    print(f"WINDOW OK ({frames} updates in about 4 s)")


def check_agent() -> None:
    import asyncio

    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

    async def ask() -> None:
        options = ClaudeAgentOptions(tools=[], max_turns=1, setting_sources=[])
        async for message in query(prompt="Reply with exactly: ready", options=options):
            if isinstance(message, ResultMessage):
                assert not message.is_error, message.result
                print(f"AGENT OK: {message.result!r} in {message.duration_ms / 1000:.1f} s")

    asyncio.run(ask())


if __name__ == "__main__":
    checks = {"arms": check_arms, "window": check_window, "agent": check_agent}
    if len(sys.argv) != 2 or sys.argv[1] not in checks:
        sys.exit(__doc__)
    checks[sys.argv[1]]()
