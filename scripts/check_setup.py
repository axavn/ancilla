"""Check that this computer can run the project.

uv run python scripts/check_setup.py arms     two Panda arms move; saves a picture and a video
uv run python scripts/check_setup.py window   opens the live 3D window for a few seconds
uv run python scripts/check_setup.py agent    asks Claude one question through your Claude plan
"""

import sys
import time
from pathlib import Path

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def check_arms() -> None:
    import imageio.v2 as imageio

    from ancilla.arms import Arms
    from ancilla.scene import TableScene

    env = TableScene(seed=0)
    arms = Arms(env)
    arms.tick()  # the first steps are slower, so keep them out of the timing

    ticks, tick_seconds = 100, 0.0
    for _ in range(ticks):
        t = time.perf_counter()
        arms.tick()
        tick_seconds += time.perf_counter() - t
    print(f"simulation ran at {ticks * 0.02 / tick_seconds:.1f}x real time (physics only)")

    frames = []
    film = lambda: frames.append(env.picture("user", 640, 480))
    for arm, spot in (("left", "back_left"), ("right", "back_right")):
        result = arms.go_to(arm, spot, film)
        print(f"{arm} arm: {result.reason}")
        assert result.ok, "an arm did not get where it was sent"

    OUTPUTS.mkdir(exist_ok=True)
    imageio.imwrite(OUTPUTS / "arms.png", frames[-1])
    imageio.mimwrite(OUTPUTS / "arms.mp4", frames, fps=50)
    assert frames[-1].std() > 5, "the rendered picture is blank"
    print("ARMS OK")


def check_window() -> None:
    import mujoco.viewer

    from ancilla.arms import Arms
    from ancilla.scene import TableScene, hide_collision_shapes

    env = TableScene(seed=0)
    arms = Arms(env)
    with mujoco.viewer.launch_passive(*env.mj) as viewer:
        hide_collision_shapes(viewer.opt)
        end, frames = time.time() + 4, 0
        while viewer.is_running() and time.time() < end:
            arms.tick()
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
