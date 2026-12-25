# Ancilla

Two simulated Panda arms organize a table from plain-English instructions. A language model picks
which object goes to which named spot. Ordinary code moves the arms.

**Status:** steps 1 to 3 of 8 are done. One arm at a time picks up the can, puts it on any spot it can
reach, and checks for itself that it worked. The other four objects can't be picked up yet, and there is
no agent yet.

The plan, decisions and next steps are in [HANDOFF.md](HANDOFF.md).

## Set up

Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in this folder.

## Run

    uv run python scripts/view_scene.py            # live 3D window; drag to turn, scroll to zoom
    uv run python scripts/view_scene.py --seed 3   # a different random start
    uv run python scripts/view_scene.py --save     # pictures into outputs/
    uv run python scripts/draw_layout.py           # picture with every spot labelled
    uv run python scripts/check_reach.py           # step 1: what each arm can reach (about a minute)
    uv run python scripts/drive.py                 # live: type "can trash_bin", press space to stop
    uv run python scripts/drive.py --crowded       # the same with all five objects on the table
    uv run python scripts/check_moves.py           # step 2: arrival error and stopping distance (30 s)
    uv run python scripts/check_pick.py            # step 3: 112 random pick and place tries (75 s)
    uv run python scripts/check_setup.py agent     # asks Claude one question through your Claude plan
    uv run pytest

The agent check needs a Claude sign-in (`claude auth login`) and uses a little of your plan's usage
limit. Leave `ANTHROPIC_API_KEY` unset, or it bills that key instead of using the plan.

## Where things are

| File | What it holds |
|---|---|
| `src/ancilla/layout.py` | Sizes, positions and the named spots. Plain numbers with no simulator code, so the agent can use it. |
| `src/ancilla/shapes.py` | Helpers that write MuJoCo shapes: a simple one for physics and a nice one for looks |
| `src/ancilla/objects.py` | The mug, textbook, bowl, pill bottle and can |
| `src/ancilla/scene.py` | Puts it all together on top of robosuite, with random starts |
| `src/ancilla/reach.py` | Inverse kinematics: finds joint angles that put a hand somewhere without hitting anything |
| `src/ancilla/paths.py` | Plans the way there: lift, travel across, come straight down |
| `src/ancilla/arms.py` | Drives the motors along the plan, notices when an arm is blocked, and handles Stop |
| `src/ancilla/mover.py` | Picks an object up, puts it down, checks each stage, and explains failures in plain words |

## Choices, and why

- **Arms 1.3 m apart, bolted to the table.** One arm is enough to lift any of these objects, so the
  arms only need to share a strip down the middle, for passing things across. Tested at 1.1 to 1.5 m:
  at 1.4 m the shared strip is less than 20 cm wide.
- **Tub and bin side by side, level with the arms.** Both arms can use both there. Nearer the back
  edge, the far arm can't reach across.
- **No shelves.** Reaching into a low shelf was by far the tightest move. Things are put away in a flat
  row at the back instead, so every spot is reached from straight above.
- **Objects never start within 30 cm of an arm's base.** An arm can't fold up enough to reach there.
- **The textbook starts standing on its long edge.** Lying flat, the fingers couldn't get under it.
- **Hollow objects are rings of small boxes in the physics.** MuJoCo fills in the hollow of a mesh,
  so a mesh bowl would behave like a solid lump.
- **"Half full" is a fact about the mug, not simulated liquid.** The coffee is only for looks.
- **Lift, cross, come down.** The hand crosses the table about 30 cm up; the tallest object is 17 cm.
  Before the arm sets off, the crossing is checked for bumps every 2 degrees, with 2 cm to spare.
- **The can is held near its top.** The palm is only 3 cm above the fingertips, so a lower grip would hit
  the can. Held above its middle, it also hangs steadily.
- **Success is judged by looking, not by assuming.** After each stage the code checks the simulated world:
  did both fingers catch the object, is it still in the hand, is it standing within 2 cm of the spot?
- **Nothing is picked up until the spot is known to be free and reachable.**
- **Stop never opens the fingers,** so whatever is being carried stays held.
- **Arms take turns.** Before one moves an object, the other goes back to rest.
- **Our own motor control, not robosuite's.** It is about 20 lines in `arms.py`, so what the arm does is
  readable, and Stop is checked before every 2 ms physics step.
- **Stop forgets the old plan.** Resuming only allows new commands, so nothing moves unexpectedly.
- **Air drag is off.** MuJoCo guesses a part's size from its weight and inertia, and robosuite's
  placeholder numbers made the 10 gram fingertips look like 2.4 m cubes. The drag stalled the wrists.
- **Each copy of the simulation reserves 64 MB.** robosuite's settings reserve 1.3 GB and use about 2 MB.
- **MuJoCo is held at 3.9.0.** robosuite 1.5.2 crashes on 3.10 and later.

## Known limits

- Step 2 was measured with empty hands, an empty table and one arm moving at a time: 84 of 84 moves
  arrived, at worst 0.14 mm off. The motors know the simulated arm's exact weight, which a real arm never
  would, so a real one would be less accurate.
- Stop is not literally instant. In 69 random stops the hand needed at most 0.40 s and 3.0 cm to come
  to rest (typically 0.22 s and 0.4 cm).
- Step 3 was measured from random starts. With only the can on the table, 56 of 56 tries worked. With the
  other objects around, 49 of 56 did, and the other 7 were refused because the spot was taken. The can
  landed 5 mm from its spot at worst, because it creeps sideways in the fingers while being carried.
- The arms get object positions straight from the simulator. There is no camera or vision.
- The can must be standing. One that has fallen over is reported, not picked up.
- A failed move is explained but not retried. Retrying comes in steps 4 and 5.
- robosuite officially supports macOS and Linux. This runs on Windows 10 with an AMD GPU. One early
  run saved an all-black picture, never repeated and not explained. The scripts stop if it happens.
