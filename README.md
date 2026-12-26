# Ancilla

Two simulated Panda arms organize a table from plain-English instructions. A language model picks
which object goes to which named spot. Ordinary code moves the arms.

**Status:** steps 1 to 3 of 8 are done. The arms take turns to pick up the can, mug,
textbook or pill bottle and put it on any spot, passing it across if they have to, and check that it worked. The bowl can't be picked up
yet, and there is no agent yet.

The plan, decisions and next steps are in [HANDOFF.md](HANDOFF.md).

## Set up

Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in this folder.

## Run

    uv run python scripts/view_scene.py            # live 3D window; drag to turn, scroll to zoom
    uv run python scripts/view_scene.py --seed 3   # a different random start
    uv run python scripts/view_scene.py --save     # pictures into outputs/
    uv run python scripts/draw_layout.py           # picture with every spot labelled
    uv run python scripts/check_reach.py           # step 1: what each arm can reach (about a minute)
    uv run python scripts/drive.py                 # live: type "mug dish_tub", press space to stop
    uv run python scripts/drive.py --save          # a video of four objects being moved, into outputs/
    uv run python scripts/check_moves.py           # step 2: arrival error and stopping distance (30 s)
    uv run python scripts/check_pick.py            # step 3: 92 random pick and place tries (a minute)
    uv run python scripts/check_pick.py --pass    # step 3: objects that have to be passed across (80 s)
    uv run python scripts/check_containers.py     # step 3: several things in the tub and the bin (a minute)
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
- **Tub and bin side by side at the back,** which keeps the middle of the table clear. Each belongs
  to the arm beside it: with the hand pointing straight down and high enough to clear the rim, the far arm
  runs out of stretch 4 cm further back than x = -0.10, and they stand at -0.30.
- **The tub is filled by quarters.** Something standing in its middle would leave no room beside it, so
  each object goes into the emptiest quarter. The far arm can just reach the nearest one with some objects,
  which saves passing them across.
- **Things are passed across the middle.** If an object starts on the wrong side, one arm sets it down in a
  spot kept clear for this, steps back, and the other picks it up. `Mover.put(thing, spot)` works out who
  does what, so the agent only ever chooses an object and a spot.
- **No shelves.** Reaching into a low shelf was by far the tightest move. Things are put away in a flat
  row at the back instead, so every spot is reached from straight above.
- **Objects never start within 30 cm of an arm's base.** An arm can't fold up enough to reach there.
- **The textbook starts standing on its long edge.** Lying flat, the fingers couldn't get under it.
- **Hollow objects are rings of small boxes in the physics.** MuJoCo fills in the hollow of a mesh,
  so a mesh bowl would behave like a solid lump.
- **"Half full" is a fact about the mug, not simulated liquid.** The coffee is only for looks.
- **Lift, cross, come down.** The hand crosses the table about 30 cm up; the tallest object is 17 cm.
  Before the arm sets off, the crossing is checked for bumps every 2 degrees, with 2 cm to spare.
- **Everything is held near its top.** The palm is only 2.6 cm above the grip point, so a lower grip would
  hit the object. Held above its middle, it also hangs steadily.
- **Each object says which way it can be gripped,** and that turns with the object. The can and the pill
  bottle work from any side. The mug is gripped away from its handle, and the textbook across its thickness.
- **A grip has to work at both ends.** How an object is held decides how it can be put down, so before
  moving, the planner pretends the object is already in the hand and looks for a way down to the spot.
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

- Step 2 was measured with empty hands, an empty table and one arm moving at a time: 72 of 72 moves
  arrived, at worst 0.14 mm off. The motors know the simulated arm's exact weight, which a real arm never
  would, so a real one would be less accurate.
- Stop is not literally instant. In 88 random stops the hand needed at most 0.42 s and 2.3 cm to come
  to rest (typically 0.22 s and 0.4 cm).
- Step 3 was measured from 428 random starts: 276 with one arm (`--tries 3`) and 152 where the object had to
  be passed across (`--pass --tries 2`). Whenever the spot was free the move worked: 394 of 394. The other
  34 were refused before anything moved, because another object stood on the spot or right beside it.
  Nothing was dropped or bumped, and the arm's own verdict was never wrong. The worst landing was 5.0 mm
  from the spot, because objects creep in the fingers while carried.
  After the tub was split into quarters, a shorter repeat of 168 tries gave the same picture: 153 of 153.
- Those tries move one object each. Filling a container was tested apart, with `check_containers.py --tries 3`.
  The tub took the mug, pill bottle and can 18 of 18 times, all still standing. The bin took all three only
  3 of 18 times, and otherwise truthfully said there was no room left for the third.
- The arms get object positions straight from the simulator. There is no camera or vision.
- Objects must be standing. One that has fallen over is reported, not picked up.
- A failed move is explained but not retried. Retrying comes in steps 4 and 5.
- robosuite officially supports macOS and Linux. This runs on Windows 10 with an AMD GPU. One early
  run saved an all-black picture, never repeated and not explained. The scripts stop if it happens.
