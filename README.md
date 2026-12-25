# Ancilla

Two simulated Panda arms organize a table from plain-English instructions. A language model picks
which object goes to which named spot. Ordinary code moves the arms.

**Status:** step 1 of 8 is done: the scene is built and both arms can reach the places they need to.
The arms don't pick anything up yet, and there is no agent yet.

## Set up

Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in this folder.

## Run

    uv run python scripts/view_scene.py            # live 3D window; drag to turn, scroll to zoom
    uv run python scripts/view_scene.py --seed 3   # a different random start
    uv run python scripts/view_scene.py --save     # pictures into outputs/
    uv run python scripts/draw_layout.py           # picture with every spot labelled
    uv run python scripts/check_reach.py           # step 1: what each arm can reach (about a minute)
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

## Choices, and why

- **Arms bolted to the table.** Floor stands would have to sit outside the table's edge. Bolting the
  arms on lets the table be wide enough for shelves while both arms still share the middle.
- **Low shelf is reached from the front, everything else from above.** It is the tightest reach.
- **Objects never start within 30 cm of an arm's base.** An arm can't fold up enough to reach there.
- **The textbook starts standing on its long edge.** Lying flat, the fingers couldn't get under it.
- **Hollow objects are rings of small boxes in the physics.** MuJoCo fills in the hollow of a mesh,
  so a mesh bowl would behave like a solid lump.
- **"Half full" is a fact about the mug, not simulated liquid.** The coffee is only for looks.
- **MuJoCo is held at 3.9.0.** robosuite 1.5.2 crashes on 3.10 and later.

## Known limits

- Reach is worked out from geometry: the hand gets within 1 mm in the maths, along a 12 cm straight
  way in. Driving the simulated motors there accurately is step 2.
- Reach is checked with an empty hand, an empty table and the other arm resting. Carrying a tall
  object into the low shelf will be tighter.
- robosuite officially supports macOS and Linux. This runs on Windows 10 with an AMD GPU. One early
  run saved an all-black picture, never repeated and not explained. The scripts stop if it happens.
