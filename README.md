# Ancilla

Two simulated robot arms tidy a messy desk from plain-English instructions: Claude decides where things go, and ordinary code
plans, checks and retries every move.

![Two robot arms clear a desk, set out a linear algebra book, turn on the lamp and plug in a charger](docs/demo.gif)

*"I have a linear algebra exam tomorrow. Clear this up, turn on the lamp and plug in my charger."*<br>
Shown 20 times faster, with the planning pauses left out. [Download the full film](https://github.com/axavn/ancilla/raw/main/docs/demo.mp4) (1 min 48 s, 4 MB), which also shows a first try that fails.

| Before | After |
|---|---|
| ![The messy desk](docs/before.jpg) | ![The tidy desk, with the lamp on](docs/after.jpg) |

**This is a simulation.** There is no real robot and no camera, and no robot learning was used. The desk in the film was set out by hand, and the
run was picked from four: two finished everything, and two left books out.

## How it works

1. **Claude looks.** It gets a list in words: what is on the desk, a fact about each thing ("an empty drink can"), and where it is.
2. **Claude decides.** It answers with moves such as `can -> trash_bin`. It never controls a joint.
3. **Code plans.** Which arm, where to grip (worked out from the shape), which way the thing should face, and the shortest clear path.
4. **The arms move, and check.** They see everything a few millimetres wrong on purpose, as a real camera would. If something fails, they look again and retry.
5. **Claude hears how it went,** with a reason such as "can't get to the phone because of the bowl". Then it moves the bowl first, or asks.

The [walkthrough](docs/walkthrough.md) explains this properly, with the results and the hard questions.

## What the arms can do

- Put 45 kinds of things where they are needed, facing the right way
- Work at the same time without touching, and hand over a fork or a pen in mid-air
- Lift a flat book with both arms, stack books, and stand them in a row
- Carry an open laptop together, and hold a bowl or a plate by its rim
- Press the button of the lamp, plug in a charger, and measure something with a tape measure
- Stop at once when told to, without dropping anything

## Results

On random desks that nothing was adjusted on, judged by the real positions in the simulator:

| What | Result |
|---|---|
| Final test: five instructions kept hidden until the end, twice each | 10 of 10 |
| Final test: nine planned instructions, twice each | 16 of 18 |
| One thing moved on a messy desk, at the first try | 27 of 30 |
| The same, within three tries | 30 of 30 |
| Forks, spoons, knives and pens, one at a time | 46 of 46 |
| Handed over in mid-air | 42 of 43 |
| Charger plugged in | 12 of 12 |

These are small numbers. Moves that the arms refused before touching anything aren't counted in the last five rows: 10, 10, 2, 5 and 0.
Both misses in the final test were "Put my stuff away", where the agent should have asked what was meant.
[Measurements and known limits](docs/measurements.md) has everything, misses included.

## Try it

You need [uv](https://docs.astral.sh/uv/). It was made and tested on Windows 10 only.

```sh
git clone https://github.com/axavn/ancilla.git
cd ancilla
uv sync
uv run python scripts/get_robot.py      # downloads the arm, 34 MB, from MuJoCo Menagerie
uv run python scripts/view_scene.py     # look around the desk in 3D
```

The agent also needs a Claude plan. Sign in with `claude auth login`, and leave `ANTHROPIC_API_KEY` unset: the agent refuses to start with it, because
that key would be billed instead.

```sh
uv run python scripts/ask.py                            # type what you need; Enter stops the arms
uv run python scripts/ask.py --save "I need to study"   # saves a video into outputs/
uv run python scripts/ask.py --fake "I need to study"   # only shows what the agent decides
```

A full desk takes several minutes, because the simulation stands still while an arm plans.

## Find your way around

| Where | What |
|---|---|
| `src/ancilla/` | The agent, the planner, the arms and the scene. [Design](docs/design.md) says what each file does, and why |
| `scripts/` | The demo, the film, and a check for every skill. [Development](docs/development.md) lists them |
| `tests/` | 447 tests |
| [docs/walkthrough.md](docs/walkthrough.md) | How it works, and what it can't do |
| [docs/measurements.md](docs/measurements.md) | Every measurement and known limit |
| [docs/handoff.md](docs/handoff.md) | The working log: plan, decisions and mistakes |

## Credits

- **Simulation:** [MuJoCo](https://mujoco.org), with the Franka Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0)
- **Agent:** Claude, through the Claude Agent SDK
- **Film:** drawn in [Blender](https://www.blender.org) from the recorded motion
- **3D models in the film and pictures:** Google Scanned Objects by Google Research (CC BY 4.0), calculator by
  [Niilo Poutanen](https://sketchfab.com/3d-models/22ac8280c1434e5f8b41e2fdec45abd6) (CC BY 4.0), cutlery by
  [Okayest](https://sketchfab.com/3d-models/8f59435c14c74e9dbe82a4c488882df9) (CC BY 4.0), and others from [Poly Haven](https://polyhaven.com) (CC0).
  They were resized to fit the simulated things.
