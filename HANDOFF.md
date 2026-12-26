# Handoff

Read this first when picking the project up in a new session. It holds what the code and README don't:
the goal, the decisions already made, the plan, and the traps. Update it at the end of every step.

**Last updated:** 2026-12-25, after step 3b.

## The goal

Two simulated Panda arms organize a table from plain-English instructions such as "set this up for
studying" or "clear up after dinner". A language model decides which object goes to which named spot.
Ordinary code moves the arms, checks every step and recovers from failures.

Must be finished before **8 January 2027**, ideally much sooner. The demo runs on this PC.

## Decisions already made (don't reopen these without asking)

- Two Panda arms, not a humanoid. A humanoid is a possible version 2.
- **The language model decides placement from what the user typed.** The expected layouts for "study" and
  "dinner" are only an answer key for grading. The agent must never see them.
- The agent runs on the owner's Claude plan through the Claude Agent SDK, not a paid API key. Leave
  `ANTHROPIC_API_KEY` unset. Plan sign-in is for personal use; giving the app to others needs the API.
- **The bin is only for things being thrown away and the tub only for dishes.** The book never goes in
  either: when it is put away, it stands at the back of the table (owner, 2026-12-25). The spot
  descriptions tell the agent what the bin and tub are for, and `check_pick.py` never tries the book there.
- The table itself is the work area; there is no separate mat.
- No shelves and no raised ledge. Keeping pills away from a toddler is not a concern for now.
- Arms 1.3 m apart. Tub and bin side by side at the back (moved there at the owner's request, 2026-12-25).
  The left arm serves the tub and the right arm the bin; objects are passed across the middle. The right arm
  may use the nearest quarter of the tub when it can just reach it.
- Reinforcement learning (RL) will be used on **one** hard object, probably the bowl, and compared with
  the rule-based grasp on the same 50 random starts. Everything else uses rules.

## Working with the owner

They are an incoming computer engineer who wants to learn from this. Explain choices and new terms in
plain language, show pictures or video of results, and say plainly what a test does not prove.

## Plan

| Step | What | State |
|---|---|---|
| 1 | Scene, layout, reach | done |
| 2 | An arm drives to spots, with Stop | done |
| 3a | One arm moves the can, with checks and clear failure reasons | done |
| 3b | The mug, textbook and pill bottle, with rules (the bowl waits for RL) | done |
| 4 | Agent with "study" and "dinner", first on fake arms, then on the simulated ones | **next** |
| 5 | Measure recovery and retries | |
| 6 | Two arms taking turns, then moving together | |
| 7 | Handover between arms in mid-air (the fallback, setting it down in the middle, already works) | |
| 8 | All objects, all ten instructions, final evaluation | |

If time runs short, cut the growth to 25 objects first, then the mid-air handover.

### What step 3b settled

- Each object in `objects.py` has a `Grasp`: the height, and the directions the fingers may close along,
  which turn with the object. No `Grasp` means "not learnt yet" and is refused. Only the bowl has none.
- `Mover._choose_grip` tries each grip in the planner at both ends before anything moves, by imagining the
  object already in the hand.
- The textbook never belongs in the tub or the bin. It wouldn't fit either, so as a safety net `Mover`
  refuses it as "too big" if the agent ever asks.
- With other objects around, fewer tries succeed only because some spots are already in use. The check
  counts those apart and confirms them from the real positions.
- **Creep in the fingers was measured and left alone.** It was at most 4.3 mm in 16 moves, grows while the
  hand is moving, and is much the same for the 20 g can and the 900 g book. `noslip_iterations` made no
  difference, so it isn't sliding; MuJoCo's soft contacts most likely give a little.
- `Mover.put(thing, spot)` chooses the arm and passes things across when needed. `L.PASSING` lists where;
  "middle" is not a spot the agent may choose, because it has to stay clear.
- Still open: the bowl. It is 15 cm wide and the fingers open 8 cm, so it has to be held by its rim.

## Before step 4

- The tub holds the mug, pill bottle and can together, one to a quarter (`L.release_points`). The bin still
  uses its middle only: it takes two things and then usually says there is no room left, which is true.
- `claude auth status` says signed out (checked 2026-12-25). The owner has to run `claude auth login`,
  then `uv run python scripts/check_setup.py agent` should pass.
- `Mover.put(thing, spot)` is the tool to give the agent. It returns a `Result` whose `reason` is a
  plain sentence written for the model to read. `layout.py` has the spot names and descriptions and
  imports no simulator code, so the agent and the fake arms can use it alone.
- "Half full" is a fact about the mug that the agent must be told; there is no simulated liquid.

## In the owner's description but not built or planned above

Taken from the project description the owner wrote (2026-12-25). It went missing from this file at first.

- **Perception is slightly wrong, as on a real robot.** Today the arms read exact positions from the
  simulator. Add small errors before step 5, or measuring recovery means little.
- **Grips found, not written by hand.** The arm should look at an object's outline and close across its
  narrowest side; if that fails, try several grips in simulation and keep the best. Today `objects.py`
  lists them by hand, which won't scale to 25 objects.
- **Targets:** 18 of 20 for each of the first five objects (the bowl is missing), placed within 3 cm and
  upright 1 s later, held for 5 s, handover 8 of 10, 20 runs with both arms moving and no collisions.
- **At the end:** a few instructions kept hidden until the final test, a results table, a short video of
  one success and one recovery, and a written walkthrough with the hard questions.

Gaps in it that were filled with a guess. Check these with the owner before grading the agent:

- The answer key says "shelf" for things put away; with no shelves, that is read as the back row.
- "Dinner" sends the half-full mug to the dish tub, but half full is also meant to matter.
- The textbook always stands on its edge, even for studying, because the fingers can't pick it up flat.
- Every object must have a side under 8 cm, yet the bowl is 15 cm wide. Only its rim fits the fingers.

## Traps already hit

- **Stop, resume and a new command with no time in between** used to cancel the new command. `follow` now
  clears an older stop before it starts.
- **A comfy way down can be a dead end.** Some arm shapes reach an object but can't be raised to crossing
  height. `Planner.way_down` only accepts ways it can also get to from rest.
- **`env.reset()` rebuilds the simulation.** Fetch `env.mj` again and make a new `Mover` or `Arms` after it.
- **MuJoCo must stay at 3.9.0.** robosuite 1.5.2 crashes on 3.10 and later.
- **`xpos` goes stale.** Changing `qpos` by hand doesn't move `xpos` or `xmat` until `mj_kinematics` runs.
  `env.place` now does that itself; anything else that writes `qpos` must too.
- **Memory.** robosuite reserves 1.3 GB per simulation; `scene.py` caps it at 64 MB. Scenes also refer to
  themselves, so call `gc.collect()` between them in a loop.
- **Air drag** is off on purpose. With it on, robosuite's placeholder inertia stalled the wrists.
- **The fingers open along the hand's x axis**, 8 cm at most, and the palm is only 3 cm above the grip
  point. Tall objects have to be held near the top.
- **Pictures:** collision shapes are geom group 0 and must be hidden, or everything looks green and blocky.
- **Scoring:** make sure an object doesn't start on its target. That once counted as a success.
- **Timing:** the first physics step compiles code, so leave it out of speed measurements.
- One early run saved an all-black picture. It never happened again and was never explained.

## The PC

Windows 10, 6-core i5-10400F, 16 GB RAM, AMD RX 6600 XT. There is no CUDA, so RL training will run on the
processor. PyTorch and Stable-Baselines3 are **not installed yet**; add them when RL starts. Use at most
6 worker processes.

## Check that everything still works

    uv run pytest                              # 88 tests, about two minutes
    uv run python scripts/check_reach.py       # step 1, about a minute
    uv run python scripts/check_moves.py       # step 2, 30 s
    uv run python scripts/check_pick.py        # step 3, about a minute; add --tries 4 for a better answer
    uv run python scripts/check_pick.py --pass # objects passed across, 80 s
    uv run python scripts/check_containers.py  # several things in the tub and bin, a minute

To finish sooner, run the test files in separate terminals. If `uv` isn't found, use `.venv/Scripts/python.exe`.
Each check script ends with `STEP n OK` or `CONTAINERS OK`. Results so far are under "Known limits" in the README.
Lint with `uv run ruff check .` and `uv run ruff format .` before committing.
