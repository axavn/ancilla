# Handoff

Read this first when picking the project up in a new session. It holds what the code and README don't:
the goal, the decisions already made, the plan, and the traps. Update it at the end of every step.

**Last updated:** 2026-12-25, after step 3.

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
- The table itself is the work area; there is no separate mat.
- No shelves and no raised ledge. Keeping pills away from a toddler is not a concern for now.
- Arms 1.3 m apart, tub and bin side by side.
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
| 3b | The other objects | **next** |
| 4 | Agent with "study" and "dinner", first on fake arms, then on the simulated ones | |
| 5 | Measure recovery and retries | |
| 6 | Two arms taking turns, then moving together | |
| 7 | Handover between arms (fallback: set the object down in the middle) | |
| 8 | All objects, all ten instructions, final evaluation | |

If time runs short, cut the growth to 25 objects first, then the mid-air handover.

### Next: step 3b

Proposed, not yet confirmed by the owner: do the mug, pill bottle and textbook with rules now, and leave
the bowl for RL. The bowl is 15 cm wide and the fingers open 8 cm, so it has to be held by its rim.

- Give each object a `grasp` height in `objects.py`. `None` means "not learnt yet" and is refused.
- `mover.py` and `paths.py` assume any hand rotation works, which is only true for round things. The mug
  has a handle and the textbook must be gripped across its 3.8 cm thickness, so they need a choice of
  allowed hand rotations that turns with the object.
- `Mover._already_on` treats the object being placed as a circle. That is wasteful for the textbook.
- The can creeps up to 5 mm sideways in the fingers while carried. Heavier objects (mug about 0.45 kg,
  textbook 0.9 kg) may slip more. Measure this first; MuJoCo's `noslip_iterations` is one thing to try.
- Extend `scripts/check_pick.py` to the new objects. The target is the same: every failure is a correct
  refusal, and the arm's own verdict is never wrong.

## Before step 4

- `claude auth status` says signed out (checked 2026-12-25). The owner has to run `claude auth login`,
  then `uv run python scripts/check_setup.py agent` should pass.
- `Mover.move(arm, thing, spot)` is the tool to give the agent. It returns a `Result` whose `reason` is a
  plain sentence written for the model to read. `layout.py` has the spot names and descriptions and
  imports no simulator code, so the agent and the fake arms can use it alone.
- "Half full" is a fact about the mug that the agent must be told; there is no simulated liquid.

## Traps already hit

- **`env.reset()` rebuilds the simulation.** Fetch `env.mj` again and make a new `Mover` or `Arms` after it.
- **MuJoCo must stay at 3.9.0.** robosuite 1.5.2 crashes on 3.10 and later.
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

    uv run pytest                              # 52 tests, about a minute
    uv run python scripts/check_reach.py       # step 1, about a minute
    uv run python scripts/check_moves.py       # step 2, 30 s
    uv run python scripts/check_pick.py        # step 3, 75 s

Each check script ends with `STEP n OK`. Results so far are under "Known limits" in the README.
Lint with `uv run ruff check .` and `uv run ruff format .` before committing.
