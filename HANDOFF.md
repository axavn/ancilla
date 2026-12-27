# Handoff

Read this first when picking the project up in a new session. It holds what the code and README don't:
the goal, the decisions already made, the plan, and the traps. Update it at the end of every step.

**Last updated:** 2026-12-27, after building the agent.
**Start with step 7, slightly wrong perception.** First ask the owner about the half-full mug: see "What step 6 settled".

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
- **Books that are set out for use lie flat, front cover up, never standing** (owner, 2026-12-26). Things must also face
  the right way: the mouse's buttons point away from the user. This applies to **every** object.
- The table itself is the work area; there is no separate mat. It stands flush against a wall (owner, 2026-12-25).
- **The arm is MuJoCo Menagerie's Panda; robosuite is gone** (owner, 2026-12-25). The last
  robosuite version is commit 6c9ac99.
- No shelves and no raised ledge. Keeping pills away from a toddler is not a concern for now.
- Arms 1.3 m apart. Tub and bin side by side at the back (moved there at the owner's request, 2026-12-25).
  The left arm serves the tub and the right arm the bin; objects are passed across the middle. The right arm
  may use the nearest quarter of the tub when it can just reach it.
- **Build the full desk first, then the easy objects, then the agent, then the hard skills one at a time**
  (owner, 2026-12-25). The agent must not wait for every skill: it is the heart of the project.
- **On the desk, the laptop and lamp stay in fixed places,** and the iPad and notebook stand in a rack, because
  the fingers can't get under them lying flat. This was part of the plan the owner said yes to.
- **The desk should look like a real one** (owner, 2026-12-25). It is arranged after photos of home desks.
- Reinforcement learning (RL) will be used on **one** hard skill, and compared with the rule-based way on the
  same 50 random starts. Everything else uses rules. It was going to be the bowl; Claude has since suggested the
  charger instead. Confirm that with the owner before starting RL.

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
| 4 | The full desk: every object with realistic size and weight, all fitting and reachable | done |
| 5 | The easy objects: grips worked out from shape, tested on the crowded desk | done |
| 6 | The agent, with "study" and "dinner", first on fake arms, then on the simulated ones | done |
| 7 | Slightly wrong perception, then measure recovery and retries | **next** |
| 8 | Hard skills, one at a time; each one that works is given to the agent | |
| 9 | Both arms moving at once, and handover in mid-air (setting down in the middle already works) | |
| 10 | All ten instructions, final evaluation, video and write-up | |

There is a complete demo now: `scripts/ask.py`. If time runs short, cut from step 8, then step 9.

### What step 4 settled

- **24 things:** 2 fixed (laptop, lamp), 6 with a home (iPad and notebook in the rack, pencil cup, charger, utensil
  cup, napkins) and 16 loose, of which 7 are out at a time. `scripts/draw_objects.py` makes a picture of them all.
- `TableScene()` is now such a desk, with its loose things picked by the seed. Tests and checks that need the same
  things every time ask for `FIRST_FIVE`.
- **A hand can get to everything** (`check_reach.py --desk`): 300 of 312, the rest blocked by a loose
  neighbour, never by the layout. The agent will have to move the neighbour first.
- That check caught four mistakes that looked fine in pictures: rack slots too close together, a neighbour in the
  rack that was too tall, a camera lens in the way of a finger, and a lamp hanging over its own button.
- The back and side spots hold two small things (`Spot.pair`). `L.off_by` says how far something is from the nearest
  place on a spot, so use that and not the spot's middle. There is still nowhere that holds more than two,
  apart from the tub.
- The front right corner is free except for the charger. Keep it for the socket or power strip of step 8.

### Which way things face (2026-12-26)

- `Rest` in `objects.py` says which side of an object is up, which side points away from the user, how exact that must be
  and after how many degrees it looks the same again. `ObjectType.stands` is **required**, so no object can be added
  without it. `lies` is only for things that lie flat in use: the books, the iPad and the notebook.
- `rest_at(thing, spot)` picks the right one: flat on the front and side spots, standing on the back ones, turned 30
  degrees towards the chair in the two back corners, and anything goes in the tub, the bin and the passing places.
- One rule drives all three stages: the grip is chosen so that the object can end up facing right, the hand is turned to
  match, and `Mover._check` measures the result. Something turned the wrong way is a failure with a reason.
- **Laying a book flat:** stand it on its spine, tip it over that edge until the palm nearly touches the table (about
  24 degrees from flat), let go, slide the fingers out. The way out is planned before the book is picked up.
- **Only the right arm can lay a book in the centre,** 5 cm right of the middle and 4 cm further back (`Spot.book`).
- **Straight beats comfortable:** the arm only settles for a slightly skewed way of putting something down when it can't
  do it straight. Before, it took whichever was easiest, and the mouse often ended up 14 degrees off.
- While something is carried the hand may tilt 20 degrees at most (`MOST_TILT`). The textbook once slid out at 49.
- **Things nobody has described** (owner asked, 2026-12-26). Idea, not built or agreed: the language model suggests a
  `Rest` (which side up, which way it faces), and code works out the grip from the shape (built now, `grips.py`) and tries it in simulation first.
  The model may fill in descriptions, but never change the checks.

### What step 5 settled (2026-12-26)

- **Grips are computed from the shape** (`grips.py`), not written by hand: rays from both sides show what the fingertips
  would touch, at 12 angles and 5 heights. The planner then finds one that works at both ends. Everything has a grip
  except the bowl and the napkins, which are wider than the fingers open.
- `check_grips.py` lifts everything and holds it for 5 s, `--desk` moves things on full, lived-in desks, and `--flat`
  stands up books that lie flat. On full desks 53 of 60 moves worked. The other 7 were refused before
  anything was touched, 6 because of a neighbour and 1 because neither arm could carry the charger there. No wrong claims,
  nothing bumped. All 40 flat books were moved, but on an otherwise empty table.
- **Lifting a flat book** (`flat.py`, `Mover._stand_up`): push it from behind until 7.5 cm sticks out over the front edge,
  pinch that from the side with the hand level, swing it up over its far edge, let go, pick it up as usual.
- The left arm leaves the book on its fore-edge, spine up. That is allowed (`Rest.either_edge`), and the hand works out
  the rest from how it holds the book.
- **Refused, with a reason:** the iPad lying flat (6 mm thick, so it can't stand by itself), a book turned more than 25
  degrees, and a book with something between it and the front edge. The agent will have to move that first.
- **It depends on friction.** The simulated table is rough (1.0; paper on wood is really 0.3 to 0.5). With 0.5, books
  slid up to 8.5 cm while they were laid on the side spots, because the lower finger drags them along as it leaves, and
  only 27 of 40 moves worked. Pushing got easier. A real robot would need another way of letting go. It was put back to
  1.0 rather than tuned, because every check was run on that.
- **The whole trip is planned before the hand touches anything** (`Mover._way_across`). The charger once got stuck in the
  hand because only the two ends had been checked.
- Flat things are dropped into the tub and the bin from just above the rim. Lower, and the hand would hit it.
- With that rough table, fingers that drag a book down while pushing jam it. The hand therefore rises and leans upwards a
  little, and a second push does more of both.
- The planner's own copy of the scene only checks bumps that involve its arm. So don't read `geom_contype` there; use
  `solver.solid`. Forgetting that once broke "this spot is taken".
- **Still open:** the messy start has books standing, though they could lie flat now. Nothing can be put **back into the
  rack**, since that isn't a spot. The left arm can't put the calculator in the back left corner.

- **Two things don't fit where they belong** (found while making mock-ups for the owner). The chip bag jams 10 cm up in
  the bin and sticks out of the top. The bowl and mug can't stand side by side in the tub: their middles can be
  10.3 cm apart and need 11.1. Claude suggested a snack-size bag and a 13 cm bowl; the owner hasn't decided.

### What step 6 settled (2026-12-27)

- `Agent` (`agent.py`) works on any `Desk` (`desk.py`): something with `look`, `put` and `stop`. There are two, `FakeDesk` and
  `SimDesk`. Step 7 can put its errors into `SimDesk.look` without touching the agent.
- **What keeps the answers from the agent:** no built-in tools, `setting_sources=[]` (or it would read this file through
  CLAUDE.md), `strict_mcp_config` (or it would get the owner's connected apps, mail included), an empty folder to work in,
  and a check of the tool list when each conversation starts.
- **Don't tune the instructions with an answer in them.** They name no object, and `test_agent.py` checks that. After
  changing them, grade on new starts (`check_agent.py --first 300`; 0 to 11, 100 to 111 and 200 to 211 have been used).
- Results on new starts: 24 of 24 with fake arms, 12 of 12 with the simulated ones. In 5 of those 12 the first choice for the
  textbook was refused because something was in the way, and the agent found another way.
- **Tell it how things rest.** It once left a book standing on its edge because `look` didn't say so. Whatever the agent has
  to act on must be in `look`.
- **Stop** was tried in mid-carry with Claude running: the call takes 0.01 s, nothing moves until "resume", and then the agent
  finished the job. While it is busy, new instructions have to wait or be preceded by stop.
- **Ask the owner:** the answer key sends the half-full mug to the dish tub at dinner, but the description also says that a
  half-full mug is not an empty one. The agent kept it beside the person every single time, and says why. `ALSO_FINE` in
  `check_agent.py` accepts both until the owner decides.
- The model is Opus 5.6 (`MODEL`). Fake tries take 8 s, simulated ones 20 to 45 s, a full desk up to 100 s.

### Step 4: what was known before it started

- **What to find out:** does everything fit, with room for a hand, and can an arm still reach it all? If not, change
  the layout now. Show the owner pictures early.
- **Objects:** the list is under "The work table" below, plus the five that exist. Add them in `objects.py`; an object
  without a grip is safely refused, so looks and physics can come before grips.
- **How hard each one looks** (estimates, none tested):
  - easy: gum, eraser, mouse, candle, camera, chip bag (as a stiff shape), two books, either cup as a whole
  - with care: water bottle, calculator, a pen or fork lying on the table, iPad and notebook in the rack
  - hard, for step 8: lamp button, book stacking, charger, napkin, tape measure, one pen or fork out of a cup
- **Things that will get in the way:**
  - There are 11 named spots, and all but the tub and bin hold one object. Areas that hold several are needed,
    the way `L.release_points` already splits the tub.
  - Objects start only in `L.START_AREA`, 32 x 92 cm. Keep 6 to 8 loose things out at a time, not all of them.
  - An open laptop in front of the user would cover `table_centre`, which is also the second passing place.
  - The hand crosses about 30 cm up (`TRAVEL_HEIGHT`). A taller lamp needs a way round it.
  - The hand is about 20 cm wide and only comes straight down.
  - Each scene is capped at 64 MB in `scene.py`. Raise that if many contacts make MuJoCo run out.

### What step 3b settled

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

## The work table: what the owner wants next (2026-12-25)

**Objects:** laptop, mouse, water bottle, gum pack, notebook, a cup of pencils and pens, eraser, calculator,
iPad, lamp, candle, digital camera, chip bag, stack of napkins, a cup with fork, spoon and knife, two more
books, tape measure, charger. The table stands flush against a wall.

**New skills, none built yet (step 8):**

- **Books:** stack them, unstack them, and stand them side by side. Side by side is close to what the textbook
  does today. Stacking is harder: the fingers can't get under a book lying flat, so it probably needs the
  books to overhang a little, or a grip on the spine edge.
- Take one pencil, pen, fork, spoon or knife out of its cup, or move the whole cup.
- Take one napkin off the stack **by its corner** and **lay it down flat** (owner, 2026-12-25). Crumpled doesn't count.
- Turn on the lamp.
- Measure something with the tape measure when asked. Idea: a sliding tape on a spring, one hand holding the
  case and the other pulling the tab, with the reading taken from the slide. It must be the tape's own reading,
  not the simulator's exact size, or the skill is fake.
- Plug in the charger when asked. Idea: a socket on the wall or a power strip on the table, a plug with a block
  to grip, and a slow push that stops on force. The socket has to be a hole made of boxes, a few mm wider than
  the pins. A good use for RL if rules aren't precise enough: objects land up to 8 mm off today.

### Cloth: what was tried (2026-12-25)

- **nedo (github.com/zhojyu/nedo) can't run on this PC.** Its code stops with "NeDO requires a CUDA GPU", and this
  PC has an AMD card. It simulates cloth only: its Franka example replays a recorded arm, so it wouldn't
  decide grips or move our arms. Matthew Hamilton's post runs that same example on a Mac, 24 minutes for one fold.
- **MuJoCo's own cloth works here.** A 16 cm napkin of 9 x 9 points runs at about real time, three at 0.2x. That
  needs `opt.solver = CG`, 30 iterations and a sparse jacobian; the default solver is about 15 times slower.
- **Pinching the top sheet of a flat stack is not reliable:** 3 of 15 different tries. Once the stack fell through
  the table. When it works, only the top napkin comes, but it is put down crumpled. Video: `outputs/napkin_test.mp4`.
- **Try next, with rules:** pinch a corner that sticks out, lift, then lower it while dragging sideways so it
  unrolls flat, perhaps with the second arm holding another corner. Use a finer mesh at the corner, and score
  how flat it lies. RL is the backup: it needs no dataset, but cloth runs slowly here.
- The arm code asks each contact for its two shapes. Cloth contacts answer -1, which would be read as the last
  shape in the scene. Handle that before cloth goes into the real scene.

## In the owner's description but not built or planned above

Taken from the project description the owner wrote (2026-12-25). It went missing from this file at first.

- **Perception is slightly wrong, as on a real robot.** Today the arms read exact positions from the
  simulator. Add small errors before step 7, or measuring recovery means little.
- **Grips found, not written by hand:** done in step 5.
- **Targets:** 18 of 20 for each of the first five objects (the bowl is missing), placed within 3 cm and
  upright 1 s later, held for 5 s, handover 8 of 10, 20 runs with both arms moving and no collisions.
- **At the end:** a few instructions kept hidden until the final test, a results table, a short video of
  one success and one recovery, and a written walkthrough with the hard questions.

The answer key and the instructions, word for word, because they went missing once ("mat" is the front of the table and
"shelf" the back row):

| Object | "I need to study" | "Set up dinner" |
|---|---|---|
| Mug, half full | Side | Dish tub |
| Textbook | Mat | Shelf |
| Clean bowl | Shelf | Mat |
| Pill bottle | Shelf | Shelf |
| Empty can | Trash | Trash |

| Instruction | What it tests |
|---|---|
| I need to study | Choosing what is useful |
| Set up dinner | Same objects, different answer |
| Clear the table | Sorting everything |
| Throw out the garbage | Using object states |
| I have a calc test tomorrow | Being specific about what is needed |
| A toddler is visiting | Safety |
| My head hurts | Acting on a hint |
| Wait, I'm not done with that | Changing the plan partway |
| Put my stuff away | Asking when it is unclear |
| Stop | Immediate safety stop |

The agent counts as working when every object meets the "must" and "must not" rules for the instruction. Retrying with a
new look has to beat one attempt on the same 50 starts.

Gaps in it that were filled with a guess. Check these with the owner before grading the agent:

- The answer key says "shelf" for things put away; with no shelves, that is read as the back row.
- "Dinner" sends the half-full mug to the dish tub, but half full is also meant to matter.
- Every object must have a side under 8 cm, yet the bowl is 15 cm wide. Only its rim fits the fingers.

## Traps already hit

- **Stop, resume and a new command with no time in between** used to cancel the new command. `follow` now
  clears an older stop before it starts.
- **A comfy way down can be a dead end.** Some arm shapes reach an object but can't be raised to crossing
  height. `Planner.way_down` only accepts ways it can also get to from rest.
- **After `env.reset()`, make a new `Mover` or `Arms`.** The old one remembers the old plans.
- **`robot/` is not in git.** `scripts/get_robot.py` downloads it. Without it the scene can't be built.
- **The motors must be told what they carry** (`Arms.hold_up`). They work from the arm's exact weight, so an
  extra 900 g made the hand sag by 0.7 degrees. robosuite's made-up weights had hidden this.
- **Menagerie's own gripper motor is weak:** 2 N a finger. `scene.py` replaces it with 20 N. At 35 N one mug move failed.
- **MuJoCo is pinned to 3.9.0** because every check was run on it. Nothing else holds it there any more.
- **`xpos` goes stale.** Changing `qpos` by hand doesn't move `xpos` or `xmat` until `mj_kinematics` runs.
  `env.place` now does that itself; anything else that writes `qpos` must too.
- **The fingers open along the hand's x axis**, 8 cm at most, and the palm is only about 4 cm above the grip
  point. Tall objects have to be held near the top.
- **Open fingers reach 6.7 cm out from what they grip,** and the palm is 20 cm wide and 3.6 cm above the grip point.
  Anything that has to stand close to something else needs checking against those three numbers.
- **Pictures:** collision shapes are geom groups 0 (ours) and 3 (the arms') and must be hidden, or everything looks green and blocky.
- **A leaning hand is not always sagging.** It tilts a little on purpose while swinging across. Measure sag with the arm stopped.
- **Scoring:** make sure an object doesn't start on its target. That once counted as a success.
- **Timing:** the first physics step compiles code, so leave it out of speed measurements.
- One early run saved an all-black picture. It never happened again and was never explained.

## The PC

Windows 10, 6-core i5-10400F, 16 GB RAM, AMD RX 6600 XT. There is no CUDA, so RL training will run on the
processor. PyTorch and Stable-Baselines3 are **not installed yet**; add them when RL starts. Use at most
6 worker processes.

## Check that everything still works

    uv run pytest                              # 217 tests, several minutes; split into six at once, 75 s
    uv run python scripts/check_reach.py       # step 1, 15 s
    uv run python scripts/check_reach.py --desk # step 4, 20 s
    uv run python scripts/check_moves.py       # step 2, 30 s
    uv run python scripts/check_pick.py        # step 3, about a minute; add --tries 4 for a better answer
    uv run python scripts/check_pick.py --pass # objects passed across, three minutes
    uv run python scripts/check_grips.py       # step 5, 30 s; also with --desk and --flat, a minute each
    uv run python scripts/check_agent.py       # step 6, a minute; also --sim and --full. Uses the owner's plan
    uv run python scripts/check_containers.py  # several things in the tub and bin, a minute

To finish sooner, run the test files in separate terminals. If `uv` isn't found, use `.venv/Scripts/python.exe`.
Each check script ends with `STEP n OK`, `GRIPS OK` or `CONTAINERS OK`. Results so far are under "Known limits" in the README.
Lint with `uv run ruff check .` and `uv run ruff format .` before committing.
