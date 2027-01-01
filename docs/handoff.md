# Handoff

Read this first when picking the project up in a new session. It holds what the code and the other docs don't:
the goal, the decisions already made, the plan, and the traps. Update it at the end of every step.

**Last updated:** 2026-12-31, after fixing weak spots that the final evaluation and the film had shown.

## Where things stand (2026-12-31)

- **The repo is public** since 2026-12-31 (owner), so whatever is pushed can be read by anybody, this file too. It has no license yet; the owner has to choose one.
- **The docs were split the same day:** `README.md` is the short front page, and `docs/` has `walkthrough.md`, `design.md` (files and choices), `measurements.md` (results and limits),
  `development.md` (every script, and the film) and this file. `docs/demo.gif`, `demo.mp4`, `before.jpg` and `after.jpg` come from `outputs/demo_2026.mp4` and its pictures.
- **Everything is on `main` and pushed** (owner, 2026-12-31). `books-and-laptop` is an older branch whose commits are all in `main`. The owner decides when to commit.
- **What the owner asked for on 2026-12-30:** the lamp, stacking books, the charger, the tape measure, handing over in mid-air, more items on a messier desk that looks real
  (a plate among them), the final evaluation, and a video made with Blender. **All of it is done.**
  Everything else can wait: RL, scanned objects, cloth.
- **Blender 5.3.1 is unpacked** in `C:/Users/alexn/Blender/blender-5.3.1-windows-x64/` (nothing was installed), and works. The 37 models are in `models/`, not in git.
  Both downloads had the owner's OK. Anything more needs a new one.
- **The napkins were removed on purpose** (owner, 2026-12-30). The code is in commit 812cbc2. What this file says about them below is history.
- **The hidden instructions** in `check_ten.py --hidden` were run once, on 2026-12-31: 10 of 10. They aren't hidden any more. A new final test needs new ones.
- **Set aside by the owner (2026-12-28):** cloth napkins with NeDO, and training on small objects. Don't start on it unasked. NeDO asks for a CUDA GPU, which this PC doesn't have.
- **Questions waiting for the owner:**
  
  - Which hard skill gets RL, if any? The charger was the idea, but it works with rules.
  - Where does a half-full mug go at dinner? See "What step 6 settled".
  - A smaller chip bag and a 13 cm bowl, so that they fit in the bin and the tub? See "What step 5 settled".
- **Known weak spots, worst first:** a full desk takes the agent several minutes, mostly planning, a flat book on a full desk often needs something moved first, the notebook once got stuck
  in a hand, and once a novel that had been put away couldn't be brought back (16 other tries worked, so why is not known).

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
- **Books that are put away stand upright, side by side, spines to the user** (owner, 2026-12-27), in the row on `back_left`.
- **Loose books start lying flat on the messy desk** (owner, 2026-12-27), up to 20 degrees askew.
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
- **The laptop is moved by both arms, held by its base** (owner, 2026-12-27; it used to be fixed). The lamp stays put, and the iPad and notebook stand in a rack, because
  the fingers can't get under them lying flat.
- **The desk should look like a real one** (owner, 2026-12-25). It is arranged after photos of home desks.
- **One calculated way, not a list of fallbacks** (owner, 2026-12-27): plan the shortest clear path with everything else as an
  obstacle, and end the right way round. The owner also wants honest disagreement, not just a yes.
- Reinforcement learning (RL) will be used on **one** hard skill, and compared with the rule-based way on the
  same 50 random starts. Everything else uses rules. It was going to be the bowl, but that works with rules now (owner asked
  for it, 2026-12-27). Claude suggests the charger instead. Confirm that with the owner before starting RL.

## Working with the owner

They are an incoming computer engineer who wants to learn from this. Explain choices and new terms in
plain language, show pictures or video of results, and say plainly what a test does not prove.
They often read along on their phone, so send pictures and videos to them instead of only naming the file.

## Plan

| Step | What | State |
|---|---|---|
| 1 | Scene, layout, reach | done |
| 2 | An arm drives to spots, with Stop | done |
| 3a | One arm moves the can, with checks and clear failure reasons | done |
| 3b | The mug, textbook and pill bottle, with rules (the bowl came later, see below) | done |
| 4 | The full desk: every object with realistic size and weight, all fitting and reachable | done |
| 5 | The easy objects: grips worked out from shape, tested on the crowded desk | done |
| 6 | The agent, with "study" and "dinner", first on fake arms, then on the simulated ones | done |
| 7 | Slightly wrong perception, then measure recovery and retries | done |
| 8 | Hard skills, one at a time; each one that works is given to the agent | done |
| 9 | Both arms moving at once, and handover in mid-air (setting down in the middle already works) | done |
| 10 | All ten instructions, final evaluation, video and write-up | done |
| 11 | After the demo: real scanned objects in the scene, then a skill learned from real data | |

There is a complete demo now: `scripts/ask.py`. If time runs short, cut from step 8, then step 9.

### Step 11: real objects and real data (asked for by the owner, 2026-12-27)

The owner wants to train on real datasets eventually, with those same real objects in our scene. The example they like is a
Panda putting a black bowl on a plate: https://x.com/kuan_yiii/status/2137024210589356198

- **What the clip shows:** its text and scene look like LIBERO, a public benchmark of recorded demonstrations for a
  *simulated* Panda in MuJoCo (recognised by eye, not confirmed by the author). The label on screen says the model has
  28.6 million weights, which is small. The author's replies mention 10 samples and Molmo. No code or paper was linked.
- **First the objects:** bring in scanned real ones (Google Scanned Objects and YCB are candidates; check their licences).
  A scan needs simple collision shapes, because MuJoCo fills in the hollow of a mesh, a weight, and a `Rest`.
  `grips.py` then works out the grip.
- **Then one skill:** putting the bowl on a plate. It needs a plate (the grip on the bowl's rim works now) and
  "on top of another object" as a place to put things, which doesn't exist yet: today there are only spots on the table.
- **Then the data:** LIBERO for something close to our arms, DROID or Open X-Embodiment for real ones. Learned policies look
  through cameras, and ours has none, so camera pictures come before training.
- **Looked up on Hugging Face (2026-12-28), when the owner asked about training on datasets.** Numbers are from the datasets' own files, and
  word counts are from their task texts, so nobody has looked at the recordings themselves:
  - `lerobot/libero`: simulated Panda in MuJoCo, 1,693 recordings of 40 tasks, two cameras. The best first one.
  - `lerobot/droid_1.0.1`: real Franka, 95,658 recordings, three cameras. Of the 92,233 in `IPEC-COMMUNITY/droid_lerobot`, 311 mention a fork,
    1,302 a spoon, 182 a knife and 233 a napkin.
  - `IPEC-COMMUNITY/bridge_orig_lerobot`: another arm (WidowX), 53,192 recordings, 796 with a fork.
  - `ember-lab-berkeley/robocasa365-pretrain-mg`: simulated Panda on wheels, 536,030 generated recordings.
  - Objects: `hugging-3d/google-scanned-objects` (1,030 scans, CC BY 4.0) and `ai-habitat/ycb` (CC BY 4.0, with collision shapes).
- **RL doesn't use such recordings.** It learns by trying, with a score. Recordings are for imitation learning. Our rules could also make
  recordings of our own desk, which would fit our objects exactly. That is an idea, not something agreed.
- **Training:** this PC has no CUDA. A small model may be possible on the processor; large datasets need a rented GPU.
- Compare it with the rule-based way on the same random starts, as planned for RL.

### What step 4 settled

- **24 things:** the lamp (fixed), the laptop (two arms only), 6 with a home (iPad and notebook in the rack, pencil cup, charger, utensil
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
  except the stack of napkins. The bowl is wider than the fingers open too, so it is held by its rim (see below).
- `check_grips.py` lifts everything and holds it for 5 s, `--desk` moves things on full, lived-in desks, and `--flat`
  stands up books that lie flat. On full desks 53 of 60 moves worked. The other 7 were refused before
  anything was touched, 6 because of a neighbour and 1 because neither arm could carry the charger there. No wrong claims,
  nothing bumped. All 40 flat books were moved, but on an otherwise empty table.
- **Lifting a flat book, the old way, replaced on 2026-12-28** (see "Pens, and books without the edge"): push it from behind until 7.5 cm sticks out over the front edge,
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
- **Still open:** nothing can be put **back into the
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
  changing them, grade on new starts (`check_agent.py --first 700`; 0 to 11, 100 to 111, 200 to 211, 300 to 307, 400, 401, 500 to 503, 600 and 601 have been used).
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

### Books in a row, and the laptop (2026-12-27)

- **The way across is found with A*** (`paths.py`): straight up, the shortest clear way for the hand, straight down. A* finds the
  way; it doesn't decide which grip to use or which way something faces. `Rest` and the planner's tries do that.
- **Straight up and down goes in steps of 1 cm.** With 2 cm, a normal turn of a joint looked like a jump, and an arm got stuck
  in the far corner. Afterwards `back_up` still treats the thing just let go of as an obstacle.
- **Turning a book upright** (`upright.py`): on one of 25 clear patches in front, pinch its far end with the hand level, swing it
  over its bottom end, then carry it hanging to the row. The patches in `layout.py` were calculated and kept only if they work for
  all four books. None at or right of the middle does. What hangs in the hand is planned from where the arm is, not from rest.
- **The row has places 8.8 cm apart** (four then, three since the rack was turned) so that the hand fits between. The second book usually skips one, so two books stand
  17.6 cm apart: a row with gaps.
- **Measured:** one book from a random start, 24 of 24. Three books out at once in one tight arrangement, 5 of the 6 orders. That was
  0 of 6 until bringing a book to a clear patch could pass it across as well (`Mover._carry`). In the sixth, a short book was
  last and found no room beside two taller ones. A big book in the middle of the front can still be in the way.
- **The laptop** (`both_hands.py`): both hands press on the edges of its base with 40 N, and both arms follow one plan on **one
  clock** (`Arms.start_together`). With separately timed legs the hands were 4 cm too far apart halfway and dropped it.
  It holds with a friction of 0.6, but slips at 0.4. It fits on `table_centre`, `table_right` and its usual place.
- **Its usual place is (0.0, 0.21).** Further left the screen touches the bin, further right a hand can't get behind a book lying
  in front of the user, and at y = 0.23 it can't be lifted.
- **Stop in the middle of tipping a book:** no other plan can start from there, so the next command first goes back along the way it
  came (`Halfway`, `Mover._undo_halfway`). The laptop stays held after a stop, or when something is in the way. One command is one
  `with arms.command()`, so a quick resume can't bring a stopped one back to life. `test_stop_halfway.py` covers this.
- **Above the spot, look again how a thing is held.** The cutlery cup had crept 1 cm in the fingers and landed on the tub's rim.
- **After standing up a flat book the hand must be able to rise 10 cm** (`GETS_AWAY`), or a stretched arm gets stuck above it.
- Results: 40 of 40 flat books moved, 18 of 20 moves on full desks (2 refused), 0 wrong claims, 0 bumped. The agent on new
  starts: 16 of 16 (fake), 8 of 8 (simulated), and on full desks 10 of 10 (fake) and 20 of 20 (simulated).
- **"Right" is a loose grade on full desks.** For "Clear the table", start 401, the camera stayed in front, because no arm could take
  it to the free spots at the back. Only the clean-up instruction is graded on tidiness.
- The agent has moved the laptop in two graded runs since (starts 800 and 1001). Often there is no room.
- Also open: the chip bag (jams in the bin) and bowl beside mug (don't fit in the tub), see step 5.

### Loose books that lie flat (2026-12-27)

- `TableScene.reset` lays them down. They are at most 20 degrees askew, because one turned further than `flat.SQUARE` (25) can't be
  pushed to the edge. A real mess would have books at any angle, so this is easier than real life.
- **Pushing a crooked book can spin it further.** On a narrow one a finger misses the back edge. `Lying.straightens` works out which
  finger touches first and which way that turns it, and only pushes that straighten are used.
- **Drawing a book closer while swinging it up made it lag behind in the fingers.** It ended 12.5 degrees short and fell over. Now
  it is lifted 1.5 cm meanwhile (`CLEAR_OF_TABLE`), and the hand then moves until the top is above the bottom (`_to_straighten`).
- **The whole way is planned before a flat book is touched** (`_no_way_from_any_patch`), or it would be left half-handled.
- **When only the crossing is blocked, the reason now names the thing** whose removal would open it. The agent uses that: it moves
  the chip bag and tries again.
- Results: alone on a desk 17 of 18, on messy desks 7 of 13 at the first try, nearly always with the name of what to move first.
  The agent then got every loose book into the row on all six desks tried. New starts: 20 of 20 on full desks, 8 of 8 otherwise.
- **Weakest now: "I need to study" on a full desk.** It takes 3 to 5 minutes, and in start 600 and 601 the notebook or laptop never got
  in front of the person, mostly because of the bowl, which can't be lifted. It said so, and the loose grading let it pass.
  The bowl has a grip now, see the next part.

### The bowl, held by its rim (2026-12-27)

- **When nothing else fits, `grips.py` tries the rim:** one finger inside, one outside, at 12 places around it. No code names the bowl.
- **The bowl droops about 10 degrees in the hand,** until its leaning wall lies flat against the fingertips. That is worked out from the
  shape and planned with (`Grip.droop`), or the low side would hit the table.
- After lifting it 3 cm, the hand checks how it really hangs (`Mover._let_it_droop`).
- **Measured, with exact eyes:** 10 of 11 single moves, about 3 mm off. The bin was refused, because the hand can't get in there. Held for
  5 s 12 of 12 times. On messy desks 16 of 18, the other 2 refused with the name of what was in the way. It held down to a friction
  of 0.3, 5 of 5 each. A refusal takes about 20 s of real planning time.

### What step 7 settled (2026-12-27)

- **`Eyes` (`eyes.py`) stands between the scene and the arms.** `Mover` decides everything from it, and so does `look`. Only the checks and
  tests read the real scene. The usual error is 4 mm along x and along y, and 2 degrees (`OFF`, `TURNED`). That is a guess at a
  decent camera, not a measurement. Each look gives a new error.
- **What isn't wrong:** joints, furniture, heights, what each object is, and touch. Closing the fingers tells how a thing is turned and
  where it is between them (`Eyes.felt`), but not how far along the fingertips.
- **Up to three tries** (`TRIES` in `simdesk.py`), each with a new look. What is refused before a hand sets off isn't tried again, and
  neither is anything after a stop.
- **Three things had to change before trying again helped:**
  - After grasping, the way of putting it down is planned again from how it is really held (`Mover._held_otherwise`).
  - If it can't be lifted from there, the hand lets go and takes it again (`Mover._place`).
  - Wide things leave the fingers 3 to 4 mm on each side, so one can land on the rim. The hand used to push on and the mug fell over.
    Now it notices (`Arms.landed_on`), goes back up and looks again. Nothing fell in 192 moves after that (4 mm).
- **Measured on 50 desks that nothing was tuned on** (`check_eyes.py --first 200`), before the change to flat books below:

| Typical error | Tried | First attempt | Within three | Refused before touching |
|---|---|---|---|---|
| none | 40 | 37 | 37 | 10 |
| 4 mm, 2 degrees | 36 | 32 | 35 | 14 |
| 8 mm, 4 degrees | 37 | 27 | 32 | 13 |

- **After that change, on another 50** (`--first 300`): 39 and then 41 of 43 at 4 mm; 30 and then 34 of 44 at 8 mm.
- At 4 mm it never said that something was there when it wasn't. At 8 mm that happened once: a can 2.2 cm from its spot, where 2 cm is
  allowed. At 8 mm the laptop was also bumped once.
- **The gain at 4 mm is only two or three moves in 50,** so its size is uncertain. The refusals differ because the errors also change what looks blocked.
- Starts 0 to 49, 100 to 149, 200 to 249 and 300 to 349 have been used. Use new ones for the next measurement (`--first 400`).
- **Not covered:** things hidden behind others, something taken for another thing, errors that stay the same at every look, heights, and
  real pictures. An error that stays the same is the worst of these, because looking again wouldn't help.

### Crooked books at the edge of the table (2026-12-27)

**Only history now:** books don't go to the edge any more. What it says about the agent still holds.

- **Grading the agent found this, not the arm checks.** On starts 800 to 807 it got 8 of 16, because the textbook got stuck at the edge. It had
  nothing to do with the eyes. A push can leave a book 5 to 10 degrees crooked, and in line with it the hand hit the table's edge.
- **The hand may come in straight,** since it pinches from above and below (`flat.pinch`). But then 3 of 150 books fell off the table.
- **When a book falls:** if its front hangs 2 degrees or more too high and its middle is near the edge. The front drops when the fingers
  open, and the jolt carries the book over. Leaning sideways doesn't matter. `Mover._would_fall_off` holds the rule, measured on 432 books.
- So the book is pulled back during the swing, levelled if needed (`Planner.level`), and otherwise **laid down again instead of let go of**.
- **Measured, three tries each:** 230 of 238 books stood up, against 224 before. One fell off either way, so it can still happen.
- **What didn't help:** starting with both fingers flat against a crooked book. It fell off more often and ended up no straighter.
- **Still open:** in about 1 of 10 agent runs the heavy textbook can't be stood up, because it drags and won't come back from the edge. The arm
  says so. Straightening it better while pushing is the thing to try next. Right in front of an arm's base it can't be pinched either.
- **The agent after this:** 10 of 12 on new starts with the simulated arms (900 to 905; both misses are the textbook in start 903),
  10 of 10 on full desks (1000, 1001) and 16 of 16 with fake arms (1000 to 1007). Also used: 700 to 707 and 800 to 807. Next: `--first 1100`.
- **The notebook never got out of the rack** on full desks (starts 800, 801, 1000, 1001). The reasons given then were wrong. It was the seeing
  error: see "The turned rack" below. The loose grading had called those runs right.

### The turned rack, the heavy textbook, one fork and one napkin (2026-12-28)

- **Nothing could be taken out of the rack since step 7, and no check noticed.** The slots are 1.5 mm wider than what stands in them, on each
  side, and things are seen 4 mm off. So the notebook seemed to be stuck in the wood, and no way out looked clear: 0 of 12 on a tidy desk, with the
  rack turned or not. `check_grips.py` uses exact eyes, where it always worked. Now what is seen in the rack is lined up with its slot
  (`Eyes._lined_up`), since the arms know where the furniture is. How far along the slot stays uncertain. 12 of 12 after that, and with two loose
  things on the desk 11 of 11 where there was room to lay it down (13 refused, naming what was in the way).
- **New since then: the notebook can get stuck in a hand,** because nothing goes back into the rack. It happened in 1 of 4 agent runs on full desks (start
  1202, "I need to study") and in none of the 24 single moves, so why is not known. The agent asked the person to take it. Look at this first.
- **Lesson:** a check with exact eyes says nothing about what the agent can do. Try new skills with `Eyes(env, OFF, TURNED)`.
- **The rack** was turned 90 degrees and pushed back to the wall (`RACK`, `RACK_TURN`), at the owner's request. That cost the row on
  `back_left` one place: it has three now. The clear patches in `layout.py` were calculated again for this.
- **The textbook** got stuck because the arm acted on a seeing error made while the book still lay flat, and pushed crooked books with too little
  table left. Now it looks again after the swing and after every push, and pushes aside or back first if needed (`flat.next_shove`).
  Same 110 starts (100 to 209), three tries: 97 before, 110 after. New starts 400 to 459: 58 of 60, the other two refused before
  touching, because the book lay right in front of an arm's base.
- **Cutlery** is pulled straight up out of its cup, laid down like a book, and can be picked up again lying. What went wrong on the way:
  - It crept 12 mm in the fingers. MuJoCo's soft contacts did that, and friction made no difference. `firm` in `shapes.py` fixed it.
  - Opening the fingers all the way dropped it, and a spoon rolled over. Now they open by a crack and slide out (`A_CRACK`).
  - Ways to lay it down were chosen without checking that the arm could get there from where it was (`_find_room(joints)`).
  - After one piece is out the others lean up to 14 degrees, and two can be caught at once (`_caught_too`, by the gap of the fingers).
- **A napkin** is slid off the stack with both fingertips until it sticks out over the front edge, pinched there and laid down
  (`napkins.py`). Paper is given a friction of 0.4 and fingertips have 1.0. That difference is what leaves the others on the stack.
- **The stack has to be low and near the front edge.** Set back, a napkin tips over the front of its own stack and falls off the table. Too
  high, and the wrist hits it while the hand pinches a flat book further along. That made books fail that had worked before.
- **The back left corner** is now at (-0.31, -0.62). Further back, the hand only gets there by dipping to 9 cm on the way.
- **The agent on new starts:** 16 of 16 (fake, 1100 to 1107), 10 of 10 (fake, full desks, 1100 and 1101), 6 of 6 (simulated, 1100 to 1102), and 9 of 10
  (simulated, full desks, 1200 and 1201). The miss: the textbook couldn't get into the row past the novel, maybe because the row is a place shorter.
  Those were before the rack could be used. After it, "I need to study" on full desks (1200 to 1203): the notebook got in front of the person in 2 of 4,
  and such a desk takes 5 to 9 minutes. Next: `--first 1300`.
- **Step 7 again, starts 400 to 449:** 37 of 39 within three tries, 11 refused, 0 wrong claims, 0 bumped. Next: `--first 450`.
- **Limits:** the napkins are stiff like card, not cloth, and crumpling can't happen. A napkin on the table can't be picked up again, can't be passed
  across, and is too big for the bin. Cutlery can't go back into its cup. Each needs a spot of its own, and full desks seldom have one free.
  The handles are 6 to 8 mm thick, thicker than most real ones.
- `scripts/check_cutlery.py` measures both, with three loose things on the desk. On 24 new desks (220 to 243):
  cutlery 19 of 22, napkins 21 of 21, 5 refused, 0 wrong claims, 0 bumped. It prints NOT OK, because cutlery is just under the 90% it asks for. Two
  of the three misses were passed across and laid where the laptop kept the other arm away. Only laying it where the other arm can plan a grip
  was tried, and didn't help (10 of 12 against 11 of 12). Also used: 0 to 13, 50 to 61 and 200 to 211. Next: `--first 250`.
- **Two boxes that touch and are exactly parallel can crash MuJoCo 3.9.0** ("returned 9 contacts, expected at most 8"). It hit two napkins in the
  stack, and the planner when it imagined the notebook lying on the textbook. It would have ended a live demo. `contacts.py` catches that one error,
  tilts the shape by a hundred-thousandth of a radian and looks again. **Never call `mj_collision`, `mj_step1` or `mj_forward` directly** in
  `src/`. The napkins also differ by 0.3 mm in size.

### Pens, and books without the edge (2026-12-28)

The owner asked for two things: that single small things such as forks and pens can be picked up, and that a book is lifted without being pushed to the end
of the table.

- **Books are tipped up by both arms** (`tilting.py`, `TiltUp`). Both hands make a fist and press on the sides of the book near the top of the page, with twice its
  weight, and go up along a quarter circle. The bottom of the page stays on the table as a hinge. The book ends as it stands in the row, so the left arm takes
  it by its top end from there. For any other spot it is first laid on its long edge in a clear patch.
- **It needs room for a hand on both sides and for the book in front.** If that is missing, or the book lies where one arm can't reach, one hand first
  slides it over the table (`Mover._places_to_stand_up` finds the nearest place where everything works). Never over the edge.
- **What went wrong on the way:**
  - The arms turned the book about a line that was 8 to 10 mm off, because they see it a few mm wrong. That lifted it off the table. Now they work
    out from their own fists and the tilt of the book where the hinge really is, at 30 and 60 degrees, and aim 5 mm too low (`SINK`).
  - It was let go of at 78 degrees and fell. Now it is straightened by looking, and laid down again if that fails. It is never dropped.
  - A thin notebook (15 mm) slipped out when the hands leaned 50 degrees, because then only the corner of a fist touches it. `Tilt.slips` rules that
    out. Pressing harder didn't help.
  - **Pushed books used to jam now and then,** and the cause was guessed wrong before (see step 5: rising helped, but only by luck). A pushing hand gives way by
    2 degrees, so the fingers face down and press the book onto the table: 60 N forwards gave 60 N down. Now the fingertips lean 8 degrees
    forwards (`LEAN` in `flat.py`). In a comparison, 10 of 12 pushes went all the way at once. The other 2 had less of the
    rise at the start, so that is kept too.
  - A plan that only just works fails in reality. So the arc must work with the fists 8 mm off, and the way on with the book 5 mm off (`ENDS_UP_OFF`).
- **Measured, one try each, eyes 4 mm and 2 degrees off, one book on a tidy desk:** 48 of 48 (starts 510 to 557), 9 mm off at most.
  `check_grips.py --flat`, exact eyes: 40 of 40, the notebook included. Those 48 are from before the last changes to pushing. With the final code:
  12 of 12 (560 to 571).
- **The price: room.** On messy desks (three tries) 7 of 12 with three other loose things (60 to 71), and 6 of 12 with five (80 to 91). All 11 others were refused
  before anything was touched, each naming one thing to move, which the agent can do. The old way got 12 of 13 on desks like that, because it needed
  only one hand's room. With the final code and four loose things: 9 of 12 (100 to 111), 2 refused, and 1 pushed a little
  and then refused. Used so far: 20 to 111 and 460 to 571.
- **Pens and pencils are three things of their own now** (`pencil`, `blue_pen`, `red_pen`). They and the cutlery can be picked up again when they lie on the table.
  Either flat side of a pen may be up.
- **What went wrong with pens:**
  - Opened by a fixed crack, the fingers jammed on a steep pen and dragged it 5 cm. The crack now depends on how steep it still is (`_crack`).
  - The last pen in a cup leans up to 24 degrees and sits lower, so the fingertips would hit the rim. It is gripped higher now (`_above_rim`).
  - The pencil cup stood too close to the wall for some turns of the hand. It is at x = -0.34 now.
  - A* found no way out of the corner that it did find going in, so it now tries both ends (`Planner._around`). A pen or fork may tilt 40 degrees on the
    way, instead of 20, because it weighs next to nothing.
  - The passing place in the middle was so close to the laptop that the palm touched it. It is 4 cm further left. That was also why passed cutlery failed.
- **Emptying the pencil cup, all three pens in any order:** 33 of the 35 pens tried got to their spot (12 cups), partly on the desks that were used to fix it.
- **`check_cutlery.py`, three other loose things, 24 new desks** (260 to 283), three tries: forks, spoons and knives 42 of 42 (22 out of the cup, 20 from the table), pens 43 of 44, napkins 16 of 18.
  12 more were refused before touching. It prints NOT OK for the napkins: one landed on the foot of something and leaned, and one was 20.5 mm off where 20 is
  allowed, which the arms took for right. That is the first wrong claim at the usual seeing error. The one pen crept in the fingers and popped out. Next: `--first 284`.
- **Other checks:** step 7 on starts 450 to 499: 36 of 38 within three tries, 12 refused, 0 wrong claims. Next: `--first 500`.
- **The agent on new starts:** 16 of 16 (fake, 1300 to 1307), 5 of 5 (fake, full desk, 1300), 5 of 6 (simulated, 1300 to 1302) and 5 of 5 (simulated, full desk, 1310).
  The miss was the grading and not the arms, most likely: `check_agent.py` read the end result through the arms' own slightly wrong eyes. Doing the same moves 12 more
  times put the bottle in its place every time. Now it grades the real positions. With that: 8 of 8 (simulated, 1302 to 1305). Older simulated grades have the same flaw.
  On the full desk it was told "no room because of the mug" and moved the mug first, and it put a pencil out for studying by itself. The notebook didn't
  get out of the rack there. Next: `--first 1320`.

### The camera, and wrong reasons (2026-12-29)

Found while filming the demo: in 4 of 5 runs the agent sent the camera to `back_right`, and was told that the arm couldn't reach it.

- **It could reach.** That spot has two places, one behind the other. The camera has to face the user, so the hand opens towards the wall and is
  20 cm wide that way: at the back place it hits the wall, and at the front one the laptop's screen. The middle has room, and
  the planner never tried it. Now it does, after the two others (`L.places_on`).
- **Measured, same 16 messy desks, usual seeing error, three tries** (starts from 600, those with a camera): to `back_right` 0 of 4 before and 4 of 4 after, to the
  other three back spots 12 of 12 both times. Of all 144 combinations of 12 small things, 6 spots and 2 starting sides, planned only, those with the camera to
  `back_right` were the only 2 that failed. All 144 work now.
- **The arm gave the wrong reason,** because it kept the first one it found: "can't reach" for one place, when something that can be moved was in the way at
  the other. The agent can't act on that. Now a reason that names something wins (`_more_use`), also when a thing would have to be passed across.
- **The notebook could no longer leave the rack once a book was put away. Fixed the same day.** The first book went to the place in the row right beside
  the rack, and then no hand fits between them: 0 of 12, against 24 of 24 with a book anywhere else in the row. Now (`L.row_places`) the first of
  one or two books goes half a step right of the middle and the second to the far left, so that the notebook **and** the back left corner stay free.
  With three books on the desk they are packed from the left. Two books and then the notebook, with real moves: 8 of 8.
  Three books fit in 2 of 6 orders of arrival with the row to themselves, exactly the same ones as with the old order. The tallest has to come last.
- **Seen once, not explained:** in "I need to study" on desk 5 the agent moved the pencil cup beside the eraser, and the hand then couldn't get away with the pencil because
  of a blue pen. Doing nearly the same moves again without the agent didn't repeat it, with the old code or the new.
- **All checks on starts that nothing was tuned on:** step 7 (500 to 549) 36 of 37 within three tries, 13 refused, no wrong claims. `check_cutlery.py` (284 to 291) 39 of 39, 1 refused, and
  it prints OK. That is only 7 napkins, so it doesn't undo the 16 of 18. The agent: 16 of 16 (fake, 1320 to 1327), 5 of 6 (simulated, 1320 to 1322) and 10 of 10 (simulated, full desks,
  1320 and 1321). The miss: the textbook and the bowl were in each other's way at dinner in 1322. Its moves go the same way with the old code.
  With the final code: step 7 (550 to 599) 35 of 36 within three tries, 14 refused, no wrong claims. Next: agent `--first 1330`, eyes `--first 600`, cutlery `--first 292`.
- `outputs/demo.mp4` is the demo film, made with `ask.py --save` on desks 3, 3 and 4 **before** this fix.

### Both arms at the same time (2026-12-29)

Asked for by the owner. Their idea: an arm avoids the middle while the other one is there, and each arm gets its next job when it is done.

- **How it works** (`traffic.py`, `together.py`). `Together.do(moves)` deals out a list. Each arm's job runs in a thread of its own, but
  only one thread ever runs, and all of them wait for the same tick. So the same start gives the same result.
- **The first claim wins.** The whole move is turned into balls that cover the arm and its load (`Sweep`). An arm only starts if these stay 3 cm clear of
  all that the other still has to sweep. What lies behind the other arm is free again.
- **The agent's `move` tool takes a list now.** Asking the language model after each move would cost seconds each time.
- **Order:** same thing or same spot stays in order. What goes in front of the person may not jump the queue, because books need room there.
- **Alone, as before (`Mover.put`):** flat books, the row, the laptop, napkins, and whatever went wrong once.
- **What only showed up on a full desk with the agent** (start 1330), after all the short tests had passed:
  - An arm waited forever for one that stood still with something in its hand. Now it plans around an arm that stands still, and gives
    up if that fails. No wait lasts longer than 2 minutes.
  - When both waited for each other, the hand that had just laid the iPad down gave in and stayed there. Same cure.
  - An arm couldn't leave the back left corner, because rising straight up folded it. Now it leaves from lower down
    if there is no way from the top (`Planner._across`). That one was older than the two arms.
  - With these three, the agent's dinner list there went from 5 of 11 moves to 11 of 11.
- **MuJoCo's `mj_geomDistance` answers 0 for some meshes that are 4 to 8 cm apart.** Don't trust it alone (`check_together.py`).
- **Measured with `check_together.py`,** same list and order, against arms that take turns. Six desks with the final code (120 to 125): 628 s instead of 820, 37 of 42
  moves instead of 36, no contact, never closer than 1.3 cm (over 5 cm on five of the six), no wrong claims. Twelve desks before the three
  fixes above (100 to 111): 1692 s instead of 2051, 75 of 84 instead of 76, no contact. So about a fifth less time, between 6 and 47% from desk to desk. Next: `--first 130`.
- **The agent, final code unless it says otherwise:** 5 of 5 on a full desk with the simulated arms (1330, the desk these faults were fixed on). Before the fixes, 16 of 16
  (fake, 1330 to 1337) and 6 of 6 (simulated, 1330 to 1332). One flaw in the 5: it said the napkin was there, but it lay just off its spot. Next: `--first 1340`.
- **All the older checks are OK with the final code.** Step 7 (600 to 649): 41 of 41 within three tries, 9 refused. `check_cutlery.py` from 292: OK, napkins 7 of 7.
  Next: eyes `--first 650`, cutlery `--first 300`.
- **The clock gains next to nothing.** The simulation stands still while an arm plans, and planning takes about as long as moving. So the
  live demo doesn't get faster, only a film or a real robot. Planning the next move while the arms are moving is the thing to do next.
- **Why the gain isn't half:** up to half of the time goes into moves that need both arms anyway, such as books, and the rest is often on one side of the table.

### The last skills (2026-12-30)

- **Stacking books** (`stacking.py`): both arms carry a flat book between them. `on_novel` and so on are spots for the agent. Starts 12 to 23: stacked 11 of 11, taken off 11 of 11,
  1 refused, no wrong claims. Next: `check_stacking.py --first 24`.
- **The charger** (`plugging.py`): a power strip with one real pair of holes. The right arm lines the pins up and pushes in steps of 4 mm until the strip lights up; if stuck, it feels around.
  12 of 12 in, 12 of 12 out. Next: `check_plugging.py --first 12`. The spot is `power_strip`.
- **The tape measure** (`measuring.py`): a real sliding hook on a spring. Both hands pull it out and close in on the thing, and the answer is the tape's own reading.
  13 of 14 right, 4 refused, no wrong readings. Next: `--first 38`. It only works around the middle, where both arms reach, and not for round things.
  A hook that misses the thing once gave a false 0.4 cm, so that is checked now.
- **Handing over in mid-air** (`passing.py`): cutlery and pens only. One arm holds the thing out level, at an angle, and the other takes its free end. 42 of 43 on desks with three other loose things
  (0 to 47), 5 refused. About 20 s instead of 42. Next: `check_passing.py --first 48`. If no way is found, it is set down in the middle as before.
  - The other hand's grip is chosen by whether it can **set the thing down at its spot** from there. Before, it caught everything and then got stuck.
  - Something held near one end sags 1 to 3 degrees, so its far end touches the table first. `Mover._sags` works out by how much. A rougher estimate left a spoon stuck in the
    right hand in one of three film runs, while `check_passing.py` still said 22 of 22. A check with few tries doesn't show a fault like that.
- **The agent has four tools:** `look`, `move`, `switch_lamp` and `measure`.
- **The lamp never lit up in any picture before.** `model.light(name).active` is a copy. The button and the check were right, but the light stayed off. Use `model.light_active[id]`.

### The messy desk and all the instructions (2026-12-30)

- **Twelve more things:** plate, phone, sticky notes, stapler, TV remote, wallet, earbuds, lip balm, reading glasses, crumpled paper, an empty wrapper, an apple. All have a grip from their shape, and held for
  5 s with either arm. The plate is held by its rim like the bowl, with no training. It has a raised edge; a flat plate would give the fingers nothing.
- **`TableScene()` is now the messy desk** (`messy_desk`, `left_lying`): one or two books, six other things and two pieces of rubbish, about where people leave them (`L.USUALLY`), and only 2.2 cm
  apart at least. `lived_in_desk` and `random_start` are the old ones, still used by some checks. Seeds therefore give other desks than before.
- **Measured on those:** `check_eyes.py`, starts 650 to 689: 27 of 30 at the first try, 30 of 30 within three, 10 refused naming what is in the way, no wrong claims, nothing bumped. Next: `--first 690`.
  The new things alone, exact eyes: 18 of 24, the other 6 refused.
- **`check_ten.py`** has nine of the ten instructions, each on a small desk where the right answer is clear. "Stop" doesn't go through the agent and is in `tests/`.
  Fake arms (1400, 1410 to 1412): all right except "Put my stuff away", 0 of 4. A general rule about asking didn't change that, so it was taken out again.
  Simulated arms (1420): 7 of 9, once the grading let a calculator stay where it already lay in front of the person. The misses were that one, and the novel that couldn't be brought back. That case again on 1419 to 1423: 4 of 5; in the fifth the agent asked which of two things was meant.
  Next: `--first 1430`.
- **The agent on the messy desk, simulated arms** (`check_agent.py --full --sim`): 4 of 5 on start 1430 and, after the plate was fixed, 5 of 5 on 1431. Next: `--first 1432`.
- **A plate hangs steeper in the hand than worked out** (18 degrees, not 12). The arm took that for slipping, looked again, and said the plate had fallen over. Now it only asks whether the fingers still
  have it (`_let_it_droop`). 15 of 15 plates and 8 of 8 bowls after that, 7 refused.
- **Older checks with this code:** `check_cutlery.py` (308 to 319) 46 of 46, 2 refused. `check_together.py` (130 to 132): 388 s instead of 482, no contact, 17 of 27 moves either way, because the desk is
  fuller. `check_reach.py --desk` OK. Next: cutlery `--first 320`, together `--first 133`.

### The film (2026-12-31)

- **What the owner wants:** things that look like the ones in the clip they like (see step 11), his dishes, a stack of textbooks (linear algebra, calculus, physics) and one final film.
  The clip is LIBERO, so also a simulation. Its bowl, plate and ramekin are in Google Scanned Objects.
- **Physics keeps its own simple shapes.** `scripts/blender_models.py` stretches each model over the box of the thing that the arms held (`SCANS`), or builds it (`MADE`). So
  the picture can't show a grip that didn't happen. `--plain` shows the simple shapes.
- **Labels, covers and screens are ours** (`scripts/draw_labels.py`). Real textbook covers are protected.
- **Six new objects** (`FOR_THE_FILM`): `linear_algebra`, `physics`, `calculus`, `black_bowl`, `ramekin`, `cookie_box`. They are kept out of the random desks (`POOL`), so older seeds still give the same desks.
  Held for 5 s by either arm: 8 of 8 each.
- **`FILM_DESK` in `scene.py` is set out by hand** (`ask.py --film`). Say so when showing the film. What was learned about where things can start:
  - A book taken off a stack is first laid down on the table, and needs free room to the **left**, because only the left arm serves the row. With the stack at y = -0.17 it failed in 3 of 3
    runs with the agent; at y = 0.06 to 0.10 all three books got to their places in 3 of 3 tries. Each book takes up to two minutes of planning.
  - Nothing behind a stack of three: the right arm got in there and not out again.
  - Next to an arm's base (0.16, 0.43) a small thing can't be reached.
- **The look: a plain simulator, only the things look real** (owner, 2026-12-31). The first version looked like a photo, and the owner found that too realistic. They pointed at the clip from step 11
  and at https://x.com/mhamilton3141/status/2135079455919911369, and wanted the original view: the `user` camera of `scene.py`. The photo look is still there with `--studio`.
- **Blender:** about a second for a picture of 1920 x 1080 (9.5 s with `--studio`). It carries on where it was stopped. `make_film.py` adds the words and the credits.
- **The notebook isn't on the film desk.** In four runs with it, the agent put two books beside the rack, and then no arm could get it out: 0 of 4. See "Weak spots fixed afterwards".
- **Runs without it** (`ask.py --film --seed 5` to `8`): three finished everything, one got stuck with calculus in both hands. After an interrupted carry, the hand that held the book
  counted as something in the way, so no place to put it was ever good enough. `test_stop_on_the_way_from_a_stack_to_the_row` covers it. `outputs/final.mp4` is seed 6,
  recorded before that was fixed. `outputs/final_small.mp4` is the same film in 8 MB, for a phone or a post.
- **`outputs/demo_2026.mp4` is the newest film** (1 min 48 s, 10 MB, owner's request after the weak spots were fixed): an opening, the whole job, the agent's own answer, the recovery clip and the credits, joined by
  `make_film.py --opening --answer --recovery`. It is `ask.py --film --seed 21`, 16 of 16 moves at the first go, picked from four runs (21 to 24). 23 finished too. In 22 and 24 books stayed out, because the agent put
  the calculator on `table_left` first, where the arms want to lay the first book down.
- **Run one Blender at a time:** 0.7 s a picture, against 2.5 s with three sharing the graphics card.
- **`outputs/recovery.mp4`** shows a failed first try: random messy desk 661, calculator to `back_right`, one of the 3 in 30 that `check_eyes.py` finds from start 650. It is a direct command, without the agent,
  it stands still for two seconds where the hand lands on the calculator (`make_film.py --hold`), and its captions were written by hand.
- **The scans and the Sketchfab models ask for credit** (CC BY 4.0). It is in `models/CREDITS.md`, the README and the end of the film. Name them in a post too.

### The final evaluation (2026-12-31)

- `check_ten.py --sim --first 1430`, two starts each, run once with the final code: the five hidden instructions 10 of 10, the other nine 16 of 18. Next: `--first 1440`.
- Both misses are "Put my stuff away": the agent didn't ask. In one of them (start 1430) the arms said that the mug had fallen over. Both are explained in the next part.
- All 444 tests passed with that code. The table is in `docs/walkthrough.md`.

### Weak spots fixed afterwards (2026-12-31)

- **"Put my stuff away" is asked about now.** `PROMPT` has a rule for requests about only some of the things, or only what is theirs. 13 of 13 wordings right, some to ask about and some to act on; `check_ten.py --first 1440`
  18 of 18 with fake arms; that instruction 3 of 3 with simulated arms (1442 to 1444). The rule was written with it in mind.
- **The mug never fell.** Seen a few millimetres off, the calculator was under its edge, and it was left leaning 12 degrees. Anything over 10 counted as fallen. Now `Arms.came_down_on` feels a push from below before
  letting go, and the arm keeps hold and looks again. Things that lean less than 45 degrees are called leaning. How far a thing shifts or turns in the hand was tried first and gave false alarms.
- **A hand got stuck between the book it had put down and the rest of the stack,** and blocked ten moves. The stack was 0.3 mm away but looked 6 mm inside the hand, so no way out was clear.
  `Planner.back_up` no longer counts loose things that are right beside the hand, because what is beside it isn't above it.
- **"No free place to put the book down first"** blamed the laptop, which nobody can do anything about. Now it names what blocks the most places (`_most_in_the_way`).
- **Still open: the notebook on the film desk,** out of the rack in 2 of 8 runs (`--film`, seeds 11 to 14, twice), and only one of those also got the books off their stack. With something on `back_left_corner`, two books take the places up to the rack, and no hand fits between. Advice in the description of
  that spot changed nothing (the corner was filled in 8 of 8), so it was taken out again. To try: let the row move a book over when the rack is needed.
- **Checked with the final code:** all 447 tests. The nine instructions 9 of 9 with simulated arms (1445). Stacking 6 of 6 and 5 of 5, 1 refused (24 to 29).
  Next: ten `--first 1446`, stacking `--first 30`.
  Single moves (721 to 750, before the last change, which only concerns cups that are carried with something in them): 21 of 22 within three tries, 8 refused, no wrong claims. 700 to 720 are used too.
- **Neighbours bumped, old code and new alike:** `check_eyes.py` starts 710 and 726 (the wrapper, near `back_left_corner`) and `check_stacking.py` start 27 (the cookbook). Not looked into yet. Next: eyes `--first 751`.
- **Traps:** `Eyes._mistake` takes its shift along the table, not along the object. `check_eyes.py` starts its own six processes, so don't run several at once.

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
- The bowl is 15 cm wide and the fingers open 8 cm, so it is held by its rim. That works since 2026-12-27.

## The work table: what the owner wants next (2026-12-25)

**Objects:** laptop, mouse, water bottle, gum pack, notebook, a cup of pencils and pens, eraser, calculator,
iPad, lamp, candle, digital camera, chip bag, stack of napkins, a cup with fork, spoon and knife, two more
books, tape measure, charger. The table stands flush against a wall.

**The skills they asked for** all work now, apart from cloth: see "The last skills", and "Pens, and books without the edge" for single forks and pens.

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

- **Perception is slightly wrong, as on a real robot:** done in step 7.
- **Grips found, not written by hand:** done in step 5.
- **Targets:** 18 of 20 for each of the first five objects (not yet counted that way for the bowl), placed within 3 cm and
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

- **A push with large files can fail with error 401.** `git -c http.postBuffer=52428800 push origin main` got it through.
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

    uv run pytest                              # 447 tests, about 40 minutes; or in six parts, see below
    uv run python scripts/check_reach.py       # step 1, 15 s
    uv run python scripts/check_reach.py --desk # step 4, 20 s
    uv run python scripts/check_moves.py       # step 2, 30 s
    uv run python scripts/check_pick.py        # step 3, about a minute; add --tries 4 for a better answer
    uv run python scripts/check_pick.py --pass # objects passed across, three minutes
    uv run python scripts/check_grips.py       # step 5, 30 s; also with --desk (a minute) and --flat (seven minutes, or --tries 1)
    uv run python scripts/check_agent.py       # step 6, a minute; also --sim and --full (both together: 6 minutes). Uses the owner's plan
    uv run python scripts/check_eyes.py        # step 7, two minutes; --off 8 --turned 4 for larger errors
    uv run python scripts/check_cutlery.py     # step 8, two minutes: cutlery and pens, one at a time
    uv run python scripts/check_together.py    # step 9, four minutes for 3 desks; both arms at once against taking turns
    uv run python scripts/check_containers.py  # several things in the tub and bin, a minute
    uv run python scripts/check_stacking.py    # step 8, about a minute each: also check_plugging.py, check_measuring.py and check_passing.py
    uv run python scripts/check_ten.py         # step 10, a minute; with --sim five. Uses the owner's plan

All tests in six parts at once, about 10 minutes, in Git Bash from the project folder (results in `outputs/tests/`, not in git):

    mkdir -p outputs/tests; P=.venv/Scripts/python.exe
    $P -m pytest --collect-only -q -p no:cacheprovider | grep "::" | tr -d '\r' > outputs/tests/ids.txt
    for k in 0 1 2 3 4 5; do (
      mapfile -t ids < <(awk "NR%6==$k" outputs/tests/ids.txt)
      $P -m pytest -q --tb=short -p no:cacheprovider "${ids[@]}" > outputs/tests/part_$k.txt 2>&1
    ) & done; wait; tail -qn 1 outputs/tests/part_?.txt

If `uv` isn't found, use `.venv/Scripts/python.exe`.
Each check script ends with `STEP n OK`, `GRIPS OK` or `CONTAINERS OK`. Results so far are in `docs/measurements.md`.
Lint with `uv run ruff check .` and `uv run ruff format .` before committing.
