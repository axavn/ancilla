# Handoff

Read this first when picking the project up in a new session. It holds what the code and README don't:
the goal, the decisions already made, the plan, and the traps. Update it at the end of every step.

**Last updated:** 2026-12-28, after the bowl's grip and step 7: the arms see things slightly wrong, look again and try again.

## Where things stand (2026-12-28)

- **Everything up to and including step 7 is committed and pushed** on the branch `books-and-laptop`. It is not merged into `main`,
  which still ends at step 6.
- **Step 7 is done and nothing is half-finished.** The owner has been asked what comes next and hasn't answered: fix the notebook
  on full desks (Claude's pick, because studying is one of the two main demos) or start step 8.
- **The owner is trying the demo themselves:** `uv run python scripts/ask.py`, with `--seed 3` for another desk. It was tried on 2026-12-28
  on seed 0: "Throw out the garbage" in the live window, and "Can you clean this up?" as a video (7 of 7 moves). If they report something
  odd, ask for the seed and what they typed. The errors in what the arms see are the same for the same seed, but the agent may choose differently.
- **Questions waiting for the owner:**
  - Which hard skill gets RL? Claude suggests the charger.
  - Where does a half-full mug go at dinner? See "What step 6 settled".
  - A smaller chip bag and a 13 cm bowl, so that they fit in the bin and the tub? See "What step 5 settled".
- **Known weak spots, worst first:** the notebook never gets to the middle on full desks, the heavy textbook sometimes can't be stood
  up at the edge, and about 1 in 240 flat books falls off the table. All three are under "Crooked books at the edge of the table".
- The owner also wants more objects on the desk later (see step 11).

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
| 8 | Hard skills, one at a time; each one that works is given to the agent | **next** |
| 9 | Both arms moving at once, and handover in mid-air (setting down in the middle already works) | |
| 10 | All ten instructions, final evaluation, video and write-up | |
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
  except the napkins. The bowl is wider than the fingers open too, so it is held by its rim (see below).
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
- **The row has four places, 8.8 cm apart** so that the hand fits between. The second book usually skips one, so two books stand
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
- **Weakest now: the notebook, on full desks.** Asked to set up for studying, the agent never got it out of the rack to the middle (starts 800,
  801, 1000, 1001). The left arm can't lay it in the centre, the iPad beside it is in the way, and it can't be passed across. The bowl is no
  longer the reason. Such a desk takes up to 5 minutes, and the loose grading calls it right.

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

    uv run pytest                              # 287 tests, about 18 minutes; or in six parts, see below
    uv run python scripts/check_reach.py       # step 1, 15 s
    uv run python scripts/check_reach.py --desk # step 4, 20 s
    uv run python scripts/check_moves.py       # step 2, 30 s
    uv run python scripts/check_pick.py        # step 3, about a minute; add --tries 4 for a better answer
    uv run python scripts/check_pick.py --pass # objects passed across, three minutes
    uv run python scripts/check_grips.py       # step 5, 30 s; also with --desk and --flat, a minute each
    uv run python scripts/check_agent.py       # step 6, a minute; also --sim and --full (both together: 6 minutes). Uses the owner's plan
    uv run python scripts/check_eyes.py        # step 7, two minutes; --off 8 --turned 4 for larger errors
    uv run python scripts/check_containers.py  # several things in the tub and bin, a minute

All tests in six parts at once, about 4 minutes, in Git Bash from the project folder (results in `outputs/tests/`, not in git):

    mkdir -p outputs/tests; P=.venv/Scripts/python.exe
    $P -m pytest --collect-only -q -p no:cacheprovider | grep "::" | tr -d '\r' > outputs/tests/ids.txt
    for k in 0 1 2 3 4 5; do (
      mapfile -t ids < <(awk "NR%6==$k" outputs/tests/ids.txt)
      $P -m pytest -q --tb=short -p no:cacheprovider "${ids[@]}" > outputs/tests/part_$k.txt 2>&1
    ) & done; wait; tail -qn 1 outputs/tests/part_?.txt

If `uv` isn't found, use `.venv/Scripts/python.exe`.
Each check script ends with `STEP n OK`, `GRIPS OK` or `CONTAINERS OK`. Results so far are under "Known limits" in the README.
Lint with `uv run ruff check .` and `uv run ruff format .` before committing.
