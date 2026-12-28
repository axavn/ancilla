# Ancilla

Two simulated Panda arms organize a table from plain-English instructions. A language model picks
which object goes to which named spot. Ordinary code moves the arms.

**Status:** steps 1 to 7 of 10 are done. Say "I need to study", and Claude looks at the desk and decides what goes where. The
arms do it, one at a time: they pass things across if they have to, set them down facing the right way, lay books flat to
be read, stand them upright in a row when they are put away, and check that it worked. The laptop is carried by both arms, and the bowl by its rim.
The arms see everything slightly wrong, as a real robot would. When a grab fails they look again and retry, and if that doesn't help
the agent is told why and tries something else. Only the napkins can't be picked up yet.

The plan, decisions and next steps are in [HANDOFF.md](HANDOFF.md).

## Set up

Install [uv](https://docs.astral.sh/uv/), then run these in this folder:

    uv sync
    uv run python scripts/get_robot.py     # downloads the arm, 34 MB, from MuJoCo Menagerie

## Run

    uv run python scripts/ask.py                             # live: type what you need. Enter or space stops the arms
    uv run python scripts/ask.py --save "I need to study"    # saves a video into outputs/ (two minutes)
    uv run python scripts/ask.py --fake "I need to study"    # only shows what the agent decides (10 s)
    uv run python scripts/view_scene.py            # live 3D window; drag to turn, scroll to zoom
    uv run python scripts/view_scene.py --seed 3   # a different random start
    uv run python scripts/view_scene.py --save     # pictures into outputs/
    uv run python scripts/draw_layout.py           # picture with every spot labelled
    uv run python scripts/draw_objects.py          # picture of every object, with its name
    uv run python scripts/check_reach.py           # step 1: what each arm can reach (15 s)
    uv run python scripts/check_reach.py --desk    # step 4: can a hand get to everything on 24 crowded desks? (20 s)
    uv run python scripts/drive.py                 # live: type "mug dish_tub" or "laptop table_right", press space to stop
    uv run python scripts/drive.py --save          # a video of four objects being moved, into outputs/
    uv run python scripts/check_moves.py           # step 2: arrival error and stopping distance (30 s)
    uv run python scripts/check_pick.py            # step 3: 92 random pick and place tries (a minute)
    uv run python scripts/check_pick.py --pass    # step 3: objects that have to be passed across (three minutes)
    uv run python scripts/check_grips.py           # step 5: lift every object and hold it for 5 s (30 s)
    uv run python scripts/check_grips.py --desk    # step 5: move every object on a full desk (a minute)
    uv run python scripts/check_grips.py --flat    # step 5: put away books that lie flat (a minute)
    uv run python scripts/check_containers.py     # step 3: several things in the tub and the bin (a minute)
    uv run python scripts/check_agent.py           # step 6: grades the agent, with fake arms (a minute)
    uv run python scripts/check_agent.py --sim     # step 6: the same, with the simulated arms (two minutes)
    uv run python scripts/check_eyes.py            # step 7: does looking again help when it sees things slightly wrong? (two minutes)
    uv run python scripts/check_setup.py agent     # asks Claude one question through your Claude plan
    uv run pytest

Everything with the agent needs a Claude sign-in (`claude auth login`) and uses a little of your plan's usage
limit. Leave `ANTHROPIC_API_KEY` unset: that key would be billed instead of using the plan, so the agent refuses to start.

## Where things are

| File | What it holds |
|---|---|
| `src/ancilla/layout.py` | Sizes, positions and the named spots. Plain numbers with no simulator code, so the agent can use it. |
| `src/ancilla/shapes.py` | Helpers that write MuJoCo shapes: a simple one for physics and a nice one for looks |
| `src/ancilla/objects.py` | Everything the arms may one day pick up: size, weight, looks, and how it should sit |
| `src/ancilla/grips.py` | Works out how to hold an object from its shape |
| `src/ancilla/flat.py` | Plans how to stand up a book that lies flat |
| `src/ancilla/upright.py` | Plans how to turn a book upright for the row, and back |
| `src/ancilla/both_hands.py` | Carries the open laptop with both arms |
| `src/ancilla/furniture.py` | How the laptop, the lamp and the rack are built |
| `src/ancilla/scene.py` | Puts it all together: Menagerie's two arms, the work table, the wall and random starts |
| `src/ancilla/reach.py` | Inverse kinematics: finds joint angles that put a hand somewhere without hitting anything |
| `src/ancilla/paths.py` | Plans the way there: lift, the shortest clear way across (A*), come straight down |
| `src/ancilla/arms.py` | Drives the motors along the plan, notices when an arm is blocked, and handles Stop |
| `src/ancilla/eyes.py` | What the arms see: where everything is, but slightly wrong |
| `src/ancilla/mover.py` | Picks an object up, puts it down, checks each stage, and explains failures in plain words |
| `src/ancilla/desk.py` | What the agent can see and do, facts about each object, and fake arms to try it with |
| `src/ancilla/simdesk.py` | The same for the simulated arms |
| `src/ancilla/agent.py` | The agent: its instructions, its two tools, and Stop |

## Choices, and why

- **The arm is MuJoCo Menagerie's Franka Panda,** which uses the weights Franka publishes for each part. It
  replaced robosuite's, whose weights were stand-ins. We change two things about it: its motors take a raw
  torque, because `arms.py` works out how hard to push, and its fingers squeeze with 20 N instead of 2.
- **The motors are told the weight of what they carry,** as on a real Panda. Without that, the 900 g textbook
  made the whole hand sag by 0.7 degrees.
- **The planner checks the fingers both closed and open while carrying.** Open fingers can pass either side of
  a mug's rim that closed ones would land on.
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
- **The desk is arranged like photos of real home desks:** the laptop set back and turned towards the chair, a lamp
  in the back corner, tidy things along the edges, and open table in front of the user.
- **The iPad and the notebook stand 8.8 cm apart in the rack and are about equally tall.** Open fingers reach 6.7 cm
  out from what they grip, and the palm is 20 cm wide, so it would hit a neighbour that stood higher.
- **Pens and cutlery stick out of their cups by 2.3 cm at most.** The palm is 3.6 cm above the grip point, so
  longer ones would stop the hand from taking the whole cup.
- **The lamp's switch is on its cord.** The lamp hangs over its own base, where no hand fits.
- **Six things have a home, and seven of the other sixteen are scattered about.** All of them at once would leave no
  room for a hand. The lamp stays put, and the laptop only moves when both arms carry it.
- **The back and side spots hold two small things each,** 15 cm apart, or one big one.
- **No shelves.** Reaching into a low shelf was by far the tightest move. Things are put away in a flat
  row at the back instead, so every spot is reached from straight above.
- **Objects never start within 30 cm of an arm's base.** An arm can't fold up enough to reach there.
- **Every object says how it should sit:** which side is up, and which side points away from the user. The grip, the turn
  of the hand and the final check all follow from that one line, so a new object needs no code of its own.
- **Books lie flat where they are used, and stand upright in a row when put away, spines to the user.** No hand can turn a book
  a quarter from above. So the arm pinches its end from the side and swings it over its bottom end, using the table.
- **The places in the row are 8.8 cm apart,** because the hand has to fit between the books. Two books often stand two places apart.
- **The laptop is pressed between two hands.** Fingers can't get under it. Both arms follow one plan on one clock, or they would
  drift apart halfway and drop it.
- **Laying a book flat needs a trick too.** The hand can't lower a book all the way,
  because the palm is wider than the book is tall. It tips the book over its spine to about 24 degrees, then lets go.
- **A flat book is stood up at the edge of the table.** The fingers can't get under it, so the arm pushes it until it
  sticks out, pinches it there from the side and swings it up. Then it can be picked up like anything else.
- **Hollow objects are rings of small boxes in the physics.** MuJoCo fills in the hollow of a mesh,
  so a mesh bowl would behave like a solid lump.
- **"Half full" is a fact about the mug, not simulated liquid.** The coffee is only for looks.
- **Lift, cross, come down.** The hand crosses the table at least 30 cm up, along the shortest way that A* finds around what
  is there.
  Before the arm sets off, the crossing is checked for bumps every 2 degrees, with 2 cm to spare.
- **Everything is held near its top.** The palm is only about 4 cm above the grip point, so a lower grip would
  hit the object. Held above its middle, it also hangs steadily.
- **Grips come from the shape.** Rays from both sides show what the two fingertips would touch. The can works from any
  side, the mug is gripped away from its handle, and books across their thickness, without anyone writing that down.
- **The bowl is held by its rim,** one finger inside. It droops about 10 degrees until its wall lies flat against the fingertips, and the
  plan takes that into account.
- **The arms never read the real positions.** They get what `eyes.py` reports, which is off by a few millimetres and different at each look.
  Only the checks see the truth, so a move can't count as a success because the arm thinks so.
- **A grip has to work at both ends.** How an object is held decides how it can be put down, so before
  moving, the planner pretends the object is already in the hand and looks for a way down to the spot.
- **Success is judged by looking, not by assuming.** After each stage the code checks the simulated world:
  did both fingers catch the object, is it still in the hand, is it within 2 cm of the spot, the right way up and facing the right way?
- **Nothing is picked up until the spot is known to be free and reachable.**
- **Stop never opens the fingers,** so whatever is being carried stays held.
- **Arms take turns.** Before one moves an object, the other goes back to rest.
- **The agent has two tools, look and move, and nothing else.** It can't read files, so it can't see the right answers,
  which are only in `check_agent.py`. It names an object and a spot, never a position. The start of every conversation
  checks that it was given no other tool.
- **The agent's instructions name no object.** They say how to decide, not what goes where, and a test keeps it that way.
- **Fake arms first.** They follow the same rules but move things at once, so trying the agent takes 8 seconds and not 30.
- **Stop doesn't go through the agent.** It freezes the arms first and cuts the agent off second.
- **Our own motor control.** It is about 20 lines in `arms.py`, so what the arm does is
  readable, and Stop is checked before every 2 ms physics step.
- **Stop forgets the old plan.** Resuming only allows new commands, so nothing moves unexpectedly. If a book was half tipped
  over, the next command first tips it back the way it came.
- **MuJoCo is held at 3.9.0,** the version every check was run on.

## Known limits

- **The agent** put everything where the owner's answer key wants it in 24 of 24 tries with fake arms and 12 of 12 with the
  simulated ones, on random starts that nothing was tuned on, before books stood upright. Those are two instructions and five objects, and the
  bowl wasn't graded then because the arms couldn't lift it. The other instructions were only tried a few times, on full desks, and there only
  the rules that always hold were checked: nothing but rubbish in the bin, nothing but dishes in the tub.
- After the books and the laptop were added, it was graded again on new starts: 16 of 16 with fake arms, 8 of 8 with the simulated
  ones, and on full desks 10 of 10 with fake arms and 20 of 20 with simulated ones. One of those was "right" but not tidy: asked to set up for studying, it laid
  out the textbook first, which left no room to turn two other books upright. They stayed loose, and it said so.
- The agent has moved the laptop in only two graded runs. Often there is no room for it.
- One book from a random start reached the row 24 of 24 times. With three out at once in a tight arrangement, 5 of 6 orders worked;
  in the sixth the last book found no room beside two taller ones.
- Carrying the laptop needs grip: it holds with a friction of 0.6, and slips at 0.4.
- The first version kept the pills beside the person at dinner in 3 of 10 tries. A general rule about guessing fixed that.
  Claude can answer differently each time, so a small chance of a wrong choice remains.
- **Seeing slightly wrong** (typically 4 mm along x and y, and 2 degrees) was measured on 50 new messy desks. 14 moves were refused before
  anything was touched. Of the other 36, 32 worked at the first attempt and 35 within three, with a new look each time. On 50 other desks it
  was 39 and 41 of 43. With no error, 37 of 40. At this error the arms never claimed a success that wasn't one.
- With twice the error it was 27 and 32 of 37, then 30 and 34 of 44. The laptop was bumped once, and once a can that stood 2.2 cm off was
  called right, where 2 cm is allowed.
- Those errors are random and only in place and direction. Real cameras also miss things, mix them up, or are wrong the same way every time,
  and then looking again wouldn't help. The agent is still told what each object is.
- The bowl: 10 of 11 moves on an empty table and 16 of 18 on messy desks, measured with exact positions. The rest were refused.
- **The agent with these eyes:** 10 of 12 on new starts, and 10 of 10 on full desks, where the grading is loose. Both misses were the heavy
  textbook. When it ends up crooked at the edge of the table, the arm sometimes can't stand it up. It lays it down again and says so.
- About 1 in 240 flat books still falls off the table while it is being stood up. No arm can pick it up from the floor.
- Step 4 asked whether a hand can come straight down on every object, not whether it can hold it. On 24 random
  desks it could for 300 of 312 objects. The other 12 stood too close to a loose neighbour, and
  nothing was out of reach for any other reason. The napkins are too wide for the fingers, so there the
  open hand only had to get just above them.
- The weights of the new objects are typical values, not measured ones. The chip bag and napkins are stiff, the pens and
  cutlery are one piece with their cups, the charger has no cable or socket yet, and the lamp doesn't light up.
- All 20 things with a grip were held up for 5 seconds without slipping by more than a millimetre. On full, lived-in desks
  18 of 20 moves worked, and the other 2 were refused before anything was touched. That is one try for each object, so not
  enough to say how reliable any single one is. (An earlier version, with three tries each: 53 of 60, 7 refused.)
- Books lying flat, up to 10 degrees askew: 40 of 40 were stood up and moved. That was on an otherwise empty table.
- **Laying books down and standing them up relies on a rough table top.** With a friction of 0.5, which is closer to paper on
  wood, only 27 of 40 of those moves worked, because books slid while being laid on the side spots.
- Since things also have to face the right way, moving was measured again with one try each: 149 of 149 worked where
  the spot was free, and the other 19 were refused. The larger numbers below are from before. A book lying flat needs
  more room than one standing, so it is refused more often on a full table.
- How close to the right direction depends on the object: the mug's handle may be up to 50 degrees off and was at most
  18, a book up to 20 and was at most 7.
- All of this was measured with Menagerie's arm and the wall in place.
- Step 2 was measured with empty hands, an empty table and one arm moving at a time: 72 of 72 moves
  arrived, at worst 0.12 mm off. The motors know the simulated arm's exact weight, which a real arm never
  would, so a real one would be less accurate.
- Stop is not literally instant. In 87 random stops the hand needed at most 0.30 s and 1.3 cm to come
  to rest (typically 0.22 s and 0.4 cm).
- Step 3 was measured from 444 random starts: 368 with one arm (`--tries 4`) and 76 where the object had to
  be passed across (`--pass`). Whenever the spot was free the move worked: 412 of 412. The other 32 were
  refused before anything moved, because another object stood on the spot or right beside it. Nothing was
  dropped or bumped, and the arm's own verdict was never wrong. The worst landing was 8.2 mm from the spot
  (it was 5.0 mm with robosuite's arm), because objects creep in the fingers while carried.
- Those tries move one object each. Filling a container was tested apart, with `check_containers.py --tries 4`.
  The tub took the mug, pill bottle and can 24 of 24 times, all still standing. The bin took all three only
  4 of 24 times, and otherwise truthfully said there was no room left for the third.
- There is no camera or vision. The arms get the simulator's positions with random errors added. Most numbers below and above are from
  before that, with exact positions.
- Loose books start lying flat, at most 20 degrees askew. Turned more than 25, they can't be pushed to the edge of the table.
- On messy desks a flat book reached the row at the first try in 7 of 13 cases. The rest were refused, nearly all naming what is in
  the way, and the agent cleared that and tried again. It takes about 50 seconds for each book.
- Asked to set up for studying on a full desk, the agent doesn't always get the notebook or laptop in front of you, because
  something is in the way or the left arm can't lay the notebook in the middle. It says so when that happens.
- Objects must be standing, except books, which may also lie flat. Anything else that has fallen over is reported, not
  picked up. The iPad can't be picked up when it lies flat, because it is too thin to stand by itself.
- A failed move is tried at most three times, and only if a hand had already gone for the object.
- This runs on Windows 10 with an AMD GPU. One early run, before the switch to Menagerie's arm, saved an
  all-black picture, never repeated and not explained. The scripts stop if it happens.
