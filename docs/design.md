# Design

What each file does, and why things are built the way they are. For the idea behind it all, start with the
[walkthrough](walkthrough.md).

## Where things are

| File | What it holds |
|---|---|
| `src/ancilla/layout.py` | Sizes, positions and the named spots. Plain numbers with no simulator code, so the agent can use it. |
| `src/ancilla/shapes.py` | Helpers that write MuJoCo shapes: a simple one for physics and a nice one for looks |
| `src/ancilla/objects.py` | Everything the arms may one day pick up: size, weight, looks, and how it should sit |
| `src/ancilla/grips.py` | Works out how to hold an object from its shape |
| `src/ancilla/flat.py` | Plans how to stand up a book that lies flat |
| `src/ancilla/lamp.py` | Turns the desk lamp on and off by pressing its button |
| `src/ancilla/stacking.py` | Carries a flat book between both hands, onto another one or off it |
| `src/ancilla/plugging.py` | Plugs the charger in by feel, and pulls it out |
| `src/ancilla/measuring.py` | Measures something with the tape measure, with both hands |
| `src/ancilla/passing.py` | Hands cutlery and pens from one arm to the other in mid-air |
| `src/ancilla/takes.py` | Records where everything was, so that Blender can draw it again |
| `scripts/blender_render.py`, `blender_models.py` | Run inside Blender: draw a recording, and dress its things in detailed models |
| `src/ancilla/upright.py` | Plans how to turn a book upright for the row, and back |
| `src/ancilla/both_hands.py` | Carries the open laptop with both arms |
| `src/ancilla/furniture.py` | How the laptop, the lamp and the rack are built |
| `src/ancilla/scene.py` | Puts it all together: Menagerie's two arms, the work table, the wall and random starts |
| `src/ancilla/reach.py` | Inverse kinematics: finds joint angles that put a hand somewhere without hitting anything |
| `src/ancilla/paths.py` | Plans the way there: lift, the shortest clear way across (A*), come straight down |
| `src/ancilla/contacts.py` | Keeps the simulator from stopping when two boxes touch exactly parallel |
| `src/ancilla/arms.py` | Drives the motors along the plan, notices when an arm is blocked, and handles Stop |
| `src/ancilla/traffic.py` | Keeps the arms apart when both are at work: works out the space a movement sweeps through, and who may go |
| `src/ancilla/together.py` | Deals out a list of moves: whichever arm is free gets the next one it can do |
| `src/ancilla/eyes.py` | What the arms see: where everything is, but slightly wrong |
| `src/ancilla/mover.py` | Picks an object up, puts it down, checks each stage, and explains failures in plain words |
| `src/ancilla/desk.py` | What the agent can see and do, facts about each object, and fake arms to try it with |
| `src/ancilla/simdesk.py` | The same for the simulated arms |
| `src/ancilla/agent.py` | The agent: its instructions, its four tools, and Stop |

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
- **The iPad and the notebook stand 8.8 cm apart in the rack, at right angles to the wall, and are about equally tall.** Open fingers reach 6.7 cm
  out from what they grip, and the palm is 20 cm wide, so it would hit a neighbour that stood higher.
- **Pens and cutlery stick out of their cups by 2.3 cm at most.** The palm is 3.6 cm above the grip point, so
  longer ones would stop the hand from taking the whole cup.
- **The lamp's switch is on its cord.** The lamp hangs over its own base, where no hand fits.
- **The lamp is judged by its light.** A real button goes down 3 mm under the closed fingertips, and that switches the light. If it doesn't, the push has failed.
- **Everything with a home starts there, and nine or ten of the other 28 things are left lying about,** where people tend to leave them: a book or two,
  six other things and two pieces of rubbish. All of them at once would leave no room for a hand. The lamp stays put, and the laptop only moves when both arms carry it.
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
- **A flat book is stood up by both arms, right on the table.** The fingers can't get under it. So each hand makes a fist, and the two press
  on its sides near the top of the page and go up along a quarter circle. The bottom of the page stays on the table, so the book turns like a
  hatch on its hinges. If there is no room for both hands where it lies, one hand first slides it over the table, never over the edge.
- **The hands look where the hinge really is.** The arms see the book a few millimetres off, and turning it about the wrong line lifts it off
  the table or drags it. So they check twice on the way up how far the book has turned, and correct the rest of the circle.
- **A pen is gripped higher the more it leans.** A leaning pen sits lower in its cup, and at the usual height the fingertips would hit the rim.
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
- **A fork is pulled straight up out of its cup, then laid down by tipping it over its end,** like a book. It is let go of by
  opening the fingers only a crack. Opened all the way they dropped it, and a spoon rolled over.
- **The bowl is held by its rim,** one finger inside. It droops about 10 degrees until its wall lies flat against the fingertips, and the
  plan takes that into account.
- **The arms never read the real positions.** They get what `eyes.py` reports, which is off by a few millimetres and different at each look.
  Only what stands in the rack is lined up with its slot, because the arms know exactly where the furniture is.
  Only the checks see the truth, so a move can't count as a success because the arm thinks so.
- **A grip has to work at both ends.** How an object is held decides how it can be put down, so before
  moving, the planner pretends the object is already in the hand and looks for a way down to the spot.
- **Success is judged by looking, not by assuming.** After each stage the code checks the simulated world:
  did both fingers catch the object, is it still in the hand, is it within 2 cm of the spot, the right way up and facing the right way?
- **Nothing is picked up until the spot is known to be free and reachable.**
- **Stop never opens the fingers,** so whatever is being carried stays held.
- **Both arms work at once, and the first to claim a space has it.** Before an arm starts a move, the space that all of it sweeps
  through is worked out, elbows and load included. It only starts if that is clear of everything the other arm still has to do, or
  else takes another job or waits. "Stay out of the middle if somebody is there" was the first idea, but elbows also meet elsewhere.
- **If the other arm stands still, there is no point in waiting for it.** Then the way is planned around it where it stands.
- **The agent hands over its whole list at once,** and ordinary code gives each arm its next job. Asking the language model after every
  move would leave an arm standing still for seconds each time.
- **Some moves still need the whole table:** flat books, the row and the laptop. The other arm then goes back to rest.
- **The agent has four tools, look, move, switch_lamp and measure, and nothing else.** It can't read files, so it can't see the right answers,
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
- **The tape measure gives its own reading.** A real hook slides out on a spring, and what it shows is what the agent hears, never the simulator's exact size.
- **The charger is pushed in until the strip lights up.** Hands are off by a millimetre or so, and the holes are only a little wider than the pins, so if it gets stuck, it feels around.
- **In mid-air, the second hand takes the end that lets it put the thing down.** Choosing whichever end was easiest to catch left it unable to lay the fork flat.
