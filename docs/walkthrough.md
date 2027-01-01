# How Ancilla works, and what it can't do

You type "I have a linear algebra exam tomorrow". Two simulated robot arms clear the desk, keep the right book out,
throw the rubbish away and turn on the lamp. This page explains how, what was measured, and what the results do **not** show.

## One instruction, from words to motion

1. **Claude looks.** It gets a list in words: what is on the desk, a fact about each thing ("an empty drink can"), and which named
   spot it is on. It gets no picture and no coordinates.
2. **Claude decides.** It answers with moves such as `can -> trash_bin`. It has four tools: look, move, switch the lamp, and measure.
   It never controls a joint.
3. **Ordinary code works out how.** Which arm, where to grip (worked out from the shape), how to turn the thing so that it ends up
   facing the right way, and the shortest clear path (A*). The whole trip is planned before a hand touches anything.
4. **The arms move, and check.** Did the fingers close on something? Is it still held? Did it land in the right place? The arms see everything about
   4 mm and 2 degrees wrong on purpose, as a real camera would. If something fails they look again, up to three times.
5. **Claude hears how it went,** with a reason in words: "can't get to the phone because of the bowl". It then moves the bowl first, or asks.

The split is the main idea: a language model is good at "what goes where, and why" and bad at millimetres. Normal code is the other way round.

## Results

Each number is from random desks that nothing was adjusted on, with the usual seeing error, unless it says otherwise. The real positions
in the simulator were judged, not what the arms claimed.

| What | Result |
|---|---|
| One thing moved on a messy desk, at the first try | 27 of 30 |
| The same, within three tries | 30 of 30 (10 more were refused before touching, naming what was in the way) |
| Seeing errors twice as large, first try and within three | 30 and 34 of 44 |
| Forks, spoons, knives and pens, one at a time | 46 of 46, 2 refused |
| Handed over in mid-air | 42 of 43, 5 refused |
| Books stacked, and taken off again | 11 of 11 and 11 of 11, 1 refused |
| Charger plugged in, and pulled out | 12 of 12 and 12 of 12 |
| Tape measure within its tolerance | 13 of 14, 4 refused |
| Both arms at once, against taking turns | about a fifth less time, no contact |
| Final test: five instructions kept hidden until the end, twice each | 10 of 10 |
| Final test: nine of the ten planned instructions, twice each | 16 of 18 |

The final test ran once, with the simulated arms. The table shows that run. What was fixed afterwards is listed below it. Its desks are small, with three to six loose things. Each rule checks what has to
be true at the end, not whether everything was perfect. In both dinner runs, for example, the first place for the knife had no room, and the agent found another.
The tenth instruction, "Stop", doesn't go through the agent and has tests of its own.

| Instruction | Right | Hidden until the end |
|---|---|---|
| I need to study | 2 of 2 | |
| Set up dinner | 2 of 2 | |
| Clear the table | 2 of 2 | |
| Throw out the garbage | 2 of 2 | |
| I have a calc test tomorrow | 2 of 2 | |
| A toddler is visiting | 2 of 2 | |
| My head hurts | 2 of 2 | |
| Put the novel away / Wait, I'm not done with that | 2 of 2 | |
| Put my stuff away | 0 of 2 | |
| Can you move that a bit over there? | 2 of 2 | yes |
| My phone is about to die | 2 of 2 | yes |
| It's getting dark and I want to finish my novel | 2 of 2 | yes |
| Would the calculator fit in an 8 cm wide pocket? | 2 of 2 | yes |
| I just want to eat my apple in peace, off something clean | 2 of 2 | yes |

The parts that are weaker:

- "Put my stuff away" was meant to make the agent ask what is meant, and it put loose things at the back instead: 0 of 2 in the final test and 0 of 4 before. **Changed afterwards:** it has a rule now
  for requests about only some of the things. It then asked 3 of 3 times on new starts. That rule was written with this very instruction in mind, so it says less than the final test does.
- In one of those two runs the arms said that the half-full mug had fallen over. It hadn't. The calculator was a few millimetres closer than it looked, so the mug was set down on its edge and leaned
  12 degrees. **Changed afterwards:** an arm now feels when something pushes up against what it holds, and doesn't let go there.
- The notebook often can't be got out of the rack once two books stand beside it. On the film's desk that worked in 2 of 8 runs.
- Two tries for each instruction is a small number: 10 of 10 doesn't mean that it always works. The hidden ones were also written by the same assistant that wrote the code.

## Hard questions

**Is this a real robot?** No. All of it runs in MuJoCo, a physics simulator. The film is drawn afterwards in Blender from the recorded motion:
the movement is what the simulation did, the looks were added.

**Does it see through a camera?** No. It is told where things are, with random errors added. Things hidden behind others, or mistaken for something
else, are not covered, and neither is an error that is the same at every look. That is the biggest gap to a real robot.

**Would it work on a real arm?** Not as it is. The arm model uses Franka's published weights, but the simulated table is rougher than wood, real things
bend and vary, and touch is much cleaner in simulation.

**Did it learn this?** No robot learning was used. The arm skills are rules and planning. Claude was not trained for this; it reads what is
on the desk and decides. That makes failures explainable, but every new kind of object or skill needs thinking about.

**Did you give it the answers?** No. The expected layouts are only used for grading, and a test checks that they are not in what Claude
reads. It has no access to the project's files.

**Why is it slow?** Planning. The simulation stands still while an arm plans, and a full desk takes several minutes. The film leaves those pauses out
and is sped up.

**What happens when it fails?** It says so, with a reason, and never claims success from the plan alone: each result is checked. At the
usual error it was wrong twice that we know of, both times about a napkin that lay just outside its spot. Napkins have been removed since.

**Is the desk in the film random?** No, it was set out by hand so that the arms have room to work. The notebook was left out on purpose: with it, the arms
put two books beside the rack and then could not get it out, in 4 of 4 runs at the time. The [film](https://github.com/axavn/ancilla/raw/main/docs/demo.mp4) is one of four runs with the final code. Two of those finished everything.
In the other two, books stayed out, because the agent put the calculator where the arms wanted to lay the first book down. The numbers above are from random desks.
