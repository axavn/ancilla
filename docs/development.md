# Development

Every script, the checks, and how the film is made. Run them from the project folder.

## Look around

```sh
uv run python scripts/view_scene.py           # live 3D window; drag to turn, scroll to zoom
uv run python scripts/view_scene.py --seed 3  # a different random start
uv run python scripts/view_scene.py --save    # pictures into outputs/
uv run python scripts/draw_layout.py          # picture with every spot labelled
uv run python scripts/draw_objects.py         # picture of every object, with its name
uv run python scripts/drive.py                # live: type "mug dish_tub" or "laptop table_right", press space to stop
uv run python scripts/drive.py --save         # a video of four objects being moved, into outputs/
```

## Tests

```sh
uv run pytest                 # 447 tests, about 40 minutes
uv run ruff check .
uv run ruff format --check .
```

## Checks

These measure how well each skill works, on random desks. `check_agent.py`, `check_ten.py` and `check_setup.py agent` ask Claude, so
they use a little of your Claude plan.

```sh
uv run python scripts/check_reach.py         # what each arm can reach (15 s)
uv run python scripts/check_reach.py --desk  # can a hand get to everything on 24 crowded desks? (20 s)
uv run python scripts/check_moves.py         # arrival error and stopping distance (30 s)
uv run python scripts/check_pick.py          # 92 random pick and place tries (a minute)
uv run python scripts/check_pick.py --pass   # objects that have to be passed across (three minutes)
uv run python scripts/check_grips.py         # lift every object and hold it for 5 s (30 s)
uv run python scripts/check_grips.py --desk  # move every object on a full desk (a minute)
uv run python scripts/check_grips.py --flat  # put away books that lie flat (seven minutes)
uv run python scripts/check_containers.py    # several things in the tub and the bin (a minute)
uv run python scripts/check_agent.py         # grades the agent, with fake arms (a minute)
uv run python scripts/check_agent.py --sim   # the same, with the simulated arms (two minutes)
uv run python scripts/check_eyes.py          # does looking again help when it sees things slightly wrong? (two minutes)
uv run python scripts/check_cutlery.py       # cutlery and pens, one at a time (a minute)
uv run python scripts/check_together.py      # both arms at once: do they stay apart, and is it faster? (four minutes)
uv run python scripts/check_stacking.py      # stacks books and takes them off (a minute)
uv run python scripts/check_plugging.py      # the charger and the lamp (a minute)
uv run python scripts/check_measuring.py     # the tape measure (a minute)
uv run python scripts/check_passing.py       # cutlery and pens handed over in mid-air (a minute)
uv run python scripts/check_ten.py           # all the instructions, with fake arms (a minute). --sim for the simulated ones
uv run python scripts/check_setup.py agent   # asks Claude one question through your Claude plan
```

## The film

`ask.py --save` also writes down where everything was, 25 times a second, into `outputs/takes/`. Blender draws that again with better
light and detailed 3D models. The motion is the recorded one, and each model is stretched to the size of the thing the arms really held.

    uv run python scripts/get_models.py     # 3D scans and models, 190 MB, into models/ (not in git)
    uv run python scripts/draw_labels.py    # the covers, labels and screens that we made ourselves
    blender -b --factory-startup -P scripts/blender_render.py -- outputs/takes/final.npz outputs/real/final.mp4 --speed 5 --samples 32
    uv run python scripts/make_film.py outputs/takes/final.npz outputs/real/final outputs/final.mp4 --speed 5 --words "what was asked"

A picture of 1920 x 1080 takes one to two seconds on an RX 6600 XT, or 9.5 with `--studio`, which looks like a photo. It can be stopped and carried on.
The scans are from Google Scanned Objects (CC BY 4.0, by Google Research), the calculator is by Niilo Poutanen and the
cutlery by Okayest (Sketchfab, CC BY 4.0), and the other models are from Poly Haven (CC0). `models/CREDITS.md` names each one. What no free model was found for (phone, soda can, books and some more) is built in
`scripts/blender_models.py`. The textbooks have covers of our own, since real ones are protected.
