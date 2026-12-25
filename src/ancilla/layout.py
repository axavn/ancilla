"""Where everything is. Plain numbers only, so the agent can use the spot names without the simulator.

Positions are in metres from the middle of the table top, seen from the user's chair:
    x  towards the user        y  to the user's right        z  up from the table top
"""

from dataclasses import dataclass

TABLE_SIZE = (1.0, 1.6, 0.05)  # depth, width, thickness
TABLE_HEIGHT = 0.8  # table top above the floor

# The arms are bolted to the table, one at each end, facing each other.
ARMS = ("left", "right")
ARM_BASE = {"left": (0.05, -0.55), "right": (0.05, 0.55)}

# Two-level shelves, open at the front (towards the user) and above the top board.
SHELF_CENTRE = {"left": (-0.36, -0.44), "right": (-0.36, 0.44)}
SHELF_SIZE = (0.24, 0.34)  # depth, width
SHELF_LEVELS = {"low": 0.02, "high": 0.30}  # height of each board's upper surface
SHELF_BOARD = 0.015  # board thickness

TUB_CENTRE = (-0.30, -0.12)
TUB_SIZE = (0.26, 0.24, 0.12)  # depth, width, height
BIN_CENTRE = (-0.30, 0.12)
BIN_RADIUS, BIN_HEIGHT = 0.09, 0.20


@dataclass(frozen=True)
class Spot:
    """A named place the agent can choose."""

    name: str
    position: tuple[float, float, float]  # the surface an object rests on (or drops through, for bins)
    approach: str  # "above": the hand comes straight down. "front": it reaches in from the user's side.
    arms: tuple[str, ...]  # arms that must be able to reach it
    description: str


def _shelf_spot(side: str, level: str) -> Spot:
    x, y = SHELF_CENTRE[side]
    approach = "above" if level == "high" else "front"
    return Spot(
        f"{side}_shelf_{level}",
        (x, y, SHELF_LEVELS[level]),
        approach,
        (side,),
        f"{level} level of the {side} shelf",
    )


SPOTS: dict[str, Spot] = {
    spot.name: spot
    for spot in (
        Spot("table_left", (0.30, -0.20, 0.0), "above", ("left",), "in front of the user, to the left"),
        Spot("table_centre", (0.30, 0.0, 0.0), "above", ARMS, "right in front of the user"),
        Spot("table_right", (0.30, 0.20, 0.0), "above", ("right",), "in front of the user, to the right"),
        Spot("left_side", (0.36, -0.42, 0.0), "above", ("left",), "close by on the left, out of the way"),
        Spot("right_side", (0.36, 0.42, 0.0), "above", ("right",), "close by on the right, out of the way"),
        _shelf_spot("left", "low"),
        _shelf_spot("left", "high"),
        _shelf_spot("right", "low"),
        _shelf_spot("right", "high"),
        Spot("dish_tub", (*TUB_CENTRE, TUB_SIZE[2]), "above", ARMS, "tub for dirty dishes"),
        Spot("trash_bin", (*BIN_CENTRE, BIN_HEIGHT), "above", ARMS, "bin for rubbish"),
    )
}

# Objects start somewhere in this rectangle (x range, y range), but not right beside an arm's base:
# an arm can't fold up tightly enough to reach down next to itself.
START_AREA = ((0.10, 0.42), (-0.36, 0.36))
TOO_CLOSE = 0.30


def can_start_at(x: float, y: float) -> bool:
    (x0, x1), (y0, y1) = START_AREA
    clear = all((x - bx) ** 2 + (y - by) ** 2 >= TOO_CLOSE**2 for bx, by in ARM_BASE.values())
    return x0 <= x <= x1 and y0 <= y <= y1 and clear
