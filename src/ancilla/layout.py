"""Where everything is. Plain numbers only, so the agent can use the spot names without the simulator.

Positions are in metres from the middle of the table top, seen from the user's chair:
    x  towards the user        y  to the user's right        z  up from the table top
"""

from dataclasses import dataclass

TABLE_SIZE = (1.0, 1.8, 0.05)  # depth, width, thickness
TABLE_HEIGHT = 0.8  # table top above the floor
WALL_X = -TABLE_SIZE[0] / 2  # the wall touches the back edge of the table

# The arms are bolted to the table, one at each end, facing each other.
ARMS = ("left", "right")
ARM_BASE = {"left": (0.05, -0.65), "right": (0.05, 0.65)}

# Side by side at the back. Each belongs to the arm beside it, so an object that starts on the wrong side
# is passed across the middle, unless the far arm can just reach the nearest quarter of the tub. For both arms to reach both, they would have to stand at about
# x = -0.10, right where things are passed.
TUB_CENTRE = (-0.30, -0.105)
TUB_SIZE = (0.20, 0.20, 0.12)  # depth, width, height
BIN_CENTRE = (-0.30, 0.10)
BIN_RADIUS, BIN_HEIGHT = 0.085, 0.20
CONTAINERS_FRONT = TUB_CENTRE[0] + TUB_SIZE[0] / 2  # nothing may start behind this line


@dataclass(frozen=True)
class Spot:
    """A named place the agent can choose. The hand always comes straight down on it."""

    name: str
    position: tuple[float, float, float]  # the surface an object rests on, or the rim it drops past
    arms: tuple[str, ...]  # arms that must be able to reach it
    description: str

    @property
    def is_container(self) -> bool:
        """Things are dropped into the tub and the bin, and set down everywhere else."""
        return self.position[2] > 0


SPOTS: dict[str, Spot] = {
    spot.name: spot
    for spot in (
        # In front of the user: things they are about to use.
        Spot("table_left", (0.30, -0.22, 0.0), ("left",), "in front of the user, to the left"),
        Spot("table_centre", (0.30, 0.0, 0.0), ARMS, "right in front of the user"),
        Spot("table_right", (0.30, 0.22, 0.0), ("right",), "in front of the user, to the right"),
        # Beside the user: close by but out of the way.
        Spot("left_side", (0.36, -0.46, 0.0), ("left",), "close by on the left, out of the way"),
        Spot("right_side", (0.36, 0.46, 0.0), ("right",), "close by on the right, out of the way"),
        # The back row: things put away.
        Spot("back_left_corner", (-0.32, -0.60, 0.0), ("left",), "put away at the back, far left"),
        Spot("back_left", (-0.32, -0.35, 0.0), ("left",), "put away at the back, on the left"),
        Spot("back_right", (-0.32, 0.35, 0.0), ("right",), "put away at the back, on the right"),
        Spot("back_right_corner", (-0.32, 0.60, 0.0), ("right",), "put away at the back, far right"),
        Spot("dish_tub", (*TUB_CENTRE, TUB_SIZE[2]), ("left",), "tub, only for dirty dishes"),
        Spot("trash_bin", (*BIN_CENTRE, BIN_HEIGHT), ("right",), "bin, only for things being thrown away"),
    )
}


# Where one arm sets something down for the other to pick up, best first. "middle" is not in SPOTS because
# it has to stay clear: the agent never gets to choose it.
PASSING = ("middle", "table_centre")
PLACES = SPOTS | {"middle": Spot("middle", (-0.05, 0.0, 0.0), ARMS, "for passing things between the arms")}


def release_points(spot: str) -> list[tuple[float, float, float]]:
    """Where the hand may go to put something on a spot: its middle, or for the tub the middle of each quarter.

    Anything standing in the middle of the tub would leave no room beside it. Quarters hold four things.
    """
    x, y, z = PLACES[spot].position
    if spot != "dish_tub":
        return [(x, y, z)]
    dx, dy = TUB_SIZE[0] / 4 - 0.004, TUB_SIZE[1] / 4 - 0.004  # the walls are 8 mm thick
    return [(x + i * dx, y + j * dy, z) for i, j in ((-1, -1), (1, 1), (-1, 1), (1, -1))]


def opening(spot: str) -> float:
    """Radius of the biggest circle that fits through the top of the tub or the bin."""
    return BIN_RADIUS if spot == "trash_bin" else min(TUB_SIZE[:2]) / 2


def is_inside(spot: str, position) -> bool:
    """Is this point inside the tub or the bin?"""
    (x, y, z), (cx, cy, rim) = position, SPOTS[spot].position
    if not 0 <= z < rim:
        return False
    if spot == "trash_bin":
        return (x - cx) ** 2 + (y - cy) ** 2 < BIN_RADIUS**2
    return abs(x - cx) < TUB_SIZE[0] / 2 and abs(y - cy) < TUB_SIZE[1] / 2


# Objects start somewhere in this rectangle (x range, y range), but not right beside an arm's base:
# an arm can't fold up tightly enough to reach down next to itself.
START_AREA = ((0.10, 0.42), (-0.46, 0.46))
TOO_CLOSE = 0.30


def can_start_at(x: float, y: float) -> bool:
    (x0, x1), (y0, y1) = START_AREA
    clear = all((x - bx) ** 2 + (y - by) ** 2 >= TOO_CLOSE**2 for bx, by in ARM_BASE.values())
    return x0 <= x <= x1 and y0 <= y <= y1 and clear
