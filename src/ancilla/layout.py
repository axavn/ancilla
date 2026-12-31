"""Where everything is. Plain numbers only, so the agent can use the spot names without the simulator.

Positions are in metres from the middle of the table top, seen from the user's chair:
    x  towards the user        y  to the user's right        z  up from the table top
"""

from dataclasses import dataclass
from math import cos, hypot, pi, radians, sin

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

# Arranged like the photos of real home desks we looked at: the laptop set back and turned towards the chair, the
# lamp leaning in from a back corner, tidy things along the edges, and open table in front of the user.
FIXED = ("lamp", "power_strip")  # this stays where it is; nothing picks it up
# x, y, turn. Near enough to the middle for both arms to take hold of it. 2 cm further back the screen touches the bin,
# 2 cm closer the left hand can't get behind a book that lies in front of the user, 2 cm to the right it can't be lifted.
LAPTOP = (0.0, 0.21, radians(-12))
USUAL_PLACE = "usual_place"  # the agent's name for it. Only the laptop can be put back where it belongs
LAPTOP_SIZE = (0.215, 0.304, 0.011)  # depth, width, thickness when shut: a 13-inch laptop
SCREEN_TILT = radians(20)  # how far the open screen leans back from upright
LAMP = (-0.40, -0.80)
LAMP_SWITCH = (-0.20, -0.82, 0.018)  # on its cord: the lamp hangs over its own base, where no hand fits
LAMP_BUTTON, LAMP_LIGHT = "lamp_button", "lamp_light"
BUTTON_TRAVEL = 0.003  # how far its button goes down
# Near the front right corner, right behind the place where the charger lives. Its sockets face the user.
STRIP = (0.292, 0.77)
STRIP_SIZE = (0.055, 0.24, 0.034)
STRIP_FACE = STRIP[0] + STRIP_SIZE[0] / 2
SOCKET = (
    0.80,
    0.017,
)  # y and height of the free one. A plug that lies on the table has to be lifted 3 mm for it
PLUG = 0.026  # from the middle of the charger to its face, where the pins begin...
PINS = 0.016  # ...and this is how long they are
CHARGER, POWER = (
    "charger",
    "power_strip",
)  # the only thing that can be plugged in, and the agent's name for where
MEASURING = "beside_it"  # where the tape measure is put down to measure something. measuring.py works out where that is
AT_SOCKET = "by_the_socket"  # where it is set down first: right in front, pins ahead
# Against the wall, right beside the tub, so that the table in front of it stays free (owner, 2026-12-28). It holds the iPad
# and the notebook on edge, with their ends towards the user, like two more books in the row beside it.
RACK = (-0.32, -0.28)
RACK_TURN = pi / 2  # anticlockwise from facing the user: the iPad's screen faces to the right
RACK_SIZE = (0.14, 0.25, 0.07)  # before it is turned
RACK_FLOOR = 0.006
# The two are about equally tall: the palm is so wide that it would hit a neighbour that stood higher.
RACK_SLOT = 0.044  # the slots are this far either side of its middle. Open fingers reach 6.7 cm out from what they grip


@dataclass(frozen=True)
class Footprint:
    """A rectangle on the table that is always taken."""

    x: float
    y: float
    depth: float
    width: float
    turn: float = 0.0

    def distance(self, x: float, y: float) -> float:
        """From a point on the table to the nearest edge, or 0 inside."""
        dx, dy, c, s = x - self.x, y - self.y, cos(self.turn), sin(self.turn)
        along, across = c * dx + s * dy, c * dy - s * dx
        return hypot(max(abs(along) - self.depth / 2, 0), max(abs(across) - self.width / 2, 0))


def _laptop_footprint() -> Footprint:
    (x, y, turn), (depth, width, _) = LAPTOP, LAPTOP_SIZE
    overhang = depth * sin(SCREEN_TILT)  # the screen leans out behind the keyboard
    return Footprint(
        x - overhang / 2 * cos(turn), y - overhang / 2 * sin(turn), depth + overhang, width, turn
    )


TAKEN = (
    _laptop_footprint(),
    Footprint(*RACK, *RACK_SIZE[:2], RACK_TURN),
    Footprint(*LAMP, 0.15, 0.15),
    Footprint(*STRIP, *STRIP_SIZE[:2]),
)


def _in_rack(slot: float) -> tuple[float, float, float, float]:
    """Where something stands in the slot this far from the middle of the rack: x, y, height and turn."""
    x, y = RACK
    return x + slot * cos(RACK_TURN), y + slot * sin(RACK_TURN), RACK_FLOOR, pi / 2 + RACK_TURN


# The pencil cup is 16 cm from the wall, so that the hand, which is 20 cm wide, has room whichever way a pen is turned.
CUP, PENCIL_CUP = (0.42, -0.83), (-0.34, 0.80)
CUP_FLOOR = 0.006  # what is in a cup stands on its bottom...
CUTLERY_OUT, PENS_OUT = 0.010, 0.018  # ...each piece this far to its own side. Cutlery has wide heads...
LEANS_IN_CUP = radians(5.5)  # ...and leans outwards against the rim


def _in_cup(side: float, cup=CUP, out: float = CUTLERY_OUT) -> tuple[float, float, float, float]:
    """Standing in a cup, against this side of it (radians)."""
    return cup[0] + out * cos(side), cup[1] + out * sin(side), CUP_FLOOR, side


# Things that always start tidy, in a place of their own: x, y, height of what they stand on, turn. Dinner things
# are in the front left corner, office things on the right. Everything else starts scattered in START_AREA.
HOMES: dict[str, tuple[float, float, float, float]] = {
    "ipad": _in_rack(RACK_SLOT),
    "notebook": _in_rack(-RACK_SLOT),
    "utensil_cup": (*CUP, 0.0, 0.0),
    "pencil_cup": (*PENCIL_CUP, 0.0, 0.0),
    "charger": (0.42, 0.80, 0.0, pi),
} | {
    # What can be taken out of the cups one at a time.
    "fork": _in_cup(0.5),
    "spoon": _in_cup(2.6),
    "knife": _in_cup(4.7),
    "pencil": _in_cup(pi / 3, PENCIL_CUP, PENS_OUT),
    "blue_pen": _in_cup(pi, PENCIL_CUP, PENS_OUT),
    "red_pen": _in_cup(5 * pi / 3, PENCIL_CUP, PENS_OUT),
}


@dataclass(frozen=True)
class Spot:
    """A named place the agent can choose. The hand always comes straight down on it."""

    name: str
    position: tuple[float, float, float]  # the surface an object rests on, or the rim it drops past
    arms: tuple[str, ...]  # arms that must be able to reach it
    description: str
    # Room for two small things: they go this far (x, y) either side of the middle. None means room for one.
    pair: tuple[float, float] | None = None
    angled: float = (
        0.0  # degrees: in the back corners, things are turned to face the chair and not straight ahead
    )
    put_away: bool = False  # things here are out of use: books stand up instead of lying open to be read
    any_way_round: bool = False  # nobody looks at things here, so it doesn't matter how they face
    # Where the middle of a book goes, measured from the middle of the spot. In the very centre of the table neither
    # arm can tip a book down flat, but the right arm can do it a little to the right, and the left arm as far to the
    # left. On the side spots, a book goes a little closer to the middle, so that a hand can get behind it later.
    book: tuple[float, float] = (0.0, 0.0)
    # Where books stand upright side by side: how far to the right of the middle each place is, filled in this order.
    row: tuple[float, ...] = ()
    row_of_two: tuple[float, ...] = ()  # and with no more than two books, these come first
    # For turning a book upright: which way its bottom end has to point, in degrees anticlockwise from the user.
    turn: float | None = None

    @property
    def is_container(self) -> bool:
        """Things are dropped into the tub and the bin, and set down everywhere else."""
        return self.position[2] > 0


SIDE, BACK = (0.0, 0.075), (0.075, 0.0)  # two things beside each other, or one behind the other
SMALL = 0.066  # objects that fit inside a circle of this radius can share a spot

# Books in the row are this far apart, middle to middle. An open finger reaches 6.7 cm out from the middle of the book it
# is letting go of, and the thickest book is 3.8 cm, so this leaves 2 mm beside the thickest neighbour.
# For half of the pairs of books that is still too tight a fit, and then the second goes half a step further.
ROW_STEP = 0.088

SPOTS: dict[str, Spot] = {
    spot.name: spot
    for spot in (
        # In front of the user: things they are about to use.
        Spot("table_left", (0.30, -0.22, 0.0), ("left",), "in front of the user, to the left"),
        Spot("table_centre", (0.30, 0.0, 0.0), ARMS, "right in front of the user", book=(-0.04, 0.05)),
        Spot("table_right", (0.30, 0.22, 0.0), ("right",), "in front of the user, to the right"),
        # Beside the user: close by but out of the way.
        Spot(
            "left_side",
            (0.36, -0.46, 0.0),
            ("left",),
            "close by on the left, out of the way",
            SIDE,
            book=(0.0, 0.05),
        ),
        Spot(
            "right_side",
            (0.36, 0.46, 0.0),
            ("right",),
            "close by on the right, out of the way",
            SIDE,
            book=(0.0, -0.05),
        ),
        # The back row: things put away.
        Spot(
            "back_left_corner",
            (-0.31, -0.62, 0.0),
            ("left",),
            "put away at the back, far left",
            BACK,
            angled=30,
            put_away=True,
        ),
        Spot(
            "back_left",
            (-0.32, -0.50, 0.0),
            ("left",),
            "put away at the back, on the left",
            BACK,
            put_away=True,
            # The first book used to stand right beside the rack, and then no hand could get the notebook out any more.
            # Two books leave room for that, and the first one also leaves the corner free. Three have to stand closer.
            row=(-ROW_STEP, 0.0, ROW_STEP),
            row_of_two=(ROW_STEP / 2, -ROW_STEP),
        ),
        Spot(
            "back_right",
            (-0.32, 0.35, 0.0),
            ("right",),
            "put away at the back, on the right",
            BACK,
            put_away=True,
        ),
        Spot(
            "back_right_corner",
            (-0.32, 0.60, 0.0),
            ("right",),
            "put away at the back, far right",
            BACK,
            angled=-30,
            put_away=True,
        ),
        Spot("dish_tub", (*TUB_CENTRE, TUB_SIZE[2]), ("left",), "tub, only for dirty dishes"),
        Spot("trash_bin", (*BIN_CENTRE, BIN_HEIGHT), ("right",), "bin, only for things being thrown away"),
    )
}


# Where one arm sets something down for the other to pick up, best first. They are not in SPOTS: the agent never
# gets to choose them. "middle" has to stay clear; "front_middle" is table_centre, used only in passing.
# The middle is 4 cm to the left, or the palm would touch the laptop when a hand picks up a pen there.
PASSING = ("middle", "front_middle")
PLACES = SPOTS | {
    name: Spot(name, position, ARMS, "for passing things between the arms", any_way_round=True)
    for name, position in (("middle", (-0.05, -0.04, 0.0)), ("front_middle", SPOTS["table_centre"].position))
}
PLACES[AT_SOCKET] = Spot(AT_SOCKET, (*HOMES[CHARGER][:2], 0.0), ("right",), "right in front of the socket")


# Places to turn a book upright, for the arm that fills the row. It takes hold of the top end from the side and swings it
# up over the bottom end, and then has to get it to the row past the rack. All 108 places in a grid were worked out for
# all four books, on a desk with nothing but its tidy things. These work for each of them, with every place in the row.
ROW_ARM = "left"
_WHERE_IT_WORKS = {  # which way the bottom end points: x, and the y that go with it
    115: {
        0.30: (-0.12, -0.18, -0.24, -0.30),
        0.24: (-0.12, -0.18, -0.24, -0.30),
        0.18: (-0.24, -0.30),
        0.36: (-0.12, -0.18, -0.24, -0.30),
    },
    90: {
        0.30: (-0.12, -0.18, -0.24, -0.30),
        0.24: (-0.12, -0.18),
        0.36: (-0.18, -0.24, -0.30),
    },
    140: {
        0.30: (-0.18, -0.24, -0.30),
        0.24: (-0.18, -0.24, -0.30),
        0.18: (-0.18, -0.24, -0.30),
        0.36: (-0.06, -0.12, -0.18, -0.24, -0.30),
    },
}
CLEARINGS = tuple(
    Spot(f"clearing_{k}", (x, y, 0.0), ARMS, "for turning a book upright", turn=turn)
    for k, (turn, x, y) in enumerate(
        (turn, x, y) for turn, rows in _WHERE_IT_WORKS.items() for x, ys in rows.items() for y in ys
    )
)
PLACES |= {place.name: place for place in CLEARINGS}


def release_points(
    spot: str, radius: float = 0.0, lying: bool = False, upright: bool = False
) -> list[tuple[float, float, float]]:
    """Where the hand may go to put something this big on a spot, best first.

    Usually that is its middle. For the tub it is the middle of each quarter, because anything standing in the
    middle of the tub would leave no room beside it. Only the bowl is too big for that. In the same way, small things go to one side of the spots
    that have room for two. A book that is laid down (`lying`) has a place of its own, and so have books that stand
    `upright` in a row.
    """
    x, y, z = PLACES[spot].position
    if upright and PLACES[spot].row:
        return row_places(spot)
    if lying:
        dx, dy = PLACES[spot].book
        return [
            (x + dx, y + side * dy, z) for side in ((1, -1) if PLACES[spot].arms == ARMS and dy else (1,))
        ]
    if PLACES[spot].pair and radius <= SMALL:
        dx, dy = PLACES[spot].pair
        return [(x - dx, y - dy, z), (x + dx, y + dy, z)]
    if spot != "dish_tub" or radius > SMALL:
        return [(x, y, z)]
    dx, dy = TUB_SIZE[0] / 4 - 0.004, TUB_SIZE[1] / 4 - 0.004  # the walls are 8 mm thick
    return [(x + i * dx, y + j * dy, z) for i, j in ((-1, -1), (1, 1), (-1, 1), (1, -1))]


def row_places(spot: str, books: int = 1) -> list[tuple[float, float, float]]:
    """Everywhere a book can stand in the row, best first if there are this many books on the desk."""
    (x, y, z), place = PLACES[spot].position, PLACES[spot]
    asides = (*place.row_of_two, *place.row)
    if books > len(place.row_of_two):
        asides = (*sorted({*place.row[:-1], *place.row_of_two}), place.row[-1])
    return [(x, y + aside, z) for aside in dict.fromkeys(asides)]


def places_on(spot: str, radius: float = 0.0, lying: bool = False) -> list[tuple[float, float, float]]:
    """The release points, and then the middle of a spot for two: with nothing beside it, a small thing may have it all.

    At the back, the places are one behind the other. A hand that opens towards the wall is too wide for either: it
    would hit the wall at one, and the laptop's screen at the other.
    """
    points = release_points(spot, radius, lying)
    middle = PLACES[spot].position
    return points if lying or not PLACES[spot].pair or middle in points else [*points, middle]


def off_by(spot: str, position, radius: float = 0.0, lying: bool = False, upright: bool = False) -> float:
    """How far an object of this size is from the nearest place on the spot where it could belong.

    The very middle always counts, even where small things are normally put to one side of it.
    """
    places = release_points(spot, radius, lying, upright)
    if not lying and not upright:
        places.append(PLACES[spot].position)
    return min(hypot(position[0] - x, position[1] - y) for x, y, _ in places)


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
BESIDE_FURNITURE = 0.04  # room for a finger between a loose object and the laptop or the rack


# Where things tend to end up on a desk in use, as (x, y). They start within some 7 cm of it, or else anywhere there is room.
# Eating and drinking happens on the left, work around the laptop, and what comes out of a pocket lies near the front edge.
USUALLY: dict[str, tuple[float, float]] = {
    "mouse": (0.22, 0.40),
    "mug": (0.18, -0.10),
    "phone": (0.34, 0.33),
    "sticky_notes": (0.21, 0.24),
    "calculator": (0.28, 0.20),
    "eraser": (0.26, 0.12),
    "gum": (0.38, 0.22),
    "glasses": (0.36, 0.08),
    "earbuds": (0.37, 0.42),
    "lip_balm": (0.31, 0.43),
    "stapler": (0.20, 0.10),
    "plate": (0.28, -0.12),
    "bowl": (0.28, -0.28),
    "apple": (0.20, -0.22),
    "wrapper": (0.36, -0.08),
    "can": (0.14, -0.14),
    "chip_bag": (0.14, -0.26),
    "water_bottle": (0.18, -0.38),
    "pill_bottle": (0.24, -0.43),
    "candle": (0.15, -0.33),
    "paper_ball": (0.17, 0.0),
    "remote": (0.36, -0.32),
    "wallet": (0.37, -0.42),
    "camera": (0.30, -0.42),
    "tape_measure": (0.38, -0.22),
    "textbook": (0.29, 0.0),
    "novel": (0.31, -0.33),
    "cookbook": (0.29, -0.25),
    "linear_algebra": (0.27, -0.02),
    "physics": (0.27, -0.02),
    "calculus": (0.27, -0.02),
    "black_bowl": (0.30, 0.30),
    "ramekin": (0.36, 0.18),
    "cookie_box": (0.20, -0.30),
}
AROUND = 0.07


def can_start_at(x: float, y: float, radius: float = 0.0) -> bool:
    """May something this big start here? Not off the area, beside an arm's base, or against the laptop or rack."""
    (x0, x1), (y0, y1) = START_AREA
    clear = all((x - bx) ** 2 + (y - by) ** 2 >= TOO_CLOSE**2 for bx, by in ARM_BASE.values())
    clear = clear and all(place.distance(x, y) >= radius + BESIDE_FURNITURE for place in TAKEN)
    return x0 <= x <= x1 and y0 <= y <= y1 and clear
