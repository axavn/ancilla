"""Pick up, put down, and notice when it goes wrong. The failures here are caused on purpose."""

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.mover import ON_SPOT, Mover
from ancilla.reach import hand_down
from ancilla.scene import FINGERS_OPEN, FINGERS_SHUT, TableScene

START = (0.30, -0.15, 0.0)
AWAY = (0.30, 0.40, 0.0)


def new_mover(objects=("can",), can=START) -> Mover:
    env = TableScene(objects=objects, seed=0)
    env.reset()
    if can:
        env.place("can", can)
    return Mover(env)


@pytest.fixture
def mover():
    return new_mover()


def when(condition, action):
    """An on_tick function that does something once, as soon as a condition holds."""
    done = []

    def on_tick():
        if not done and condition():
            done.append(True)
            action()

    return on_tick


def carrying(mover, height=0.2):
    return lambda: mover.holding["left"] == "can" and mover.env.object_pose("can")[0][2] > height


@pytest.mark.parametrize("spot", ["back_left", "dish_tub"])
def test_can_ends_up_where_asked(mover, spot):
    result = mover.move("left", "can", spot)
    assert result.ok, result.reason
    for _ in range(50):
        mover.arms.tick()
    position, lean = mover.env.object_pose("can")
    if spot == "dish_tub":
        assert L.is_inside(spot, position)
    else:
        assert np.linalg.norm(position - L.SPOTS[spot].position) < ON_SPOT
        assert lean < 1
    assert mover.holding["left"] is None


@pytest.mark.parametrize("closing", np.radians([0, 30, 90, 200]))
def test_hand_down_closes_along_the_direction_asked_for(closing):
    hand = hand_down(closing)
    assert np.allclose(hand[:, 0], (np.cos(closing), np.sin(closing), 0))
    assert np.allclose(hand[:, 2], (0, 0, -1))
    assert np.isclose(np.linalg.det(hand), 1)


@pytest.mark.parametrize("turn", [0.0, 0.7, 1.9, -2.6])
@pytest.mark.parametrize(("thing", "sideways"), [("textbook", 2), ("mug", 32), ("pill_bottle", 90)])
def test_grip_turns_with_the_object(thing, sideways, turn):
    """The book is gripped across its thickness and the mug away from its handle, however they stand."""
    mover, grips = new_mover((thing,), can=None), []
    mover.env.place(thing, START, turn)

    def look():
        if mover.holding["left"] and not grips:
            hand = mover.arms.data.site_xmat[mover.arms.arms["left"].solver.site].reshape(3, 3)
            grips.append(mover.arms.data.body(thing).xmat.reshape(3, 3).T @ hand[:, 0])

    result = mover.move("left", thing, "table_centre", look)
    assert result.ok, result.reason
    assert np.degrees(np.arccos(min(abs(grips[0][1]), 1))) < sideways  # angle from the object's own y axis
    assert mover.env.object_pose(thing)[1] < 1


@pytest.mark.parametrize("spot", ["dish_tub", "trash_bin"])
def test_textbook_does_not_fit_the_tub_or_the_bin(spot):
    mover = new_mover(("textbook",), can=None)
    mover.env.place("textbook", START)
    assert mover.move("left", "textbook", spot).reason == f"the textbook is too big for the {spot}"


def test_textbook_goes_in_beside_a_close_neighbour():
    """The can is 9 cm from the spot: inside the circle a book could sweep, but there is room to stand."""
    mover = new_mover(("can", "textbook"), can=(-0.41, -0.35, 0.0))
    mover.env.place("textbook", START, 0.4)
    before = mover.env.object_pose("can")[0].copy()
    result = mover.move("left", "textbook", "back_left")
    assert result.ok, result.reason
    assert np.linalg.norm(mover.env.object_pose("can")[0] - before) < 0.002


def test_no_room_at_the_spot_is_found_before_picking_up():
    """The spot itself is free, but whichever way the book went in it would hit the can or the mug."""
    mover = new_mover(("can", "textbook", "mug"), can=(-0.38, -0.35, 0.0))
    mover.env.place("mug", (-0.32, -0.28, 0.0))
    mover.env.place("textbook", START)
    result = mover.move("left", "textbook", "back_left")
    assert not result.ok
    assert "can't get to back_left because of the" in result.reason
    assert np.linalg.norm(mover.env.object_pose("textbook")[0] - START) < 0.002


@pytest.mark.parametrize("thing", ["can", "mug", "pill_bottle", "textbook"])
def test_holds_for_five_seconds_without_slipping(thing):
    mover = new_mover((thing,), can=None)
    mover.env.place(thing, START)
    held = lambda: mover.holding["left"] == thing and mover.env.object_pose(thing)[0][2] > 0.15
    mover.move("left", thing, "back_left", when(held, mover.arms.stop))
    for _ in range(25):  # let the arm come to rest
        mover.arms.tick()
    before = mover.env.object_pose(thing)[0].copy()
    for _ in range(250):
        mover.arms.tick()
    assert mover.holding["left"] == thing
    assert np.linalg.norm(mover.env.object_pose(thing)[0] - before) < 0.001


@pytest.mark.parametrize(
    ("thing", "start", "spot"),
    [("mug", (0.30, 0.35, 0.0), "back_left"), ("can", (0.30, -0.35, 0.0), "trash_bin")],
)
def test_arms_pass_things_across_when_neither_can_do_it_alone(thing, start, spot):
    mover, hands = new_mover((thing,), can=None), []
    mover.env.place(thing, start, 1.0)

    def look():
        hands.extend(arm for arm in L.ARMS if mover.holding[arm] and arm not in hands)

    result = mover.put(thing, spot, look)
    assert result.ok, result.reason
    assert len(hands) == 2
    assert mover._check(thing, spot).ok


def test_tub_holds_several_things():
    mover = new_mover(("can", "mug", "pill_bottle"), can=(0.30, -0.35, 0.0))
    mover.env.place("mug", (0.15, -0.15, 0.0), 2.0)
    mover.env.place("pill_bottle", (0.38, -0.15, 0.0))
    for thing in ("can", "mug", "pill_bottle"):  # the can first: standing in the middle, it blocked the rest
        result = mover.put(thing, "dish_tub")
        assert result.ok, result.reason
    for thing in ("can", "mug", "pill_bottle"):
        position, lean = mover.env.object_pose(thing)
        assert L.is_inside("dish_tub", position)
        assert lean < 5


def test_says_when_the_tub_is_full():
    mover = new_mover(("can", "mug"), can=(*L.TUB_CENTRE, 0.01))  # in the very middle, so no quarter is free
    mover.env.place("mug", START)
    result = mover.put("mug", "dish_tub")
    assert result.reason == "there is no room left in the dish_tub for the mug"
    assert np.linalg.norm(mover.env.object_pose("mug")[0] - START) < 0.002


def test_one_arm_does_it_alone_if_it_can(mover):
    hands = set()
    result = mover.put("can", "back_left", lambda: hands.update(a for a in L.ARMS if mover.holding[a]))
    assert result.ok, result.reason
    assert hands == {"left"}


def test_says_so_when_there_is_nowhere_to_pass_things():
    mover = new_mover(("can", "mug", "bowl"), can=(0.30, -0.35, 0.0))
    for thing, place in (("mug", "middle"), ("bowl", "table_centre")):
        mover.env.place(thing, L.PLACES[place].position)
    result = mover.put("can", "trash_bin")
    assert not result.ok
    assert "no free place to pass it across" in result.reason


def test_blames_the_object_beside_the_spot_and_not_the_far_arm():
    """The spot is crowded and the can is across the table: hearing that the far arm can't reach is no help."""
    mover = new_mover(("can", "textbook"), can=(0.30, 0.35, 0.0))
    x, y, _ = L.SPOTS["table_left"].position
    mover.env.place("textbook", (x + 0.055, y, 0.0), np.pi / 2)
    result = mover.put("can", "table_left")
    assert result.reason == "the left arm can't get to table_left because of the textbook"


def test_a_stopped_pass_can_be_finished_later():
    mover = new_mover(can=(0.30, -0.35, 0.0))
    assert "stopped" in mover.put("can", "trash_bin", when(carrying(mover), mover.arms.stop)).reason
    mover.arms.resume()
    result = mover.put("can", "trash_bin")
    assert result.ok, result.reason


@pytest.mark.parametrize(
    ("thing", "spot", "words"),
    [("teapot", "back_left", "no teapot"), ("can", "the_moon", "no spot"), ("can", "middle", "no spot")],
)
def test_put_refuses_nonsense(mover, thing, spot, words):
    assert words in mover.put(thing, spot).reason


def test_same_start_gives_the_same_result():
    ends = []
    for _ in range(2):
        mover = new_mover(can=None)
        arm = "left" if mover.env.object_pose("can")[0][1] < 0 else "right"
        assert mover.move(arm, "can", "table_centre").ok
        ends.append(mover.env.object_pose("can")[0])
    assert np.array_equal(*ends)


def test_other_arm_steps_back_first(mover):
    assert mover.arms.go_to("right", "table_centre").ok
    assert mover.move("left", "can", "table_centre").ok


def test_notices_the_can_moving_before_it_is_gripped(mover):
    hand_is_low = lambda: mover.arms.hand("left")[2] < 0.2
    result = mover.move("left", "can", "back_left", when(hand_is_low, lambda: mover.env.place("can", AWAY)))
    assert not result.ok
    assert "knocked away" in result.reason


def test_notices_an_empty_grip(mover):
    closing = lambda: mover.arms.data.ctrl[mover.arms.arms["left"].finger_motor] == FINGERS_SHUT
    result = mover.move("left", "can", "back_left", when(closing, lambda: mover.env.place("can", AWAY)))
    assert not result.ok
    assert "didn't catch" in result.reason
    assert mover.holding["left"] is None


def test_notices_a_can_slipping_out(mover):
    result = mover.move(
        "left", "can", "back_left", when(carrying(mover), lambda: mover.env.place("can", AWAY))
    )
    assert not result.ok
    assert "slipped out" in result.reason
    assert mover.holding["left"] is None


def test_letting_go_in_mid_air_is_noticed(mover):
    """Nothing is teleported here: the fingers really open and the can really falls."""
    fingers = mover.arms.arms["left"].finger_motor

    def let_go():
        mover.arms.data.ctrl[fingers] = FINGERS_OPEN

    result = mover.move("left", "can", "back_left", when(carrying(mover), let_go))
    assert not result.ok
    assert "slipped out" in result.reason


def test_stop_keeps_hold_and_the_move_can_be_finished_later(mover):
    result = mover.move("left", "can", "back_left", when(carrying(mover), mover.arms.stop))
    assert not result.ok
    assert "stopped" in result.reason
    assert "still holding the can" in result.reason
    for _ in range(100):
        mover.arms.tick()
    assert mover.env.object_pose("can")[0][2] > 0.15
    assert "frozen" in mover.move("left", "can", "back_left").reason
    mover.arms.resume()
    result = mover.move("left", "can", "back_left")
    assert result.ok, result.reason


def test_can_moved_after_landing_is_not_called_a_success(mover):
    let_go = lambda: mover.env.object_pose("can")[0][0] < -0.3 and not mover.holding["left"]
    beside = (-0.32, -0.47, 0.0)
    result = mover.move("left", "can", "back_left", when(let_go, lambda: mover.env.place("can", beside)))
    assert not result.ok
    assert "12.0 cm away from back_left" in result.reason


def test_fallen_can_is_refused(mover):
    x, y, _ = START
    mover.env.set_pose("can", [x, y, L.TABLE_HEIGHT + 0.033, 0.7071, 0.7071, 0, 0])
    for _ in range(25):
        mover.arms.tick()
    result = mover.move("left", "can", "back_left")
    assert not result.ok
    assert "fallen over" in result.reason


def test_taken_spot_is_refused():
    mover = new_mover(("can", "mug"))
    mover.env.place("mug", L.SPOTS["back_left"].position)
    result = mover.move("left", "can", "back_left")
    assert not result.ok
    assert result.reason == "back_left is already taken by the mug"


def test_neighbour_in_the_way_is_named():
    """The can is boxed in on three sides, so there is no room for the hand."""
    mover = new_mover(("can", "textbook", "mug", "bowl"))
    x, y, _ = START
    mover.env.place("textbook", (x, y + 0.057, 0.0))
    mover.env.place("mug", (x + 0.075, y - 0.01, 0.0))
    mover.env.place("bowl", (x - 0.03, y - 0.113, 0.0))
    result = mover.move("left", "can", "back_left")
    assert not result.ok
    assert "because of the" in result.reason


@pytest.mark.parametrize(
    ("arm", "thing", "spot", "words"),
    [
        ("left", "can", "back_right", "can't reach back_right"),
        ("right", "can", "back_right", "can't reach the can"),
        ("left", "can", "the_moon", "no spot called"),
        ("left", "bowl", "back_left", "don't know how to pick up the bowl"),
        ("left", "teapot", "back_left", "no teapot"),
        ("middle", "can", "back_left", "no middle arm"),
    ],
)
def test_impossible_requests_are_refused_without_touching_the_can(arm, thing, spot, words):
    mover = new_mover(("can", "bowl"), can=(0.36, -0.36, 0.0))
    mover.env.place("bowl", (0.15, 0.25, 0.0))
    result = mover.move(arm, thing, spot)
    assert not result.ok
    assert words in result.reason
    assert np.linalg.norm(mover.env.object_pose("can")[0] - (0.36, -0.36, 0.0)) < 0.002


def test_hand_stays_level_under_a_heavy_book():
    """The motors have to allow for the book's weight, or the hand sags and the book lands crooked."""
    mover = new_mover(("textbook",), can=None)
    mover.env.place("textbook", START)
    leans = []

    def on_tick():
        if mover.holding["left"] and mover.env.object_pose("textbook")[0][2] > 0.05:
            leans.append(mover.env.object_pose("textbook")[1])

    result = mover.move("left", "textbook", "back_left", on_tick)
    assert result.ok, result.reason
    assert np.median(leans) < 0.3


def test_closed_fingers_are_not_lowered_onto_a_mug():
    """Open fingers would pass either side of the mug's rim, but fingers closed on the bottle land on it."""
    mover = new_mover(("can", "mug", "pill_bottle"), can=None)
    x, y, _ = L.SPOTS["trash_bin"].position
    mover.env.place("can", (x, y, 0.006))
    mover.env.place("mug", (x, y, 0.129))
    mover.env.place("pill_bottle", (0.30, 0.20, 0.0))
    result = mover.move("right", "pill_bottle", "trash_bin")
    assert result.reason == "there is no room left in the trash_bin for the pill_bottle"
    assert mover.holding["right"] is None
