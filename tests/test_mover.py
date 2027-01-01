"""Pick up, put down, and notice when it goes wrong. The failures here are caused on purpose."""

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.mover import ON_SPOT, Mover
from ancilla.objects import OBJECTS, rest_at
from ancilla.paths import NoPath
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
        assert L.off_by(spot, position, OBJECTS["can"].radius) < ON_SPOT and abs(position[2]) < 0.005
        assert lean < 1
    assert mover.holding["left"] is None


@pytest.mark.parametrize(
    ("thing", "container"),
    [("gum", "trash_bin"), ("eraser", "trash_bin"), ("chip_bag", "trash_bin"), ("utensil_cup", "dish_tub")],
)
def test_flat_and_tall_things_can_be_thrown_away_or_washed_up(thing, container):
    mover = new_mover((thing,), can=None)
    if thing not in L.HOMES:
        mover.env.place(thing, (0.33, 0.33, 0.0), 0.4)
    result = mover.put(thing, container)
    assert result.ok, result.reason
    assert L.is_inside(container, mover.env.object_pose(thing)[0])


def test_two_small_things_share_a_spot():
    """And a third is refused with a reason, rather than squeezed in or put on top."""
    mover = new_mover(("can", "pill_bottle", "mug"))
    mover.env.place("pill_bottle", (0.20, -0.05, 0.0))
    mover.env.place("mug", (0.38, 0.0, 0.0))
    for thing in ("can", "pill_bottle"):
        result = mover.put(thing, "back_left")
        assert result.ok, result.reason
    places = [mover.env.object_pose(thing)[0] for thing in ("can", "pill_bottle")]
    assert np.linalg.norm(places[0] - places[1]) > 0.12
    refused = mover.move("left", "mug", "back_left")
    assert not refused.ok and "back_left" in refused.reason
    assert np.allclose(mover.env.object_pose("mug")[0][:2], (0.38, 0.0), atol=0.002)


@pytest.mark.parametrize("thing", L.FIXED)
def test_fixed_things_are_refused(mover, thing):
    result = mover.put(thing, "back_left")
    assert not result.ok and "fixed" in result.reason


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

    result = mover.move("left", thing, "back_left", look)
    assert result.ok, result.reason
    assert np.degrees(np.arccos(min(abs(grips[0][1]), 1))) < sideways  # angle from the object's own y axis
    if thing == "textbook":
        assert mover.posture(thing) == "standing upright"
    else:
        assert mover.env.object_pose(thing)[1] < 1


@pytest.mark.parametrize("turn", [0.4, 2.0, -1.2])
@pytest.mark.parametrize("spot", ["table_left", "table_centre", "right_side"])
def test_a_book_is_laid_flat_and_ready_to_read(spot, turn):
    mover = new_mover(("textbook",), can=None)
    mover.env.place("textbook", START, turn)
    result = mover.put("textbook", spot)
    assert result.ok, result.reason
    for _ in range(50):
        mover.arms.tick()
    front, top = mover.env.rotation("textbook") @ (0, -1, 0), mover.env.rotation("textbook") @ (-1, 0, 0)
    assert front[2] > 0.999  # the front cover is up...
    assert top[0] < -0.94  # ...and the top of it points away from the user
    assert L.off_by(spot, mover.env.middle("textbook"), lying=True) < ON_SPOT


def stands_in_the_row(mover, book) -> bool:
    """Upright, the top of the page up and the spine towards the user, in one of the places of the row."""
    turned = mover.env.rotation(book)
    top, spine = turned @ (-1, 0, 0), turned @ (0, 0, -1)
    near = L.off_by("back_left", mover.env.middle(book), upright=True) < ON_SPOT
    return bool(top[2] > 0.999 and spine[0] > 0.94 and near)


def test_a_book_put_away_stands_upright_with_its_spine_to_the_user():
    mover = new_mover(("textbook",), can=None)
    mover.env.place("textbook", START, 0.3)
    result = mover.put("textbook", "back_left")
    assert result.ok, result.reason
    assert stands_in_the_row(mover, "textbook")


def test_books_stand_side_by_side_shortest_first():
    books = ("novel", "cookbook", "textbook")
    mover = new_mover(books, can=None)
    for book, y in zip(books, (-0.38, -0.05, 0.28), strict=True):
        mover.env.place(book, (0.34, y, 0.0), np.pi / 2)
    for book in books:
        result = mover.put(book, "back_left")
        assert result.ok, result.reason
    assert all(stands_in_the_row(mover, book) for book in books)


@pytest.mark.parametrize("books", [("textbook",), ("textbook", "novel")])
def test_the_notebook_can_still_be_taken_out_beside_the_books(books):
    """The first book used to be put right beside the rack, and then no hand could get between the two."""
    env = TableScene(objects=(*books, "notebook", "ipad"), seed=0)
    for book, (x, y) in zip(books, ((0.30, -0.20), (0.36, 0.25)), strict=False):
        env.place(book, (x, y, 0.0), np.pi / 2)
    mover = Mover(env, Eyes(env, OFF, TURNED, seed=1), 3)
    for thing, spot in (*((book, "back_left") for book in books), ("notebook", "table_left")):
        result = mover.put(thing, spot)
        assert result.ok, result.reason
    assert all(stands_in_the_row(mover, book) for book in books)


@pytest.mark.parametrize("spot", ["back_right", "back_left_corner", "back_right_corner"])
def test_books_are_only_put_away_where_there_is_a_row(spot):
    mover = new_mover(("novel",), can=None)
    mover.env.place("novel", START)
    result = mover.put("novel", spot)
    assert not result.ok and "only back_left has room for that" in result.reason
    assert np.linalg.norm(mover.env.object_pose("novel")[0] - START) < 0.002


@pytest.mark.parametrize("turn", [0.0, 0.3])
def test_a_book_never_ends_up_over_the_front_edge(turn):
    """Upright, a book stands further forward than it lay. It once came down beyond the edge, and fell off the table."""
    mover, lowest = new_mover(("textbook",), can=None), [1.0]
    mover.env.place("textbook", START, turn)

    def look():
        lowest[0] = min(lowest[0], mover.env.middle("textbook")[2])

    result = mover.put("textbook", "back_left", look)
    assert result.ok, result.reason
    assert lowest[0] > 0.05


def test_no_room_to_lay_a_book_flat_names_what_is_in_the_way():
    """A can just past the spot leaves room for a standing book, but not for one lying down."""
    x, y, _ = L.release_points("table_left", lying=True)[0]
    mover = new_mover(("can", "textbook"), can=(x + 0.02, y + 0.06, 0.0))
    mover.env.place("textbook", (0.30, 0.05, 0.0), 0.3)
    result = mover.put("textbook", "table_left")
    assert not result.ok and "because of the can" in result.reason
    assert np.allclose(mover.env.object_pose("textbook")[0][:2], (0.30, 0.05), atol=0.002)


def lying(thing, spot, askew=0.0):
    """A table with one object lying ready for use on a spot, turned a little if asked."""
    mover = new_mover((thing,), can=None)
    x, y, _ = L.release_points(spot, OBJECTS[thing].radius, True)[0]
    mover.env.lay(thing, (x, y, 0.001), OBJECTS[thing].lies)
    if askew:
        qpos, c, s = mover.env.data.joint(f"{thing}_joint").qpos.copy(), np.cos(askew / 2), np.sin(askew / 2)
        w, i, j, k = qpos[3:]
        mover.env.set_pose(thing, [*qpos[:3], c * w - s * k, c * i - s * j, c * j + s * i, c * k + s * w])
    return mover


@pytest.mark.parametrize(
    ("thing", "lies_on", "spot"),
    [
        ("textbook", "table_centre", "back_left"),
        ("novel", "left_side", "back_left"),
        ("notebook", "right_side", "table_left"),
    ],
)
def test_a_book_lying_flat_is_stood_up_and_put_away(thing, lies_on, spot):
    mover = lying(thing, lies_on, askew=0.12)
    result = mover.put(thing, spot)
    assert result.ok, result.reason
    assert mover._check(thing, spot).ok
    assert mover.holding == {"left": None, "right": None}


def test_a_book_can_be_set_out_and_cleared_away_again():
    mover = new_mover(("textbook",), can=None)
    mover.env.place("textbook", START, 0.4)
    for spot in ("back_left", "table_centre", "back_left"):
        result = mover.put("textbook", spot)
        assert result.ok, result.reason


def test_a_book_may_stand_on_either_long_edge():
    mover = new_mover(("textbook",), can=None)
    mover.env.place("textbook", START, 0.0)
    height = OBJECTS["textbook"].height
    mover.env.set_pose("textbook", [START[0], START[1], L.TABLE_HEIGHT + height + 0.001, 0, 1, 0, 0])
    assert mover._standing("textbook") and not mover._lying("textbook")
    result = mover.put("textbook", "left_side")
    assert result.ok, result.reason


def test_something_too_thin_to_stand_is_refused_before_anything_moves():
    mover = lying("ipad", "table_left", 0.0)
    before = mover.env.object_pose("ipad")[0].copy()
    result = mover.put("ipad", "back_left")
    assert not result.ok and "too thin to stand up" in result.reason
    assert np.allclose(mover.env.object_pose("ipad")[0], before, atol=0.002)


def test_a_very_crooked_book_can_be_put_away():
    """Turned 40 degrees. That was too much when books still had to be pushed over the edge."""
    mover = lying("textbook", "table_left", 0.7)
    result = mover.put("textbook", "back_left")
    assert result.ok, result.reason


def test_a_flat_book_with_something_right_beside_it_leaves_that_alone():
    """It may move the book away from the can first, or refuse. It may not leave the book standing with no way on."""
    mover = new_mover(("textbook", "can"), can=None)
    mover.env.lay("textbook", (0.25, -0.22, 0.001), OBJECTS["textbook"].lies)
    mover.env.place("can", (0.43, -0.22, 0.001))
    result = mover.put("textbook", "back_left")
    assert result.ok or mover._lying("textbook") and "because of the can" in result.reason, result.reason
    assert np.allclose(mover.env.object_pose("can")[0][:2], (0.43, -0.22), atol=0.002)


@pytest.mark.parametrize("turn", [0.2, 1.7, 3.0, -1.4])
def test_the_mug_ends_with_its_handle_to_the_right(turn):
    mover = new_mover(("mug",), can=None)
    mover.env.place("mug", START, turn)
    result = mover.put("mug", "left_side")
    assert result.ok, result.reason
    assert mover.env.rotation("mug")[1, 0] > np.cos(np.radians(50))


@pytest.mark.parametrize("spot", ["right_side", "table_centre"])
def test_things_are_put_down_straight_when_they_can_be(spot):
    """Within the limits isn't good enough if straight is just as possible."""
    mover = new_mover(("mouse",), can=None)
    mover.env.place("mouse", (0.33, 0.33, 0.0), 2.0)
    result = mover.put("mouse", spot)
    assert result.ok, result.reason
    assert rest_at("mouse", spot).misses(mover.env.rotation("mouse"))[1] < 4


def test_something_on_its_spot_but_facing_the_wrong_way_is_put_right():
    mover = new_mover(("mug",), can=None)
    mover.env.place("mug", (*L.release_points("left_side", OBJECTS["mug"].radius)[1][:2], 0.0), -np.pi / 2)
    assert "turned 180 degrees the wrong way" in mover._check("mug", "left_side").reason
    result = mover.put("mug", "left_side")
    assert result.ok and "already" not in result.reason
    assert mover._check("mug", "left_side").ok


def test_turning_after_landing_is_not_called_a_success():
    mover = new_mover(("mug",), can=None)
    mover.env.place("mug", START)
    here = lambda: mover.env.object_pose("mug")[0]
    let_go = lambda: here()[0] < -0.2 and here()[2] < 0.01 and not mover.holding["left"]
    result = mover.move(
        "left", "mug", "back_left", when(let_go, lambda: mover.env.place("mug", here().copy(), -np.pi / 2))
    )
    assert not result.ok
    assert "the wrong way" in result.reason


def test_how_things_should_sit_depends_on_the_spot():
    assert rest_at("textbook", "table_centre") is OBJECTS["textbook"].lies
    assert rest_at("textbook", "back_left") is OBJECTS["textbook"].upright
    assert rest_at("mouse", "back_left_corner").angled == 30  # turned towards the chair
    assert rest_at("mug", "dish_tub") is None
    assert rest_at("mug", "middle").away is None  # nobody looks at things that are being passed across


@pytest.mark.parametrize("spot", ["dish_tub", "trash_bin"])
def test_textbook_does_not_fit_the_tub_or_the_bin(spot):
    mover = new_mover(("textbook",), can=None)
    mover.env.place("textbook", START)
    assert mover.move("left", "textbook", spot).reason == f"the textbook is too big for the {spot}"


def test_textbook_goes_in_beside_a_close_neighbour():
    """The can is 9 cm from the spot: inside the circle a book could sweep, but there is room to stand."""
    x, y, _ = L.SPOTS["back_left"].position
    mover = new_mover(("can", "textbook"), can=(x - 0.09, y, 0.0))
    mover.env.place("textbook", START, 0.4)
    before = mover.env.object_pose("can")[0].copy()
    result = mover.move("left", "textbook", "back_left")
    assert result.ok, result.reason
    assert np.linalg.norm(mover.env.object_pose("can")[0] - before) < 0.002


def test_no_room_at_the_spot_is_found_before_picking_up():
    """There is something small in every place of the row."""
    small = ("can", "mug", "candle")
    mover = new_mover((*small, "textbook"), can=None)
    x, middle, z = L.PLACES["back_left"].position
    for thing, aside in zip(small, L.PLACES["back_left"].row, strict=True):
        mover.env.place(thing, (x, middle + aside, z))
    mover.env.place("textbook", START, 0.4)
    result = mover.move("left", "textbook", "back_left")
    assert not result.ok
    assert "back_left is already taken by the can and the candle" in result.reason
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


@pytest.mark.parametrize("y", [-0.20, 0.24])
def test_a_camera_takes_the_middle_where_neither_half_of_a_spot_has_room_for_the_hand(y):
    """It has to face the user, so the hand opens towards the wall. It hits that at the back, and the laptop in front."""
    mover = new_mover(("camera",), can=None)
    mover.env.place("camera", (0.30, y, 0.0), 0.6)
    result = mover.put("camera", "back_right")
    assert result.ok, result.reason
    assert mover._check("camera", "back_right").ok


def test_names_what_is_in_the_way_at_the_second_place_if_the_first_is_out_of_reach():
    """The hand can't get to the back half of the spot anyhow, but the can in the other half could be moved."""
    mover = new_mover(("can", "camera"), can=(*L.release_points("back_right", 0.04)[1][:2], 0.0))
    mover.env.place("camera", (0.30, 0.24, 0.0), 0.6)
    result = mover.put("camera", "back_right")
    assert not result.ok
    assert "because of the can" in result.reason


def test_blames_the_book_beside_the_rack_and_not_how_far_the_arms_reach():
    """The notebook can't be taken out past the book. The other arm couldn't put it there, but that isn't the point."""
    mover = new_mover(("notebook", "cookbook"), can=None)
    mover.env.lay(
        "cookbook", max(L.row_places("back_left"), key=lambda at: at[1]), OBJECTS["cookbook"].upright
    )
    result = mover.put("notebook", "table_centre")
    assert not result.ok
    assert "because of the cookbook" in result.reason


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
    x, y, _ = L.release_points("back_left", OBJECTS["can"].radius)[0]
    beside = (x, y - 0.12, 0.0)
    result = mover.move("left", "can", "back_left", when(let_go, lambda: mover.env.place("can", beside)))
    assert not result.ok
    assert "cm away from back_left" in result.reason and result.error > ON_SPOT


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
    mover.env.place("mug", L.SPOTS["table_left"].position)
    result = mover.move("left", "can", "table_left")
    assert not result.ok
    assert result.reason == "table_left is already taken by the mug"


def test_an_arm_never_picks_up_what_it_cannot_carry_across(monkeypatch):
    """The way across is planned before the hand touches anything, so it can't get stuck holding the object."""
    mover = new_mover()
    monkeypatch.setattr(Mover, "_way_across", lambda *_: (_ for _ in ()).throw(NoPath("no way across")))
    result = mover.move("left", "can", "back_left")
    assert not result.ok and result.reason == "no way across"
    assert mover.holding["left"] is None and np.allclose(
        mover.env.object_pose("can")[0][:2], START[:2], atol=1e-3
    )


@pytest.mark.parametrize("spot", ["table_centre", "back_left", "dish_tub", "right_side"])
def test_the_bowl_is_moved_by_its_rim(spot):
    """It hangs at a slant from one side, and still has to end up flat and with its middle on the spot."""
    mover = new_mover(("bowl",), can=None)
    mover.env.place("bowl", (0.30, -0.22, 0.0))
    result = mover.put("bowl", spot)
    assert result.ok, result.reason
    assert mover.env.object_pose("bowl")[1] < 2  # degrees
    assert L.PLACES[spot].is_container or result.error < 0.008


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
    """The motors have to allow for the book's weight, or the hand sags and the book lands crooked.

    Measured with the arm stopped: while it swings across, the hand tilts a little on purpose.
    """
    mover = new_mover(("textbook",), can=None)
    mover.env.place("textbook", START)
    lifted = lambda: mover.holding["left"] and mover.env.object_pose("textbook")[0][2] > 0.15
    mover.move("left", "textbook", "back_left", when(lifted, mover.arms.stop))
    for _ in range(50):
        mover.arms.tick()
    assert mover.holding["left"] == "textbook"
    hand = mover.arms.data.site_xmat[mover.arms.arms["left"].solver.site].reshape(3, 3)
    assert np.degrees(np.arccos(min(-hand[2, 2], 1))) < 0.3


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


def test_the_arm_gets_away_again_from_a_far_corner():
    """Nearly stretched, it once put something down there, couldn't find a way back up, and was stuck for good."""
    env = TableScene(objects=("candle",), seed=0)
    env.reset()
    mover = Mover(env)
    for spot in ("back_left_corner", "table_left"):
        result = mover.put("candle", spot)
        assert result.ok, result.reason


def test_a_book_stays_in_the_row_if_there_is_no_room_to_lie():
    env = TableScene(objects=("novel", "water_bottle"), seed=0)
    env.reset()
    mover = Mover(env)
    env.place("novel", (0.30, -0.18, 0.0))
    env.place("water_bottle", (0.42, 0.40, 0.0))
    assert mover.put("novel", "back_left").ok
    env.place("water_bottle", (0.30, -0.14, 0.0))
    result = mover.put("novel", "table_left")
    assert not result.ok and "because of the water_bottle" in result.reason
    assert mover.spot_of("novel") == "back_left"


def test_a_book_is_passed_across_to_where_it_can_be_turned_upright():
    env = TableScene(objects=("novel", "cookbook", *L.HOMES), seed=0)
    env.reset()
    env.place("novel", (0.42, 0.45, 0.0))
    env.place("cookbook", (0.42, -0.15, 0.0))  # where the right arm would have put it down by itself
    result = Mover(env).put("novel", "back_left")
    assert result.ok, result.reason


def test_nothing_is_let_go_of_on_top_of_something_else():
    """The calculator is closer to the spot than it looks at first. A mug was once left leaning on its edge like that."""
    env = TableScene(("mug", "calculator"), seed=0)
    x, y, _ = L.release_points("right_side", OBJECTS["mug"].radius)[0]
    env.place("mug", (0.14, 0.10, 0.0))
    env.place("calculator", (x, y - 0.065, 0.0))
    mover = Mover(env, Eyes(env, OFF, TURNED, seed=1), 3)
    look, noticed, carry_over = mover.look, [], mover._carry_over
    first = [True]

    def look_wrong_at_first():
        look()
        if first.pop() if first else False:
            mover.eyes._mistake("calculator", np.array([0.0, -0.04, 0.0]), 0.0)

    def listen(*args):
        result = carry_over(*args)
        noticed.append("came down on something" in result.reason)
        return result

    mover.look, mover._carry_over = look_wrong_at_first, listen
    result = mover.put("mug", "right_side")
    assert noticed[0], "it was never set down on the calculator, so this tests nothing"
    assert env.object_pose("mug")[1] < 3
    assert result.ok or "still holding the mug" in result.reason


def test_a_leaning_mug_has_not_fallen_over():
    env = TableScene(("mug",), seed=0)
    env.set_pose("mug", [0.3, 0.2, L.TABLE_HEIGHT + 0.02, np.cos(0.13), np.sin(0.13), 0, 0])
    assert "leaning against something" in Mover(env)._refusal("right", "mug", "right_side").reason
    env.set_pose("mug", [0.3, 0.2, L.TABLE_HEIGHT + 0.05, np.cos(0.8), np.sin(0.8), 0, 0])
    assert "fallen over" in Mover(env)._refusal("right", "mug", "right_side").reason
