"""The agent's side of things, without asking Claude anything."""

import asyncio
import re
import threading

import pytest

from ancilla import layout as L
from ancilla.agent import PROMPT, Agent
from ancilla.desk import FACTS, HOME_PLACES, FakeDesk, in_words
from ancilla.eyes import Eyes
from ancilla.grips import solid_size
from ancilla.objects import FIRST_FIVE, OBJECTS, is_book
from ancilla.scene import TableScene
from ancilla.simdesk import SimDesk


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def use(agent: Agent, name: str, *moves: tuple[str, str]) -> str:
    """Call one of the agent's tools the way Claude would."""
    handler = next(t.handler for t in agent.tools() if t.name == name)
    return asyncio.run(handler(asked(*moves)))["content"][0]["text"]


def asked(*moves: tuple[str, str]) -> dict:
    return {"moves": [{"object": thing, "spot": spot} for thing, spot in moves]} if moves else {}


def test_every_object_is_described():
    assert set(FACTS) == set(OBJECTS)
    assert set(HOME_PLACES) == set(L.HOMES)


def test_a_whole_list_is_reported_move_by_move():
    seen = []
    agent = Agent(FakeDesk(FIRST_FIVE), on_move=seen.append)
    said = use(agent, "move", ("can", "trash_bin"), ("mug", "nowhere"), ("bowl", "back_right")).splitlines()
    assert [line.split(". ")[1].split(":")[0] for line in said] == ["Done", "Not done", "Done"]
    assert [move.thing for move in seen] == ["can", "mug", "bowl"]


def test_the_answers_are_not_in_what_the_agent_reads():
    everything = (PROMPT + " ".join(FACTS.values())).lower()
    assert not re.search(r"\b(study|studying|dinner|toddler|test|headache)\b", everything)
    for thing in set(OBJECTS) - {"can"}:  # the rules name no object, so they can't say where one belongs
        assert not re.search(rf"\b{thing.replace('_', '[ _]')}\b", PROMPT.lower()), thing


def test_the_agent_has_four_tools_and_no_others():
    options = Agent(FakeDesk(FIRST_FIVE)).options("some-model")
    assert options.tools == [] and options.setting_sources == [] and options.strict_mcp_config
    assert options.allowed_tools == [
        "mcp__desk__look",
        "mcp__desk__move",
        "mcp__desk__switch_lamp",
        "mcp__desk__measure",
    ]
    with pytest.raises(RuntimeError, match="Read"):
        Agent(FakeDesk(FIRST_FIVE))._check_tools(["mcp__desk__look", "Read"])


def test_a_paid_key_is_refused(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    with pytest.raises(RuntimeError, match="bill"):
        Agent(FakeDesk(FIRST_FIVE))


def test_looking_tells_what_state_things_are_in():
    text = use(Agent(FakeDesk((*FIRST_FIVE, "ipad"))), "look")
    assert "mug: a mug, half full of coffee. Loose on the table." in text
    assert "ipad: an iPad. In its usual place, in the rack." in text
    assert "laptop" in text


def test_a_move_is_reported_as_it_went():
    desk = FakeDesk(FIRST_FIVE, {"can": ("the can slipped",)})
    seen = []
    agent = Agent(desk, on_move=seen.append)
    assert use(agent, "move", ("can", "trash_bin")) == "can to trash_bin. Not done: the can slipped."
    assert desk.on["can"] is None
    assert use(agent, "move", ("can", "trash_bin")) == "can to trash_bin. Done: the can is in the trash_bin."
    assert [move.outcome.ok for move in agent.moves] == [False, True] and seen == agent.moves


def test_fake_arms_keep_to_the_rules_of_the_real_ones():
    desk = FakeDesk(("mug", "textbook", "novel", "can", "gum", "eraser", "pill_bottle"))
    assert desk.put("textbook", "table_centre").ok
    assert desk.put("novel", "table_centre").reason == "table_centre is already taken by the textbook"
    assert desk.put("gum", "left_side").ok and desk.put("eraser", "left_side").ok  # room for two small things
    assert not desk.put("can", "left_side").ok
    assert not desk.put("novel", "left_side").ok
    assert not desk.put("textbook", "dish_tub").ok
    assert not desk.put("lamp", "table_left").ok
    assert not desk.put("laptop", "table_centre").ok  # the novel is there
    assert not desk.put("unicorn", "table_left").ok
    assert not desk.put("mug", "shelf").ok
    assert desk.put("textbook", "back_left").ok and desk.put("novel", "table_centre").ok  # free again
    assert desk.put("novel", "back_left").ok  # books share the row
    assert not desk.put("can", "back_left").ok
    assert "only back_left" in desk.put("novel", "back_right").reason


def test_the_laptop_can_be_moved_and_put_back():
    desk = FakeDesk(("mug",))
    assert desk.put("laptop", "table_centre").ok
    assert "because of the laptop" in desk.put("mug", "table_centre").reason
    assert not desk.put("laptop", "back_left").ok and not desk.put("mug", "usual_place").ok
    assert desk.put("laptop", "usual_place").ok and desk.put("mug", "table_centre").ok


def test_the_laptop_is_wider_than_its_spot():
    desk = FakeDesk(("textbook", "candle", "gum"))
    assert desk.put("laptop", "table_right").ok
    assert "because of the laptop" in desk.put("textbook", "table_centre").reason
    assert (
        desk.put("candle", "right_side").ok and not desk.put("gum", "right_side").ok
    )  # only one of the two places
    assert desk.put("textbook", "table_left").ok


def test_both_desks_describe_a_resting_place_alike():
    desk = FakeDesk(("novel", "ipad"))
    assert desk._where("novel", "back_left") == "On back_left, standing upright"
    assert desk._where("novel", "table_left") == "On table_left, lying flat"
    assert desk._where("ipad", "back_right") == "On back_right, standing on its edge"


def test_books_are_as_tall_as_the_agent_is_told():
    for thing in filter(is_book, OBJECTS):
        told = re.search(r"(\d+) cm tall", FACTS[thing])
        assert told and abs(solid_size(thing)[0] * 100 - int(told[1])) < 0.5, thing


def test_the_agent_is_told_what_stands_next_to_what():
    assert (
        "back_left_corner, back_left, dish_tub, trash_bin, back_right, back_right_corner. Only neighbours"
        in PROMPT
    )


def test_nothing_moves_after_a_stop():
    desk = FakeDesk(FIRST_FIVE)
    agent = Agent(desk)
    asyncio.run(agent.stop())
    assert "stopped" in use(agent, "move", ("can", "trash_bin"))
    desk.resume()
    assert use(agent, "move", ("can", "trash_bin")).startswith("can to trash_bin. Done")


def test_a_quick_resume_does_not_revive_a_waiting_move():
    """One move is busy and another is waiting for its turn. After stop and resume, the second must not start."""
    busy, go_on = threading.Event(), threading.Event()

    class SlowDesk(FakeDesk):
        def put(self, thing, spot):
            busy.set()
            go_on.wait(5)
            return super().put(thing, spot)

    desk = SlowDesk(FIRST_FIVE)
    agent = Agent(desk)
    move = next(t.handler for t in agent.tools() if t.name == "move")

    async def both():
        first = asyncio.create_task(move(asked(("can", "trash_bin"))))
        second = asyncio.create_task(move(asked(("mug", "left_side"))))
        await asyncio.to_thread(busy.wait, 5)
        await agent.stop()
        desk.resume()
        go_on.set()
        return await first, await second

    _, second = asyncio.run(both())
    assert "stopped before this move began" in second["content"][0]["text"]
    assert desk.on["mug"] is None


def test_the_simulated_desk_says_where_things_are():
    env = TableScene(("can", "mug", "ipad", "pill_bottle"), seed=0)
    env.place("can", (*L.release_points("back_left", OBJECTS["can"].radius)[0][:2], 0.0))
    env.place("mug", (0.30, -0.12, 0.0))
    env.place("pill_bottle", (0.9, 0.0, -0.8))
    desk = SimDesk(env)
    seen = {thing.name: thing for thing in desk.look()}
    assert seen["can"].spot == "back_left" and seen["can"].where == "On back_left"
    assert seen["mug"].spot is None and "10 cm from table_left" in seen["mug"].where
    assert "in the rack" in seen["ipad"].where
    env.place("ipad", (0.2, -0.4, 0.0))
    assert "standing on its edge" in next(thing.where for thing in desk.look() if thing.name == "ipad")
    env.lay("ipad", (0.2, -0.4, 0.0), OBJECTS["ipad"].lies)
    assert "lying flat" in next(thing.where for thing in desk.look() if thing.name == "ipad")
    assert "On the floor" in seen["pill_bottle"].where
    assert "a mug, half full" in in_words(list(seen.values()))


def test_the_simulated_arms_answer_like_the_fake_ones():
    env = TableScene(("can", "chip_bag"), seed=0)
    env.place("can", (0.30, -0.30, 0.0))
    env.place("chip_bag", (0.30, 0.30, 0.0))
    agent = Agent(SimDesk(env, eyes=Eyes(env)))
    assert use(agent, "move", ("chip_bag", "usual_place")).startswith("chip_bag to usual_place. Not done")
    assert use(agent, "move", ("can", "back_left")) == "can to back_left. Done: the can is on back_left."
    assert agent.desk.look()[0].spot == "back_left"
