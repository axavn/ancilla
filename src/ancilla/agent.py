"""The language model that decides what goes where.

It gets four tools, `look`, `move`, `switch_lamp` and `measure`, and nothing else: no files, no web, none of the owner's connected apps. So it
can't read the answer key that it is graded with, and it can only change the desk through checks it can't skip.
"""

import asyncio
import os
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Self

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    SystemMessage,
    create_sdk_mcp_server,
    tool,
)

from . import layout as L
from .desk import STACK_SPOTS, Desk, Moves, Outcome, in_words, spots_in_words

MODEL = "claude-opus-5-6"
MOST_TURNS = 40  # a full desk takes about ten; this only ends a run that is going round in circles

PROMPT = f"""\
You organize the desk of the person who is talking to you. You decide which object goes to which spot, and two robot
arms carry it out. The person sits at the front of the desk, facing a wall at the back.

The spots:
{spots_in_words()}

How to decide:
- Start by looking. Then work out what the person is about to do, and what they need for it, from what they said.
- In front of them goes what they are about to use, beside them what people normally keep at hand while doing that,
  and at the back everything else. If you can only guess that they might want something, it goes at the back. Move
  what is in the way, and leave what is already fine where it is.
- Go by what each object is and the state it is in, not only by its name.
- Keep things of the same kind together: put them next to each other, not at opposite ends of the desk.
- Throw something away only if it is clearly rubbish, and put only used dishes in the tub.
- The arms set things down properly: in front and beside the person, books lie flat, ready to read, and everything
  faces them. At the back, books stand upright in a row, as on a bookshelf, with their spines
  towards the person. Something loose may be
  on its edge or face the wrong way, so if it is going to be used, have it moved to a spot, even if it is already close.
- A thing that leaves its usual place can't be put back there yet, unless `look` says so, only on a spot. Move it if it
  is needed.
- Books that lie flat can also be stacked, if the person asks for that. "on_" and the name of a book is the place on top of
  it. The lower one has to lie flat already, so build a stack from the bottom up, and take it apart from the top down.
- Something with a plug is plugged in by moving it to power_strip, and unplugged by moving it anywhere else. Do that when they
  ask for it, or when they clearly need it.
- The lamp can be switched on and off. Do that when they ask for it, or when they clearly need or no longer need light.
- If what they want is so unclear that you would be guessing, ask one short question and move nothing until they
  answer. If you can make a sensible choice, make it.
- If they want only some things moved, or only what is theirs, but don't say what that is, ask which things they mean, even if
  you could guess. Others may use this desk too, you can't see what belongs to whom, and a wrong guess takes away what
  somebody is using. That doesn't go for the desk as a whole, for rubbish, or for getting it ready for something.

How to work:
- Plan all the moves first, so that no two things need the same spot. Empty a spot before you fill it.
- Then hand over all of them at once, as one list in that order. The two arms share them out and work at the same time, and
  you hear how each move went when all of them are over.
- A move can fail, and you are told why. Use the reason: move what is in the way, choose another spot, or try once
  more if something slipped. Don't repeat a move that was refused while nothing has changed. After three failures
  with the same object, leave it.
- If you are told that the arms were stopped, stop too and wait for the person.
- When you are done, say in one to three plain sentences what you did and what you couldn't do. Say that something
  was moved only if the arms confirmed it. Call spots by where they are, not by their names in the list."""


@dataclass(frozen=True)
class Move:
    thing: str
    spot: str
    outcome: Outcome


@dataclass
class Reply:
    """What the agent said after one message from the person, and what it did."""

    text: str = ""
    moves: list[Move] = field(default_factory=list)
    problem: str | None = None  # why it was cut short, if it was
    seconds: float = 0.0


class Agent:
    """One conversation about one desk. Use it as `async with Agent(desk) as agent: await agent.say(...)`."""

    def __init__(self, desk: Desk, model: str = MODEL, on_move: Callable[[Move], None] | None = None):
        if os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is set, so this would bill that key instead of using your Claude plan. Unset it first"
            )
        self.desk, self.on_move, self.moves = desk, on_move, []
        self.busy, self._stops = (
            False,
            0,
        )  # stops are counted, so that a quick resume can't revive an old move
        # One thread for everything the desk does: moves wait for each other, and Stop still gets through.
        self._hands = ThreadPoolExecutor(1)
        self._folder = tempfile.TemporaryDirectory(prefix="ancilla-", ignore_cleanup_errors=True)
        self._client = ClaudeSDKClient(self.options(model))

    def options(self, model: str) -> ClaudeAgentOptions:
        tools = self.tools()
        return ClaudeAgentOptions(
            model=model,
            system_prompt=PROMPT,
            tools=[],  # none of Claude Code's own tools
            mcp_servers={"desk": create_sdk_mcp_server("desk", tools=tools)},
            strict_mcp_config=True,  # none of the owner's connected apps
            allowed_tools=[f"mcp__desk__{t.name}" for t in tools],
            permission_mode="dontAsk",  # anything else is refused without asking
            setting_sources=[],  # don't read CLAUDE.md: it describes the grading
            cwd=self._folder.name,  # an empty folder, for the same reason
            max_turns=MOST_TURNS,
        )

    def tools(self) -> list:
        @tool("look", "See every object on the desk: what it is, the state it is in and where it is.", {})
        async def look(_):
            return self._say(await self._do(lambda: in_words(self.desk.look(), self.desk.lamp_on)))

        @tool(
            "move",
            "Have the arms move objects, each to one spot. It takes them a while. You are told of each move whether it "
            "worked, and if not, why.",
            {
                "type": "object",
                "properties": {
                    "moves": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "object": {"type": "string", "description": "its name, as `look` gives it"},
                                "spot": {
                                    "type": "string",
                                    "enum": [*L.SPOTS, L.USUAL_PLACE, L.POWER, *STACK_SPOTS],
                                },
                            },
                            "required": ["object", "spot"],
                        },
                    }
                },
                "required": ["moves"],
            },
        )
        async def move(asked):
            moves = [(one["object"], one["spot"]) for one in asked["moves"]]
            outcomes = await self._do(self._put_all, moves, self._stops)
            return self._say(
                "\n".join(
                    f"{thing} to {spot}. {'Done' if outcome.ok else 'Not done'}: {outcome.reason}."
                    for (thing, spot), outcome in zip(moves, outcomes, strict=True)
                )
            )

        @tool(
            "switch_lamp",
            "Have an arm press the button of the lamp. You are told whether it worked, and if not, why.",
            {
                "type": "object",
                "properties": {"on": {"type": "boolean", "description": "true for light, false for dark"}},
                "required": ["on"],
            },
        )
        async def switch_lamp(asked):
            on = bool(asked["on"])
            outcome = await self._do(self._switch, on, self._stops)
            return self._say(f"{'Done' if outcome.ok else 'Not done'}: {outcome.reason}.")

        @tool(
            "measure",
            "Have both arms measure one object with the tape measure, from side to side or from front to back as the person "
            "sees it. It has to stand or lie on the table, with some room around it. You are told what the tape says, or why it "
            "didn't work.",
            {
                "type": "object",
                "properties": {
                    "object": {"type": "string"},
                    "direction": {"type": "string", "enum": ["side to side", "front to back"]},
                },
                "required": ["object", "direction"],
            },
        )
        async def measure(asked):
            outcome = await self._do(self._measure, asked["object"], asked["direction"], self._stops)
            return self._say(f"{'Done' if outcome.ok else 'Not done'}: {outcome.reason}.")

        return [look, move, switch_lamp, measure]

    def _switch(self, on: bool, stops: int) -> Outcome:
        outcome = Outcome(False, "stopped before this began")
        if stops == self._stops:
            outcome = self.desk.switch_lamp(on)
        self._tell(Move("lamp", "on" if on else "off", outcome))
        return outcome

    def _measure(self, thing: str, direction: str, stops: int) -> Outcome:
        outcome = Outcome(False, "stopped before this began")
        if stops == self._stops:
            outcome = self.desk.measure(thing, direction)
        self._tell(Move(thing, f"measured {direction}", outcome))
        return outcome

    def _tell(self, move: Move) -> None:
        self.moves.append(move)
        if self.on_move:
            self.on_move(move)

    def _put_all(self, moves: Moves, stops: int) -> list[Outcome]:
        def done(k: int, outcome: Outcome) -> None:
            self._tell(Move(*moves[k], outcome))

        if stops == self._stops:
            return self.desk.put_all(moves, done)
        too_late = Outcome(False, "stopped before this move began")  # it only gets its turn now
        for k in range(len(moves)):
            done(k, too_late)
        return [too_late] * len(moves)

    @staticmethod
    def _say(text: str) -> dict:
        return {"content": [{"type": "text", "text": text}]}

    async def _do(self, command, *args):
        return await asyncio.get_running_loop().run_in_executor(self._hands, command, *args)

    async def __aenter__(self) -> Self:
        await self._client.connect()
        return self

    async def __aexit__(self, *_) -> None:
        await self._client.disconnect()
        self._hands.shutdown()
        self._folder.cleanup()

    async def say(self, words: str) -> Reply:
        """Pass on what the person said, and wait until the agent has finished acting on it."""
        self.moves, reply, stops = [], Reply(), self._stops
        self.busy = True
        try:
            await self._listen(words, reply)
        finally:
            self.busy = False
        if stops != self._stops:
            reply.problem = "stopped"
        reply.moves = self.moves
        return reply

    async def _listen(self, words: str, reply: Reply) -> None:
        await self._client.query(words)
        async for message in self._client.receive_response():
            if isinstance(message, SystemMessage) and message.subtype == "init":
                self._check_tools(message.data.get("tools", []))
            elif isinstance(message, AssistantMessage) and message.error:
                reply.problem = message.error
            elif isinstance(message, ResultMessage):
                reply.text, reply.seconds = message.result or "", message.duration_ms / 1000
                if message.is_error or message.subtype != "success":
                    reply.problem = reply.problem or message.subtype

    def _check_tools(self, names: list[str]) -> None:
        extra = [name for name in names if not name.startswith("mcp__desk__")]
        if extra:
            raise RuntimeError(f"the agent was given tools it must not have: {', '.join(extra)}")

    async def stop(self) -> None:
        """Freeze the arms first, without asking the agent anything. Then cut the agent off."""
        self._stops += 1
        self.desk.stop()
        if self.busy:
            await self._client.interrupt()
