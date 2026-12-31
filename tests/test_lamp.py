"""The desk lamp, switched by pressing the button on its cord."""

from ancilla import layout as L
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.lamp import switch
from ancilla.mover import Mover
from ancilla.scene import TableScene


def test_the_lamp_goes_on_and_off_again():
    env = TableScene((), seed=0)
    mover, deepest = Mover(env, Eyes(env, OFF, TURNED, seed=1)), [0.0]
    assert not env.lamp_on

    def look():
        deepest[0] = min(deepest[0], env.data.joint(L.LAMP_BUTTON).qpos[0])

    for on in (True, False):
        result = switch(mover, on, look)
        assert result.ok and env.lamp_on == on, result.reason
    assert deepest[0] < -0.7 * L.BUTTON_TRAVEL
    before = mover.arms.data.time
    assert switch(mover, False).ok and mover.arms.data.time == before  # nothing to do


def test_a_reset_turns_the_lamp_off():
    env = TableScene((), seed=0)
    env._light_up(True)
    env.reset()
    assert not env.lamp_on


def test_something_on_the_switch_is_named():
    env = TableScene(("can",), seed=0)
    env.place("can", (*L.LAMP_SWITCH[:2], L.LAMP_SWITCH[2]))
    result = switch(Mover(env), True)
    assert not result.ok and "because of the can" in result.reason and not env.lamp_on


def test_the_light_shows_in_pictures():
    """It once didn't: MuJoCo had handed out a copy of the switch, which looked on while the light stayed off."""
    env = TableScene(("mug",), seed=0)
    dark = env.picture("user", 320, 200).astype(float)
    env._light_up(True)
    assert env.lamp_on and env.picture("user", 320, 200).astype(float).mean() > dark.mean() + 0.5
