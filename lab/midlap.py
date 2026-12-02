"""DURING the lap: decisions between the corners.

The lap driver decides after a lap. The tick driver decides four times per second.
Here is the clock in between: every time a bend is behind the car, a function
during(s, live) may change the speeds of the corners that are still AHEAD in this lap.

    session = drive(track, dict(CONFIG, during=midlap.explore_when_lost))

    live["ahead"]      the corners still to come in this lap, e.g. ["T4", "T5", ...]
    live["crashes"]    the corners where the car crashed in this lap so far
    live["time"]       race time of this lap so far, seconds
    live["metres"]     how far along the lap the car is

    explore_when_lost         code    after a crash the lap does not count: test higher speeds in the rest of it
    ask_before_each_corner    model   the corner clock: one small question before every corner

The guard checks these changes too (max_step). And the car needs room to brake:
a LOWER speed for the very next corner can come too late.
"""

from racekit import CRASH_PENALTY, llm
from driver import guard
from driver.hands import speed_plan
from . import brains, views


def watch(s, hands, during):
    """Wrap hands.drive: the same driving, plus an event before the first corner and after every bend."""
    track = s.track
    live = s.live = {"ahead": [corner["id"] for corner in track.corners], "crashes": [], "time": 0.0, "metres": 0.0, "log": []}
    bend_end = {corner["id"]: corner["end"] for corner in track.corners}

    def event(moment):
        try:
            wanted = during(s, live)
        except llm.ModelError as error:
            live["log"].append(f"{moment}: ! model problem ({error}), no change")
            s.problems += 1
            return
        if not wanted:
            return
        ahead = {corner: s.speeds[corner] for corner in live["ahead"]}
        allowed, _ = guard.check_speeds(wanted, ahead, s.config["max_step"])           # GUARD
        moved = {corner: speed for corner, speed in allowed.items() if abs(speed - ahead[corner]) > 1e-9}
        if moved:
            live["log"].append(f"{moment}: " + ", ".join(f"{c} {ahead[c]:.2f} -> {v:.2f}" for c, v in moved.items()))
            s.speeds.update(moved)
            hands.speed = speed_plan(track, hands.path, s.speeds)                       # HANDS: a new speed plan, same line

    def drive(obs):
        if obs["time"] - live["time"] > CRASH_PENALTY:                                  # the clock jumped: that was a crash
            live["crashes"].append(track.corner_at(obs["index"])["id"])
        live["time"], live["metres"] = obs["time"], obs["progress"] * track.length
        if obs["tick"] == 0:
            event("at the start")
        while live["ahead"] and live["metres"] > bend_end[live["ahead"][0]]:            # a bend is behind the car
            passed = live["ahead"].pop(0)
            if live["ahead"]:
                event(f"after {passed}")
        return hands.drive(obs)

    return drive


# ---------------------------------------------------------------------- code decides
def explore_when_lost(s, live):
    """After the first crash of a lap: every corner still ahead goes up, once.  Knob: explore_step (standard 0.04)."""
    if live["crashes"] and not live.get("exploring"):
        live["exploring"] = True
        return {corner: s.speeds[corner] + s.config.get("explore_step", 0.04) for corner in live["ahead"]}


# ---------------------------------------------------------------------- the model decides, once per corner
NEXT_CORNER_RULES = """You are the brain of a racing car. Code drives the car. You are asked DURING the lap, just before a corner:
how fast shall the car take this one corner?
The speed is a factor: 1.00 = the grip limit of that bend, 0.80 = 20 % slower, 1.10 = 10 % over it.
Goal: the fastest lap WITHOUT a crash. A crash costs 5 seconds and ruins the lap.
A lap that already has a crash does not count any more: then you may test a higher speed.
"grip" below 100 % means the car can go faster there. At 100 % go up in small steps only.
Answer with ONE JSON object and nothing else: {"speed": 0.95}"""


def ask_before_each_corner(s, live):
    """Use it with when=clocks.never and reflex=brains.keep: then this is the only place where speeds change."""
    corner = next(c for c in s.track.corners if c["id"] == live["ahead"][0])
    so_far = "it already has a crash and will not count" if live["crashes"] else "it is clean so far"
    text = (views.corner_line(s.track, s.memory, corner, s.config["memory_laps"])
            + f"\nNOW: lap {s.number}, {so_far}. The plan for this corner is {s.speeds[corner['id']]:.2f}. "
            + f"{s.laps_left} lap(s) after this one.")
    found, _ = brains.ask(s, NEXT_CORNER_RULES, text, max_tokens=80)
    return {corner["id"]: found.get("speed")}
