"""THE OPEN DRIVER: the loop of driver/lap_driver.py, with every part swappable.

In CONFIG a knob is a number or a word. Here a knob can also be a FUNCTION:
one whole part of the driver.

    from lab import drive, views
    session = drive(track, dict(CONFIG, describe=views.by_corner))

    knob       part                                    called as                                    if you do not set it
    sense      SENSES     a lap -> facts               sense(lap)                                   driver/senses.py
    describe   AWARENESS  facts -> text                describe(track, memory, laps_left, config)   driver/awareness.py
    when       ask the brain after this lap?           when(s)   -> True or False                   always
    think      BRAIN      text -> new corner speeds    think(s)  -> answer                          driver/brain.py
    reflex     decides when the brain is not asked     reflex(s) -> answer                          the rule brain
    check      GUARD      limit the answer             check(s)  -> (speeds, what was changed)      driver/guard.py
    during     change the plan in the middle of a lap  during(s, live) -> speeds                    nothing

`s` is the session: everything the driver knows at that moment.

    s.track  s.config  s.laps  s.memory  s.best      as in driver/lap_driver.py
    s.number  s.laps_left                            the lap just driven, the laps still to come
    s.speeds  s.facts                                the corner speeds of that lap, what the senses made of it
    s.situation  s.answer                            the text for the brain, what the brain answered

With no part set, drive() does exactly what drive_session() does.
"""

from dataclasses import dataclass, field

from racekit import run_lap, llm
from driver import senses, awareness
from driver.hands import Hands
from driver.lap_driver import Session, _result
from . import brains, clocks, guards, midlap

STANDARD = {"sense": senses.read_lap, "describe": awareness.describe_lap, "when": clocks.every_lap,
            "think": brains.standard, "reflex": brains.rule, "check": guards.standard, "during": None}


@dataclass(repr=False)
class OpenSession(Session):
    speeds: dict = field(default_factory=dict)
    number: int = 0
    laps_left: int = 0
    facts: dict = None
    situation: str = ""
    answer: dict = None
    live: dict = None       # what happened in the middle of the last lap (only with `during`)
    asked: int = 0          # how often the brain was asked
    problems: int = 0       # how often the model failed and code decided
    calls: int = 0          # model calls in the whole session
    waited: float = 0.0     # seconds you waited for the model


def drive(track, config, quiet=False):
    part = {name: config.get(name) or standard for name, standard in STANDARD.items()}
    s = OpenSession(track, dict(config))
    s.speeds = {corner["id"]: config["start_speed"] for corner in track.corners}
    calls, seconds = llm.STATS["calls"], llm.STATS["seconds"]

    for number in range(1, config["laps"] + 1):
        s.number, s.laps_left = number, config["laps"] - number
        hands = Hands(track, s.speeds, config)                                          # HANDS
        wheel = midlap.watch(s, hands, part["during"]) if part["during"] else hands.drive
        lap = run_lap(track, wheel)                                                     # (DURING: the plan may change)
        lap.speeds, lap.path = dict(s.speeds), hands.path                               # what was driven, on which line
        s.laps.append(lap)

        s.facts = part["sense"](lap)                                                    # SENSES
        s.memory.add(s.speeds, s.facts)                                                 # MEMORY
        if not quiet:
            print(f"lap {number}: {lap.time:6.2f} s  {_result(lap)}")
            for line in (s.live or {}).get("log", []):
                print(f"        during the lap: {line}")
        if s.laps_left == 0:
            break

        if part["when"](s):                                                             # WHEN
            s.situation = part["describe"](track, s.memory, s.laps_left, s.config)      # AWARENESS
            s.asked += 1
            try:
                s.answer = part["think"](s)                                             # BRAIN
                if s.answer["source"] == "fake" and config["model"] != "fake":
                    s.problems += 1                                                     # the standard brain could not reach its model
            except llm.ModelError as error:
                print(f"   ! model problem ({error}) -> the rule brain decides this lap")
                s.problems += 1
                s.answer = brains.rule(s)
        else:
            s.situation = "(the brain was not asked after this lap)"
            s.answer = dict(part["reflex"](s), source="reflex")                         # REFLEX
        s.speeds, changed = part["check"](s)                                            # GUARD
        s.memory.last()["note"] = s.answer.get("note", "")
        s.thoughts.append({"lap": number, "situation": s.situation, "answer": s.answer, "guard": changed})
        if not quiet and s.answer.get("say"):
            guard_note = f"   [guard: {len(changed)} change(s)]" if changed else ""
            print(f'        radio ({s.answer["source"]}): "{s.answer["say"]}"{guard_note}')

    s.calls, s.waited = llm.STATS["calls"] - calls, llm.STATS["seconds"] - seconds
    if not quiet:
        print(f"best clean lap: {s.best.time:.2f} s" if s.best else "no clean lap in this session")
        print(f"asked after a lap: {s.asked} time(s) | model calls: {s.calls} | failed: {s.problems} | you waited {s.waited:.0f} s")
    return s
