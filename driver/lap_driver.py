"""THE LAP DRIVER: the brain thinks once per lap.

The loop, one line per module:

    hands      drive a lap with the current corner speeds      (code, every tick)
    senses     turn the lap into facts per corner
    memory     remember the lap
    awareness  write the situation as text
    brain      the model proposes new corner speeds            (the only model call)
    guard      code limits the proposal

Then the next lap. The best clean lap of the session counts.
"""

from dataclasses import dataclass, field

from racekit import run_lap
from . import senses, awareness, brain, guard
from .hands import Hands
from .memory import Memory


@dataclass
class Session:
    track: object
    config: dict
    laps: list = field(default_factory=list)        # the Lap objects, in order
    thoughts: list = field(default_factory=list)    # per lap: what the brain read, what it answered, what the guard did
    memory: Memory = field(default_factory=Memory)

    @property
    def best(self):
        """The fastest clean lap (None if no lap was clean)."""
        clean = [lap for lap in self.laps if lap.clean]
        return min(clean, key=lambda lap: lap.time) if clean else None

    def __repr__(self):
        best = f"best clean lap {self.best.time:.2f} s" if self.best else "no clean lap"
        return f"Session({self.track.name}: {len(self.laps)} laps, {best})"


def drive_session(track, config, quiet=False):
    session = Session(track, dict(config))
    speeds = {corner["id"]: config["start_speed"] for corner in track.corners}

    for number in range(1, config["laps"] + 1):
        hands = Hands(track, speeds, config)                              # HANDS
        lap = run_lap(track, hands.drive)
        lap.speeds = dict(speeds)
        session.laps.append(lap)

        facts = senses.read_lap(lap)                                      # SENSES
        session.memory.add(speeds, facts)                                 # MEMORY
        laps_left = config["laps"] - number
        if not quiet:
            print(f"lap {number}: {lap.time:6.2f} s  {_result(lap)}")
        if laps_left == 0:
            break

        situation = awareness.describe_lap(track, session.memory, laps_left, config)        # AWARENESS
        answer = brain.think_lap(situation, speeds, facts, config)                          # BRAIN
        speeds, changed = guard.check_speeds(answer["speeds"], speeds, config["max_step"])  # GUARD
        session.memory.last()["note"] = answer["note"]
        session.thoughts.append({"lap": number, "situation": situation, "answer": answer, "guard": changed})
        if not quiet and answer["say"]:
            guard_note = f"   [guard: {len(changed)} change(s)]" if changed else ""
            print(f'        radio ({answer["source"]}): "{answer["say"]}"{guard_note}')

    if not quiet:
        print(f"best clean lap: {session.best.time:.2f} s" if session.best else "no clean lap in this session")
    return session


def _result(lap):
    if not lap.finished:
        return "did not finish"
    if lap.crashes:
        return "crash in " + ", ".join(crash["corner"] for crash in lap.crashes)
    return "clean"
