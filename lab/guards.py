"""GUARD, other ways for code to have the last word.

A guard is a function check(s): it reads the brain's answer (s.answer["speeds"])
and returns (the speeds for the next lap, a list of what it changed).

    session = drive(track, dict(CONFIG, model=MODEL, check=guards.no_repeat))

The standard guard knows only the last lap. These guards also use the memory and the senses.
"""

from driver import guard
from . import brains


def standard(s):
    """The guard of the course: at most max_step per lap, between 0.50 and 1.50 (driver/guard.py)."""
    return guard.check_speeds(s.answer["speeds"], s.speeds, s.config["max_step"])


def no_repeat(s):
    """Never the same crash twice: a corner stays 0.02 below the lowest speed that ever crashed there."""
    speeds, changed = standard(s)
    for corner in speeds:
        crashed = brains.limits(s.memory, corner)[1]
        if crashed is not None and speeds[corner] > crashed - 0.02:
            changed.append(f"{corner}: {speeds[corner]:.2f} is too close to the crash at {crashed:.2f}, allowed {crashed - 0.02:.2f}")
            speeds[corner] = round(crashed - 0.02, 3)
    return speeds, changed


def stop_the_slide(s):
    """A sense used by the guard: where the car slid off its line, the speed may not go up.
    Needs sense=senses_plus.read_lap (the fact off_line).  Knob: slide (standard 2.5 metres)."""
    speeds, changed = standard(s)
    for corner, c in s.facts["corners"].items():
        if not c["crashed"] and c.get("off_line", 0.0) > s.config.get("slide", 2.5) and speeds[corner] > s.speeds[corner]:
            changed.append(f"{corner}: the car slid {c['off_line']} m off its line, {speeds[corner]:.2f} not allowed, staying at {s.speeds[corner]:.2f}")
            speeds[corner] = s.speeds[corner]
    return speeds, changed
