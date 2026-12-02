"""WHEN is the brain asked? A clock is a function when(s) that answers True or False after a lap.

    session = drive(track, dict(CONFIG, model=MODEL, when=clocks.after_trouble))

When the answer is False, the `reflex` decides that lap: the rule brain of the course,
which costs nothing. So a clock splits the work: code for the routine, the model for the rest.

    s.number      the lap just driven        s.facts     what the senses made of it
    s.laps_left   the laps still to come     s.memory    all laps so far
"""


def every_lap(s):
    """The standard: the brain is asked after every lap."""
    return True


def never(s):
    """The brain is never asked after a lap (for drivers that decide DURING the lap)."""
    return False


def every_second_lap(s):
    """After laps 2, 4, 6: half the calls."""
    return s.number % 2 == 0


def after_trouble(s):
    """Only when something went wrong: a crash, or a lap that was slower than the one before."""
    laps = s.memory.laps
    slower = len(laps) > 1 and laps[-1]["facts"]["time"] > laps[-2]["facts"]["time"]
    return s.facts["crashes"] > 0 or slower


def at_the_limit(s):
    """Only when it gets difficult: a crash, or at least one corner with the tyres at the limit.
    The easy climb from the start speed is left to the reflex."""
    return s.facts["crashes"] > 0 or any(c["grip_used"] >= 0.97 for c in s.facts["corners"].values())


def early(s):
    """The model plans the first laps, code finishes.  Knob: model_laps (standard 3)."""
    return s.number <= s.config.get("model_laps", 3)


def late(s):
    """Code does the first laps, the model takes over for the last decisions.  Knob: model_laps (standard 3)."""
    return s.laps_left <= s.config.get("model_laps", 3)
