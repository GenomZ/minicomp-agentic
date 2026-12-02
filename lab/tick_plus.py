"""THE TICK DRIVER, opened up: the model at the wheel, with swappable parts.

The same loop as driver/tick_driver.py (without real_time). The parts are knobs again:

    from lab import tick_plus
    lap = tick_plus.drive_lap(track, dict(CONFIG, when_tick=tick_plus.when_changed))

    knob            called as                                    if you do not set it
    sense_tick      sense_tick(obs, track) -> facts              driver/senses.py: read_tick
    describe_tick   describe_tick(facts, recent, config)         driver/awareness.py: describe_tick
    when_tick       when_tick(obs, facts, state, config)         every think_every ticks
    think_tick      think_tick(situation, facts, config)         driver/brain.py: think_tick
    check_tick      check_tick(action, facts, state) -> action   nothing: the brain's answer is driven

The senses run at EVERY tick (they are cheap). The brain runs only when when_tick says so.
check_tick also runs at every tick: code can overrule an old answer of the brain.
"""

import math
import time

from racekit import run_lap, llm
from driver import senses, awareness, brain, guard


def drive_lap(track, config, quiet=False):
    sense = config.get("sense_tick") or senses.read_tick
    describe = config.get("describe_tick") or awareness.describe_tick
    when = config.get("when_tick") or every_n_ticks
    think = config.get("think_tick") or brain.think_tick
    check = config.get("check_tick")
    recent = []
    state = {"action": (1.0, 0.0), "decisions": 0, "overruled": 0, "asked_at": -99}
    started, calls_before = time.time(), llm.STATS["calls"]

    def drive(obs):
        facts = sense(obs, track)                                                    # SENSES, every tick
        if when(obs, facts, state, config):                                          # WHEN
            shown = recent[-config["tick_memory"]:] if config["tick_memory"] else []
            answer = think(describe(facts, shown, config), facts, config)            # AWARENESS, BRAIN
            state["action"] = guard.check_controls(answer)                           # GUARD
            state["decisions"], state["asked_at"], state["asked_facts"] = state["decisions"] + 1, obs["tick"], facts
            recent.append(f"speed {facts['speed']}, aim {facts['aim_angle']} -> "
                          f"throttle {state['action'][0]:.1f}, steering {state['action'][1]:.2f}")
        return check(state["action"], facts, state) if check else state["action"]    # REFLEX, every tick

    lap = run_lap(track, drive)
    lap.decisions, lap.overruled = state["decisions"], state["overruled"]
    lap.model_calls, lap.wall_seconds = llm.STATS["calls"] - calls_before, time.time() - started
    if not quiet:
        result = "clean" if lap.clean else f"{len(lap.crashes)} crash(es)" if lap.finished else "did not finish"
        print(f"lap: {lap.time:.2f} s  {result} | {lap.decisions} decisions in {len(lap.t)} ticks, "
              f"{lap.overruled} overruled by code, {lap.model_calls} model calls, you waited {lap.wall_seconds:.0f} s")
    return lap


# ---------------------------------------------------------------------- WHEN
def every_n_ticks(obs, facts, state, config):
    """The standard clock: every think_every ticks, whatever happens."""
    return obs["tick"] % config["think_every"] == 0


def when_changed(obs, facts, state, config):
    """Ask again only when the world has changed since the last answer: the aiming point moved,
    or the gap to the safe speed did. Knobs: aim_change (standard 4 degrees), speed_change (3 m/s),
    rest (standard 8: never hold an answer longer than this many ticks)."""
    old = state.get("asked_facts")
    if old is None or obs["tick"] - state["asked_at"] >= config.get("rest", 8):
        return True
    gap, old_gap = facts["safe_speed"] - facts["speed"], old["safe_speed"] - old["speed"]
    return (abs(facts["aim_angle"] - old["aim_angle"]) > config.get("aim_change", 4.0)
            or abs(gap - old_gap) > config.get("speed_change", 3.0))


# ---------------------------------------------------------------------- SENSES and AWARENESS
def read_tick(obs, track):
    """The standard facts plus two: a sensor of the car that nobody reads, and a fact made from it."""
    facts = senses.read_tick(obs, track)
    facts["heading_error"] = obs["heading_error"]                                     # degrees between car and road, + = right
    sideways = obs["speed"] * math.sin(math.radians(abs(obs["heading_error"])))       # m/s towards one edge
    side = track.half - obs["offset"] if obs["heading_error"] > 0 else track.half + obs["offset"]   # room on that side
    facts["seconds_to_edge"] = round(min(side / max(sideways, 0.1), 9.9), 1)          # if nothing changes
    return facts


def describe_tick(facts, recent, config):
    """The standard text plus one line with the new facts."""
    side = "right" if facts["heading_error"] > 0 else "left"
    return (awareness.describe_tick(facts, recent, config)
            + f"\nthe car points {abs(facts['heading_error'])} degrees to the {side} of the road: "
              f"{facts['seconds_to_edge']} s until it reaches the edge if you change nothing")


# ---------------------------------------------------------------------- REFLEX
def code_steers(action, facts, state):
    """Split the wheel: the brain's throttle is kept, the steering is done by code at every tick
    (the driving rule of the course: steer at the aiming point)."""
    state["overruled"] += 1
    return action[0], max(-1.0, min(1.0, facts["aim_angle"] / 20))


def emergency(action, facts, state):
    """Code overrules the brain only when there is no time to ask: far too fast, or almost off the road.
    Then it brakes and steers at the aiming point."""
    if facts["speed"] > facts["safe_speed"] + 2 or facts["edge"] < 1.0:
        state["overruled"] += 1
        return (-1.0 if facts["speed"] > facts["safe_speed"] else action[0]), max(-1.0, min(1.0, facts["aim_angle"] / 20))
    return action
