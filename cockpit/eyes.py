"""EYES: a driver that sees the road the simple way, with distance sensors.

In notebook 5 code worked out an aiming angle and a safe speed and handed them to the model.
Here the model gets only what five distance sensors measure, like the sensors of a robot car:
how many metres the road goes on in each direction before its edge.

    look(track, obs, config)            the sensors: {direction: metres}, direction in degrees, - = left
    describe(seen, speed, config)       the text the model reads
    rule(seen, speed, config)           a driving rule that uses only the sensors (the fake brain)
    think(seen, speed, config)          one decision: the model, or the rule if model = "fake"
    QUIZ, quiz(config)                  eight situations with a clear right answer: does the model get them?
    drive_lap_with_eyes(track, config)  one lap with the model at the wheel, every tick

Nothing here changes driver/ or racekit/.
"""

import math
import time

import numpy as np

from racekit import run_lap, llm
from driver import guard

EYES_CONFIG = {
    "name": "Eyes",                   # shown on your result card
    "model": "fake",                  # "fake" = the rule below, no model needed
    "temperature": 0.2,               # 0 = always the same answer, 1 = creative (local models only)
    "thinking": False,                # True = the model reasons before it answers (much slower)
    "persona": "You are a calm, careful racing driver.",    # the first line of the model's instructions

    "sensors": [-60, -30, 0, 30, 60], # where the sensors look: degrees from straight ahead, - = left, + = right
    "reach": 100,                     # metres: the furthest a sensor can see
    "safe_factor": 1.0,               # the rule of thumb: safe speed (m/s) = safe_factor x metres of road straight ahead
    "awareness": True,                # True = code also says what the distances mean (which side is open, how fast is safe)
    "example": '{"throttle": 0.5, "steering": -0.2}',    # the example answer in the instructions. Its numbers can leak into
                                      # the answers. Try '{"throttle": <from -1 to 1>, "steering": <from -1 to 1>}'
    "think_every": 1,                 # ask the model every N ticks (1 tick = 0.25 s); hold the answer in between
}

STEER = 2.0          # the rule steers this hard: steering = STEER x (right - left) / (right + left)

EYES_RULES = """You are driving a racing car. Four times per second you get what the car's distance sensors measure, and you answer with the controls.
Each sensor looks in one direction and measures how many metres of road there are before the edge. Directions are in degrees: left is minus, right is plus, 0 is straight ahead.
throttle: -1 = full brake, 0 = roll, +1 = full power.   steering: -1 = full left, 0 = straight, +1 = full right.
How to drive:
- Steering: compare the left sensors with the right sensors. Steer towards the side with MORE road. The bigger the difference, the more you steer. Equal: steering 0.
- Speed: safe speed in m/s = {factor} x the metres of road straight ahead. Example: 25 m of road ahead -> {speed:.0f} m/s. Faster than that: brake (throttle -1). Slower: accelerate (throttle +1).
Answer with ONE JSON object and nothing else, like this: {example}"""


def instructions(config=EYES_CONFIG):
    """The instructions the model gets with every question."""
    factor = config["safe_factor"]
    return config["persona"] + "\n" + EYES_RULES.format(factor=factor, speed=25 * factor, example=config["example"])


# ---------------------------------------------------------------------- the sensors
def look(track, obs, config=EYES_CONFIG):
    """Cast one ray per sensor from the car. Each ray stops where the road ends.
    Returns {direction: metres}, for example {-60: 6.9, -30: 12.0, 0: 100.0, 30: 12.0, 60: 6.9}."""
    reach = config["reach"]
    steps = np.arange(0.0, reach + 1.0, 1.0)                                  # a point every metre along the ray
    nearby = (obs["index"] + np.arange(-30, reach + 30)) % track.n            # the part of the road the ray can reach
    road = track.xy[nearby]
    seen = {}
    for angle in config["sensors"]:
        direction = obs["heading"] - math.radians(angle)                      # + = to the right of the car
        points = np.column_stack([obs["x"] + steps * math.cos(direction), obs["y"] + steps * math.sin(direction)])
        to_middle = np.min(np.hypot(points[:, None, 0] - road[None, :, 0], points[:, None, 1] - road[None, :, 1]), axis=1)
        room = track.half - to_middle                                         # metres to the edge, at every point of the ray
        off = np.flatnonzero(room < 0)
        if len(off) == 0:
            seen[angle] = float(reach)                                        # the road goes on further than the sensor sees
            continue
        k = int(off[0])
        if k == 0:
            seen[angle] = 0.0
            continue
        share = room[k - 1] / (room[k - 1] - room[k])                         # where between two points the edge is
        seen[angle] = round(float(steps[k - 1] + share), 1)
    return seen


def name(angle):
    """-30 -> '30 left', 0 -> 'ahead', 60 -> '60 right'."""
    return "ahead" if angle == 0 else f"{abs(angle)} {'left' if angle < 0 else 'right'}"


# ---------------------------------------------------------------------- the text for the model
def describe(seen, speed, config=EYES_CONFIG):
    """What the model reads at one moment."""
    lines = [f"speed {speed:.1f} m/s",
             "distance sensors (metres of road before the edge):"]
    for angle, metres in seen.items():
        more = " (or more)" if metres >= config["reach"] else ""
        lines.append(f"  {name(angle):<9} {metres:5.1f}{more}")
    if config["awareness"]:
        left, right = _sides(seen)
        if abs(right - left) < 1.0:
            side = f"both sides about the same ({left:.1f} m left, {right:.1f} m right): steer straight"
        else:
            more, few = ("RIGHT", "left") if right > left else ("LEFT", "right")
            side = f"more road to the {more} ({max(left, right):.1f} m against {min(left, right):.1f} m on the {few}): steer {more.lower()}"
        ahead = seen.get(0, min(seen.values()))
        safe = config["safe_factor"] * ahead
        gap = round(speed - safe, 1)
        if gap > 0:
            pace = f"you are {gap} m/s too fast for it: brake"
        else:
            pace = f"you are {-gap} m/s below it: accelerate"
        lines += ["WHAT IT MEANS",
                  f"- {side}",
                  f"- {ahead:.1f} m of road straight ahead, so a safe speed is about {safe:.1f} m/s; {pace}"]
    return "\n".join(lines)


def _sides(seen):
    """The average distance the left sensors see, and the right ones (straight ahead does not count)."""
    left = [m for a, m in seen.items() if a < 0]
    right = [m for a, m in seen.items() if a > 0]
    return (sum(left) / len(left) if left else 0.0), (sum(right) / len(right) if right else 0.0)


# ---------------------------------------------------------------------- the rule (the fake brain)
def rule(seen, speed, config=EYES_CONFIG):
    """Drive with nothing but the sensors. The same rule the model is told, as code."""
    left, right = _sides(seen)
    steering = STEER * (right - left) / max(right + left, 1.0)                # towards the side with more road
    ahead = seen.get(0, min(seen.values()))
    safe = config["safe_factor"] * ahead
    if speed > safe:
        throttle = -1.0
    elif speed > safe - 2:
        throttle = 0.0
    else:
        throttle = 1.0
    return {"throttle": throttle, "steering": max(-1.0, min(1.0, steering)), "source": "fake"}


# ---------------------------------------------------------------------- one decision
def think(seen, speed, config=EYES_CONFIG):
    """Ask the model (or the rule). Returns {"throttle": .., "steering": .., "source": "model" or "fake", "raw": the model's text}."""
    if config["model"] != "fake":
        system = config["persona"] + "\n" + EYES_RULES
        try:
            answer, raw = llm.ask_json(config["model"], system, describe(seen, speed, config),
                                       temperature=config["temperature"], thinking=config["thinking"], max_tokens=120)
            return {"throttle": answer.get("throttle"), "steering": answer.get("steering"), "source": "model", "raw": raw}
        except llm.ModelError as error:
            print(f"   ! model problem ({error}) -> the rule decides this tick")
    return dict(rule(seen, speed, config), raw="")


# ---------------------------------------------------------------------- one lap
def drive_lap_with_eyes(track, config=EYES_CONFIG, quiet=False, max_time=240.0):
    """One lap, the model at the wheel. Every tick: look, describe, think, check.
    The lap remembers what the car saw (lap.seen) and what was decided (lap.decided), one entry per tick."""
    state = {"action": (1.0, 0.0), "decisions": 0}
    seen_log, decided_log = [], []
    started, calls_before = time.time(), llm.STATS["calls"]

    def drive(obs):
        seen = look(track, obs, config)                                       # SENSES
        if obs["tick"] % config["think_every"] == 0:
            answer = think(seen, obs["speed"], config)                        # AWARENESS + BRAIN
            state["action"] = guard.check_controls(answer)                    # GUARD
            state["decisions"] += 1
            if not quiet and state["decisions"] % 20 == 0:
                print(f"  {obs['progress']:4.0%} of the lap | race time {obs['time']:5.1f} s | "
                      f"{state['decisions']} decisions | you waited {time.time() - started:4.0f} s")
        seen_log.append(seen)
        decided_log.append(state["action"])
        return state["action"]

    lap = run_lap(track, drive, max_time=max_time)
    lap.seen, lap.decided = seen_log, decided_log
    lap.decisions = state["decisions"]
    lap.model_calls = llm.STATS["calls"] - calls_before
    lap.wall_seconds = time.time() - started
    if not quiet:
        result = "clean" if lap.clean else f"{len(lap.crashes)} crash(es)" if lap.finished else "did not finish"
        print(f"lap: {lap.time:.2f} s  {result} | {lap.decisions} decisions, {lap.model_calls} model calls, "
              f"you waited {lap.wall_seconds:.0f} s")
    return lap


# ---------------------------------------------------------------------- the quiz
# Eight moments, measured on the school track. Three pairs are mirror images: the same
# numbers, left and right swapped. A driver that understands the sensors gets both right.
QUIZ = [
    # what the situation is                     what the sensors see                                          speed
    ("on a straight, in the middle",           {-60: 6.9, -30: 12.3, 0: 52.8, 30: 11.7, 60: 6.9},            20.0),
    ("in a LEFT bend, too fast",               {-60: 7.0, -30: 17.2, 0: 24.5, 30: 10.6, 60: 6.8},            34.0),
    ("in a RIGHT bend, too fast",              {-60: 6.8, -30: 10.6, 0: 24.7, 30: 17.2, 60: 7.0},            34.0),
    ("in a LEFT bend, slow",                   {-60: 7.0, -30: 17.2, 0: 24.5, 30: 10.6, 60: 6.8},            12.0),
    ("in a RIGHT bend, slow",                  {-60: 6.8, -30: 10.6, 0: 24.7, 30: 17.2, 60: 7.0},            12.0),
    ("4 m right of the middle, on a straight", {-60: 11.6, -30: 21.0, 0: 33.8, 30: 3.9, 60: 2.3},            25.0),
    ("4 m left of the middle, on a straight",  {-60: 2.3, -30: 3.9, 0: 33.8, 30: 21.0, 60: 11.6},            25.0),
    ("a left bend starts, very fast",          {-60: 7.0, -30: 14.1, 0: 29.6, 30: 11.0, 60: 6.9},            38.0),
]


def right_answer(seen, speed, config=EYES_CONFIG):
    """What the instructions ask for: (brake or power, left or right or straight)."""
    left, right = _sides(seen)
    side = "straight" if abs(right - left) < 1.0 else "right" if right > left else "left"
    pace = "brake" if speed > config["safe_factor"] * seen.get(0, min(seen.values())) else "power"
    return pace, side


def quiz(config=EYES_CONFIG, situations=QUIZ):
    """Ask the model every situation once. Prints what it answered and whether that is right."""
    points = 0
    print(f"{'situation':<40} {'right answer':<16} {'answer':<28} ok?")
    for what, seen, speed in situations:
        pace, side = right_answer(seen, speed, config)
        throttle, steering = guard.check_controls(think(seen, speed, config))
        pace_ok = throttle < 0 if pace == "brake" else throttle > 0
        side_ok = {"left": steering < -0.05, "right": steering > 0.05, "straight": abs(steering) <= 0.15}[side]
        points += pace_ok + side_ok
        verdict = "yes" if pace_ok and side_ok else "throttle wrong" if side_ok else "steering wrong" if pace_ok else "both wrong"
        print(f"{what:<40} {pace + ', ' + side:<16} {f'throttle {throttle:+.1f}, steer {steering:+.2f}':<28} {verdict}")
    print(f"\nscore: {points} of {2 * len(situations)}")
