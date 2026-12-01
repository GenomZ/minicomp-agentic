"""BRAIN: decide. This is the only place where a language model is called.

    think_lap(...)     once per lap:   which speed for which corner next?
    think_tick(...)    once per tick:  throttle and steering right now?

Both send the instructions below plus the situation text (written by AWARENESS)
and expect a small JSON object back. With model = "fake" a simple rule answers
instead, so everything runs without any model.

If the model cannot be reached or answers nonsense, the fake brain takes over
for that one decision and the car keeps going.
"""

from racekit import llm

# ---------------------------------------------------------------------- instructions for the model
LAP_RULES = """You are the brain of a racing car. Code drives the car. You decide how fast it takes each corner.
The speed of a corner is a factor: 1.00 = the grip limit of that bend, 0.80 = 20 % slower, 1.10 = 10 % over it.
After every lap you read what happened and you set the speeds for the next lap.
Goal: the fastest lap WITHOUT a crash. A crash costs 5 seconds and ruins the lap.
How to read the table: "grip used" below 100 % means the car can go faster there.
At 100 % the tyres are at the limit: more speed makes the car slide wide and "edge"
(metres between the car and the edge of the road) shrinks quickly. Edge 0 = crash.
A speed may change by at most {max_step:.2f} per lap. Allowed range: 0.50 to 1.50.
Answer with ONE JSON object and nothing else, with a speed for every corner:
{{"speeds": {{"T1": 0.95, "T2": 0.90}}, "note": "one short lesson to remember", "say": "short radio message"}}"""

TICK_RULES = """You are driving a racing car. Several times per second you get the situation and you answer with the controls.
throttle: -1 = full brake, 0 = roll, +1 = full power.   steering: -1 = full left, 0 = straight, +1 = full right.
How to drive: steer towards the aiming point: steering = aim_angle / 20 (a negative angle means left).
If your speed is above the safe speed, brake hard (throttle -1). If it is below, accelerate (throttle +1).
Keep away from the edge of the road.
Answer with ONE JSON object and nothing else: {"throttle": 0.5, "steering": -0.2}"""


# ---------------------------------------------------------------------- once per lap
def think_lap(situation, speeds, facts, config):
    """Returns {"speeds": {...}, "note": "...", "say": "...", "source": "model" or "fake", "raw": the model's text}."""
    if config["model"] != "fake":
        system = config["persona"] + "\n" + LAP_RULES.format(max_step=config["max_step"])
        try:
            answer, raw = llm.ask_json(config["model"], system, situation,
                                       temperature=config["temperature"], thinking=config["thinking"])
            return {"speeds": answer.get("speeds"), "note": str(answer.get("note", ""))[:160],
                    "say": str(answer.get("say", ""))[:100], "source": "model", "raw": raw}
        except llm.ModelError as error:
            print(f"   ! model problem ({error}) -> the fake brain decides this lap")
    return fake_lap_brain(speeds, facts)


def fake_lap_brain(speeds, facts):
    """A rule a child could follow: crashed there -> slower. Otherwise -> a little faster everywhere."""
    new = {}
    for corner, speed in speeds.items():
        crashed = facts["corners"][corner]["crashed"]
        new[corner] = round(speed - 0.08 if crashed else speed + 0.03, 3)
    crashed = [c for c in speeds if facts["corners"][c]["crashed"]]
    say = f"Backing off in {', '.join(crashed)}." if crashed else "Clean lap. A little more everywhere."
    return {"speeds": new, "note": "", "say": say, "source": "fake", "raw": ""}


# ---------------------------------------------------------------------- once per tick
def think_tick(situation, facts, config):
    """Returns {"throttle": .., "steering": .., "source": "model" or "fake"}."""
    if config["model"] != "fake":
        try:
            answer, _ = llm.ask_json(config["model"], config["persona"] + "\n" + TICK_RULES, situation,
                                     temperature=config["temperature"], thinking=config["thinking"], max_tokens=120)
            return {"throttle": answer.get("throttle"), "steering": answer.get("steering"), "source": "model"}
        except llm.ModelError as error:
            print(f"   ! model problem ({error}) -> the fake brain decides this tick")
    return fake_tick_brain(facts, config)


def fake_tick_brain(facts, config):
    """The same driving rule the model is given, as code."""
    steering = facts["aim_angle"] / 20
    safe = facts["safe_speed"] if config["awareness"] else 40.0       # no awareness: it does not know what is safe
    if facts["speed"] > safe:
        throttle = -1.0
    elif facts["speed"] > safe - 2:
        throttle = 0.0
    else:
        throttle = 1.0
    return {"throttle": throttle, "steering": steering, "source": "fake"}
