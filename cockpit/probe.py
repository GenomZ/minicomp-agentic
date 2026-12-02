"""PROBE: look inside one decision of the model.

The car speaks numbers. A language model reads and writes text. Our code translates twice:

    numbers --senses, awareness--> text --MODEL--> text --read_json, guard--> numbers

    moment(track, at, speed)                 one moment of a lap, as the simulator sees it
    decide(model, facts)                     one decision: (throttle, steering, the model's text)
    pieces(model, text)                      the pieces (tokens) the model cuts a text into
    choices(model, facts)                    the answer piece by piece, and what else the model considered
    ask_many(model, facts, times)            the same question several times
    sweep(model, facts, "aim_angle", values) change one number, keep the rest, watch the answer
    WRITERS, moments(track), score(...)      the same moments written in different ways
    read_back(text)                          the way back: the model's text -> two numbers for the car

pieces() and choices() need a model that shows its token probabilities: a local model
(ollama:..., lmstudio:...) or openai:... . Everything else works with any model, and with "fake".
"""

import json
import math
import os

from racekit import llm
from driver import CONFIG, senses, awareness, brain, guard

TICK_SYSTEM = CONFIG["persona"] + "\n" + brain.TICK_RULES          # the instructions of the tick driver (notebook 5)


# ---------------------------------------------------------------------- numbers in
def moment(track, at, speed, offset=0.0):
    """The car `at` metres after the start line, at `speed` m/s, `offset` metres right of the middle,
    pointing along the road. The same dict the simulator gives a driver at every tick."""
    side = track.right_of(at)
    x, y = track.point(at) + offset * side
    return {"tick": 0, "time": 0.0, "index": int(at) % track.n, "speed": float(speed), "progress": 0.0,
            "offset": float(offset), "edge": round(track.half - abs(offset), 2), "heading_error": 0.0,
            "x": float(x), "y": float(y), "heading": float(track.heading[int(at) % track.n])}


def explained(facts):
    """The text of the tick driver: the numbers, and what they mean (awareness on)."""
    return awareness.describe_tick(facts, [], dict(CONFIG, awareness=True))


# ---------------------------------------------------------------------- one decision
def decide(model, facts, write=explained, temperature=0.2):
    """Ask once. Returns (throttle, steering, the model's text). With model = "fake" the rule of notebook 5 answers."""
    if model == "fake":
        throttle, steering = guard.check_controls(brain.fake_tick_brain(facts, dict(CONFIG, awareness=True)))
        return throttle, steering, "(the rule, no text)"
    try:
        answer, raw = llm.ask_json(model, TICK_SYSTEM, write(facts), temperature=temperature, max_tokens=120)
    except llm.ModelError as error:
        print(f"   ! {error}")
        return None, None, ""
    throttle, steering = guard.check_controls(answer)
    return throttle, steering, raw


# ---------------------------------------------------------------------- inside the model: pieces and choices
def pieces(model, text):
    """The pieces (tokens) the model cuts `text` into.
    Trick: we ask the model to copy the text and look at the pieces of its answer.
    It writes with the same pieces it reads with."""
    try:
        steps = _ask_with_choices(model, "Repeat the user's text exactly, character for character. Write nothing else.",
                                  text, json_only=False, max_tokens=4 * len(text) + 20)
    except llm.ModelError as error:
        print(f"   ! {error}")
        return []
    found = [piece for piece, _, _ in steps]
    if "".join(found).strip() != text.strip():
        print("note: the model did not copy the text exactly, so these pieces are only close.")
    return found


def choices(model, facts, write=explained):
    """The model's answer piece by piece. For every piece: how sure the model was, and the
    other pieces it considered. Returns a list of (piece, probability, [(other piece, probability), ...])."""
    try:
        return _ask_with_choices(model, TICK_SYSTEM, write(facts), json_only=True)
    except llm.ModelError as error:
        print(f"   ! {error}")
        return []


def _ask_with_choices(model, system, prompt, json_only, max_tokens=120):
    from openai import OpenAI
    provider, _, name = model.partition(":")
    if provider not in ("ollama", "lmstudio", "openai"):
        raise llm.ModelError(f"{model!r} does not show its choices. Use a local model, e.g. 'ollama:llama3.1:8b'.")
    info = llm.PROVIDERS[provider]
    key = os.environ.get(info["key"], "") if info["key"] else "not-needed"
    client = OpenAI(base_url=info["url"], api_key=key, timeout=120, max_retries=1)
    options = {"temperature": 0.0, "max_tokens": max_tokens, "logprobs": True, "top_logprobs": 5}
    if json_only and provider == "ollama":
        options["response_format"] = {"type": "json_object"}          # the same as the driver asks
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    try:
        reply = client.chat.completions.create(model=name, messages=messages, reasoning_effort="none", **options)
    except Exception:
        reply = client.chat.completions.create(model=name, messages=messages, **options)   # a model that cannot think
    content = reply.choices[0].logprobs.content if reply.choices and reply.choices[0].logprobs else None
    if not content:
        raise llm.ModelError(f"{model} did not send its choices (token probabilities)")
    return [(p.token, math.exp(p.logprob), [(c.token, math.exp(c.logprob)) for c in p.top_logprobs]) for p in content]


def print_choices(steps, sure=0.95):
    """A table: every piece of the answer, how sure the model was, and what else it considered."""
    if not steps:
        return
    print(f"{'piece':<12} {'sure':>6}   other pieces it considered")
    for piece, chance, others in steps:
        rest = ", ".join(f"{o!r} {p:.0%}" for o, p in others if o != piece and p >= 0.005)
        mark = "" if chance >= sure else "   <- a real choice"
        print(f"{piece!r:<12} {chance:6.0%}   {rest}{mark}")


# ---------------------------------------------------------------------- many answers, one number swept
def ask_many(model, facts, times=10, temperature=1.0, write=explained):
    """The same question `times` times. Returns a list of (throttle, steering)."""
    answers = []
    for _ in range(times):
        throttle, steering, _ = decide(model, facts, write, temperature)
        if throttle is not None:
            answers.append((throttle, steering))
    return answers


def sweep(model, facts, number, values, write=explained):
    """Change ONE number of the facts, keep the rest, ask the model for every value.
    Returns a list of (value, throttle, steering), and the same for the rule (the fake brain)."""
    asked, rule = [], []
    for value in values:
        changed = dict(facts, **{number: value})
        throttle, steering, _ = decide(model, changed, write)
        if throttle is not None:
            asked.append((value, throttle, steering))
        rule.append((value, *decide("fake", changed)[:2]))
    return asked, rule


# ---------------------------------------------------------------------- the same moment, written four ways
def bare(facts):
    """Only what the car measures. No safe speed, no advice."""
    return (f"speed {facts['speed']} m/s\naim_angle {facts['aim_angle']} degrees\n"
            f"offset {facts['offset']} m\nedge {facts['edge']} m")


def as_json(facts):
    """The numbers of the explained text, as JSON. No words at all."""
    return json.dumps({k: facts[k] for k in ("speed", "safe_speed", "aim_angle", "offset", "edge")})


def in_words(facts):
    """No numbers at all: code turns every number into words first."""
    gap = facts["safe_speed"] - facts["speed"]
    pace = ("much too fast" if gap < -3 else "a bit too fast" if gap < 0 else
            "a bit slower than you could go" if gap < 2 else "much slower than you could go")
    aim = abs(facts["aim_angle"])
    side = "right" if facts["aim_angle"] > 0 else "left"
    road = "straight ahead" if aim < 3 else f"a little to the {side}" if aim < 10 else f"sharply to the {side}"
    return f"You are {pace} for the road ahead.\nThe road ahead goes {road}."


WRITERS = {"explained": explained, "bare numbers": bare, "JSON": as_json, "words only": in_words}


def moments(track, count=8):
    """Test moments on a track: before and in the corners, the car alternately too fast and too slow.
    Every moment has a clear right answer: brake or accelerate, steer left or right."""
    found = []
    for k in range(count):
        corner = track.corners[k % len(track.corners)]
        at = (corner["start"] - 25 + 20 * (k // len(track.corners))) % track.n
        safe = senses.read_tick(moment(track, at, 20.0), track)["safe_speed"]
        speed = min(safe + 5, 40.0) if k % 2 == 0 else max(safe - 7, 8.0)     # too fast, too slow, too fast, ...
        found.append(senses.read_tick(moment(track, at, speed), track))
    return found


def right_answer(facts):
    """What a good driver does: (brake or power, left or right or straight)."""
    pace = "brake" if facts["speed"] > facts["safe_speed"] else "power"
    aim = facts["aim_angle"]
    side = "straight" if abs(aim) < 3 else "right" if aim > 0 else "left"
    return pace, side


def is_right(facts, throttle, steering):
    """Two checks: the throttle has the right sign, and the steering points to the right side."""
    pace, side = right_answer(facts)
    pace_ok = throttle < 0 if pace == "brake" else throttle > 0
    side_ok = {"left": steering < -0.05, "right": steering > 0.05, "straight": abs(steering) <= 0.15}[side]
    return pace_ok, side_ok


def score(model, tests, writers=WRITERS):
    """Every writer, every moment: is the decision right? Prints a table and returns it."""
    table = {}
    print(f"{'written as':<14} {'throttle right':>15} {'steering right':>15}")
    for label, write in writers.items():
        pace = side = asked = 0
        for facts in tests:
            throttle, steering, _ = decide(model, facts, write)
            if throttle is None:
                continue
            pace_ok, side_ok = is_right(facts, throttle, steering)
            pace, side, asked = pace + pace_ok, side + side_ok, asked + 1
        table[label] = (pace, side, asked)
        print(f"{label:<14} {pace:>8} of {asked:<4} {side:>8} of {asked:<4}")
    return table


# ---------------------------------------------------------------------- numbers out
def read_back(text):
    """The way back, as the tick driver does it: find the JSON, then let the guard make two numbers of it."""
    try:
        answer = llm.read_json(text)
    except llm.ModelError:
        return None                       # no JSON at all: the driver lets the rule decide this tick
    return guard.check_controls(answer)


MESSY = [
    '{"throttle": 1, "steering": -0.25}',
    'Sure! Here is my decision: {"throttle": -1, "steering": 0.4}',
    '{"throttle": 2.5, "steering": -3}',
    '{"throttle": "full", "steering": 0.1}',
    '{"steering": 0.3}',
    'I would brake hard and steer a little to the left.',
]
