"""BRAIN, other ways to decide (HOW).

A brain is a function think(s): it gets the session and returns an answer:

    {"speeds": {"T1": 0.95, ...}, "say": "radio message", "note": "...", "source": "model", "raw": "the model's text"}

    session = drive(track, dict(CONFIG, model=MODEL, think=brains.committee))

                              model calls
    standard                  1 per lap           the brain of the course: one question, all corners
    one_corner_at_a_time      1 per corner        ten small questions in place of one big one
    analyst_then_strategist   2 per lap           one call describes, the next one decides
    committee                 3 per lap           several answers, the median wins
    menu                      1 per lap           code writes three plans, the model picks one
    rule_writer               1 per SESSION       the model sets the numbers of a rule, code follows it
    search                    none                a search in plain code: the opponent
    rule, keep                none                the rule brain of the course; change nothing

If a model cannot be reached, the open driver lets the rule brain decide that lap.
"""

import statistics

from racekit import llm
from driver import brain
from driver.brain import LAP_RULES
from . import views


def answer(speeds, say="", note="", source="model", raw=""):
    return {"speeds": speeds, "say": str(say)[:100], "note": str(note)[:160], "source": source, "raw": raw}


def ask(s, rules, text, model=None, as_json=True, **options):
    """One model call with the model knobs of the config. Returns (dict, raw text), or the text if as_json=False."""
    model = model or s.config["model"]
    if model == "fake":
        raise llm.ModelError('this brain needs a model: set the knob "model"')
    system = s.config["persona"] + "\n" + rules
    options = dict(temperature=s.config["temperature"], thinking=s.config["thinking"], **options)
    return llm.ask_json(model, system, text, **options) if as_json else llm.ask(model, system, text, **options)


# ---------------------------------------------------------------------- no model
def standard(s):
    return brain.think_lap(s.situation, s.speeds, s.facts, s.config)


def rule(s):
    """Crashed there -> slower. Otherwise -> a little faster everywhere."""
    return dict(brain.fake_lap_brain(s.speeds, s.facts), source="code")


def keep(s):
    return answer(dict(s.speeds), say="No change.", source="code")


def search(s):
    """Corner by corner, like looking for a word in a dictionary: halve the gap between clean and crashed.
    With the facts of senses_plus it blames the right corner, and it stops where the car slides."""
    new, backing_off = {}, []
    for corner, speed in s.speeds.items():
        c = s.facts["corners"][corner]
        clean, crashed = limits(s.memory, corner)
        if c.get("caused_crash", c["crashed"]):
            new[corner] = (clean + crashed) / 2 if clean is not None and clean < crashed else speed - 0.08
            backing_off.append(corner)
        elif not c.get("tested", True) or c.get("off_line", 0.0) > 2.5:
            new[corner] = speed                                    # no real test, or sliding: leave it
        elif crashed is not None:
            new[corner] = (speed + crashed) / 2 if crashed - speed > 0.03 else speed
        else:
            new[corner] = speed + (0.08 if c["grip_used"] < 0.9 else 0.03)
    say = f"Searching below the crash in {', '.join(backing_off)}." if backing_off else "Clean. Stepping up where there is room."
    return answer({corner: round(speed, 3) for corner, speed in new.items()}, say=say, source="code")


def limits(memory, corner):
    """(the highest speed that was clean, the lowest speed that crashed) in one corner, over all laps.
    With the facts of senses_plus: a crash counts for the corner that caused it, and a pass that
    was no real test does not count as clean."""
    clean, crashed = None, None
    for lap in memory.laps:
        c, speed = lap["facts"]["corners"][corner], lap["speeds"][corner]
        if c.get("caused_crash", c["crashed"]):
            crashed = speed if crashed is None else min(crashed, speed)
        elif c.get("tested", not c["crashed"]):
            clean = speed if clean is None else max(clean, speed)
    return clean, crashed


# ---------------------------------------------------------------------- one corner at a time
CORNER_RULES = """You are the brain of a racing car. Code drives the car. You decide how fast it takes ONE corner.
The speed is a factor: 1.00 = the grip limit of that bend, 0.80 = 20 % slower, 1.10 = 10 % over it.
Goal: the fastest lap WITHOUT a crash. A crash costs 5 seconds and ruins the lap.
You get everything that happened in this one corner so far, lap by lap.
"grip" below 100 % means the car can go faster there. At 100 % go up in small steps only.
The speed may change by at most {max_step:.2f} from the last lap.
Answer with ONE JSON object and nothing else: {{"speed": 0.95}}"""


def one_corner_at_a_time(s):
    rules, speeds, read, raw = CORNER_RULES.format(max_step=s.config["max_step"]), {}, [], []
    for corner in s.track.corners:
        text = (views.corner_line(s.track, s.memory, corner, s.config["memory_laps"])
                + f"\n{s.laps_left} lap(s) left. Only the best clean lap counts.")
        found, reply = ask(s, rules, text, max_tokens=80)
        speeds[corner["id"]] = found.get("speed")
        read.append(text)
        raw.append(f"{corner['id']}: {reply.strip()}")
    s.situation = "\n\n".join(read)                    # what the brain really read: one small text per corner
    return answer(speeds, say=f"{len(speeds)} corners, one question each.", raw="\n".join(raw))


# ---------------------------------------------------------------------- two calls in a row
ANALYST_RULES = """You are a race analyst. You read the report of the last lap of a racing car.
Say in at most six short lines: which corners can go faster and why, which corners are at the limit, what went wrong.
Plain text. No JSON. Do not choose speeds: somebody else does that."""


def analyst_then_strategist(s):
    notes = ask(s, ANALYST_RULES, s.situation, as_json=False, max_tokens=300)
    s.situation += "\n\nNOTES OF YOUR ANALYST\n" + notes.strip()
    found, raw = ask(s, LAP_RULES.format(max_step=s.config["max_step"]), s.situation)
    return answer(found.get("speeds"), found.get("say", ""), found.get("note", ""), raw=raw)


# ---------------------------------------------------------------------- several answers, one decision
def committee(s):
    """Knob: committee = a list of models, e.g. ["ollama:llama3.1:8b", "ollama:qwen3:4b", "fake"].
    Standard: your model, three times (that only helps with a temperature above 0)."""
    members = s.config.get("committee") or [s.config["model"]] * 3
    votes, raw = [], []
    for member in members:
        try:
            vote = rule(s)["speeds"] if member == "fake" else ask(s, LAP_RULES.format(max_step=s.config["max_step"]), s.situation, model=member)[0].get("speeds")
        except llm.ModelError as error:
            raw.append(f"{member}: no answer ({error})")
            continue
        votes.append(vote if isinstance(vote, dict) else {})
        raw.append(f"{member}: {vote}")
    if not votes:
        raise llm.ModelError("no member of the committee answered")
    speeds = {}
    for corner, speed in s.speeds.items():
        numbers = [number for number in (_number(vote.get(corner)) for vote in votes) if number is not None]
        speeds[corner] = round(statistics.median(numbers), 3) if numbers else speed
    return answer(speeds, say=f"{len(votes)} of {len(members)} members voted.", raw="\n".join(raw))


# ---------------------------------------------------------------------- code proposes, the model chooses
MENU_RULES = """You are the race engineer of a racing car. Code drives the car, and code has written three plans for the next lap.
You read the report of the last lap and you choose ONE plan.
Goal: the fastest lap WITHOUT a crash. A crash costs 5 seconds and ruins the lap.
Answer with ONE JSON object and nothing else: {"plan": "B", "say": "short radio message"}"""


def menu(s):
    plans = {"A": {}, "B": {}, "C": {}}
    for corner, speed in s.speeds.items():
        c = s.facts["corners"][corner]
        plans["A"][corner] = round(speed - 0.08 if c["crashed"] else speed, 3)
        plans["B"][corner] = round(speed - 0.08 if c["crashed"] else speed + 0.03, 3)
        plans["C"][corner] = round(speed - 0.04 if c["crashed"] else speed + (0.08 if c["grip_used"] < 0.9 else 0.04), 3)
    names = {"A": "careful: the same again, slower where it crashed", "B": "normal: a little faster everywhere",
             "C": "brave: big steps where there is grip to spare"}
    s.situation += "\n\nPLANS FOR THE NEXT LAP\n" + "\n".join(
        f"{letter} ({names[letter]}): " + " ".join(f"{corner} {speed:.2f}" for corner, speed in plan.items())
        for letter, plan in plans.items())
    found, raw = ask(s, MENU_RULES, s.situation, max_tokens=120)
    choice = str(found.get("plan", "")).strip().upper()[:1]
    return answer(plans.get(choice, plans["B"]), found.get("say", "") or f"Plan {choice}.", raw=raw)


# ---------------------------------------------------------------------- the model writes the rule, code follows it
WRITER_RULES = """You do not drive. You write the rule that code will follow after every lap of a racing car's session.
The rule, for every corner:
  the car crashed there             -> speed - back_off
  grip used was below near_limit    -> speed + big_step
  otherwise                         -> speed + small_step
Speeds are factors: 1.00 = the grip limit of the bend. The session has {laps} laps and starts at {start:.2f} in every corner.
Only the best lap WITHOUT a crash counts.
Answer with ONE JSON object and nothing else: {{"big_step": 0.06, "small_step": 0.02, "back_off": 0.05, "near_limit": 0.95}}"""

RULE_RANGE = {"big_step": (0.0, 0.15, 0.06), "small_step": (0.0, 0.05, 0.02),       # lowest, highest, used if missing
              "back_off": (0.0, 0.20, 0.05), "near_limit": (0.70, 1.00, 0.95)}


def rule_writer(s):
    raw = ""
    if not getattr(s, "written_rule", None):                        # only the first time: one call per session
        found, raw = ask(s, WRITER_RULES.format(laps=s.config["laps"], start=s.config["start_speed"]), s.situation, max_tokens=150)
        s.written_rule = {}
        for name, (lowest, highest, usual) in RULE_RANGE.items():   # a guard for the rule itself
            number = _number(found.get(name))
            s.written_rule[name] = usual if number is None else min(max(number, lowest), highest)
    r, new = s.written_rule, {}
    for corner, speed in s.speeds.items():
        c = s.facts["corners"][corner]
        step = -r["back_off"] if c["crashed"] else r["big_step"] if c["grip_used"] < r["near_limit"] else r["small_step"]
        new[corner] = round(speed + step, 3)
    return answer(new, say=f"Rule: +{r['big_step']:.2f} below {r['near_limit']:.2f}, then +{r['small_step']:.2f}, crash -{r['back_off']:.2f}.",
                  source="model" if raw else "code", raw=raw)


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
