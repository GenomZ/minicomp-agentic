"""AWARENESS, other texts: the same facts, shown to the brain in another way.

A view is a function with the shape of awareness.describe_lap. It returns the text the brain reads.

    session = drive(track, dict(CONFIG, model=MODEL, describe=views.by_corner))
    show.thought(session, lap=3)                # read it as if you were the model

    by_corner             one line per corner with its whole history     (the standard text is one block per lap)
    what_changed          only the difference between the last two laps  *
    where_the_time_is     sector times, the ideal lap, where to push     *
    as_json               the facts as JSON, no sentences
    in_words              sentences, no measurements

    * needs sense=senses_plus.read_lap
"""

import json


def by_corner(track, memory, laps_left, config):
    """The memory turned by 90 degrees: per corner, every speed that was tried and what happened."""
    lines = _head(track, memory, laps_left)
    lines += ["", "EVERY CORNER, LAP BY LAP: the speed you chose, then what happened.",
              '"grip" below 100 % = the car can go faster there. At 100 % go up in small steps only.']
    lines += [corner_line(track, memory, corner, config["memory_laps"]) for corner in track.corners]
    return "\n".join(lines)


def corner_line(track, memory, corner, how_many):
    """The history of one corner as one line (also used by brains that ask about a single corner)."""
    name = f"{corner['id']} ({corner['direction']}, radius {corner['radius']:.0f} m)"
    if not memory.laps:
        return f"{name}: not driven yet"
    tries = []
    for lap in memory.older(how_many) + [memory.last()]:
        c = lap["facts"]["corners"][corner["id"]]
        if c.get("caused_crash", c["crashed"]):
            result = "CRASH"
        elif not c.get("tested", True):
            result = "no test (the car arrived slowly after a crash)"
        else:
            result = f"clean, grip {c['grip_used']:.0%}" + (f", off line {c['off_line']} m" if "off_line" in c else "")
        tries.append(f"{lap['speeds'][corner['id']]:.2f} {result}")
    return f"{name}: " + " | ".join(tries)


def what_changed(track, memory, laps_left, config):
    """Cause and effect only: what you changed after the lap before, and what it did to the time of that sector."""
    last, before = memory.last(), (memory.laps[-2] if len(memory.laps) > 1 else None)
    _need(last, "seconds")
    lines = _head(track, memory, laps_left) + [""]
    if before is None:
        lines.append("FIRST LAP: nothing to compare yet. Speed and seconds per corner:")
    else:
        lines.append(f"WHAT YOUR CHANGES DID (lap {before['lap']} -> lap {last['lap']}): speed, then seconds in that sector.")
    for corner in track.corners:
        name = corner["id"]
        c = last["facts"]["corners"][name]
        state = _trouble(c) or f"grip {c['grip_used']:.0%}, off line {c['off_line']} m"
        if before is None:
            lines.append(f"{name}: speed {last['speeds'][name]:.2f} | {c['seconds']:.2f} s | {state}")
        else:
            old = before["facts"]["corners"][name]
            lines.append(f"{name}: speed {before['speeds'][name]:.2f} -> {last['speeds'][name]:.2f} | "
                         f"{old['seconds']:.2f} -> {c['seconds']:.2f} s ({c['seconds'] - old['seconds']:+.2f}) | {state}")
    lines.append('"off line" = metres the car left its planned line. Above 2.5 m it is sliding: a crash is close.')
    return "\n".join(lines)


def where_the_time_is(track, memory, laps_left, config):
    """Sector times: the best of every sector added up (the ideal lap), and the corners worth pushing first."""
    last = memory.last()
    _need(last, "seconds")
    lines = _head(track, memory, laps_left) + ["", "SECTOR TIMES: last lap, and the best clean pass of that sector in any lap."]
    ideal, open_corners = 0.0, []
    for corner in track.corners:
        name = corner["id"]
        c = last["facts"]["corners"][name]
        clean = [lap for lap in memory.laps if not lap["facts"]["corners"][name]["crashed"] and lap["facts"]["corners"][name]["tested"]]
        best = min(clean, key=lambda lap: lap["facts"]["corners"][name]["seconds"]) if clean else None
        best_text = f"best {best['facts']['corners'][name]['seconds']:.2f} s at speed {best['speeds'][name]:.2f} (lap {best['lap']})" if best else "never clean"
        ideal += best["facts"]["corners"][name]["seconds"] if best else c["seconds"]
        state = _trouble(c) or f"{c['at_limit']:.2f} s at the limit"
        lines.append(f"{name}: speed {last['speeds'][name]:.2f} | {c['seconds']:.2f} s, {state} | {best_text}")
        if not _trouble(c) and c["at_limit"] < 0.5:
            open_corners.append((c["seconds"], name))
    best_lap = memory.best()
    lines.append(f"IDEAL LAP (every best sector added up): {ideal:.2f} s."
                 + (f" Your best real lap: {best_lap['facts']['time']:.2f} s." if best_lap else ""))
    if open_corners:
        lines.append("PUSH FIRST (long sectors where the tyres are hardly at the limit): "
                     + ", ".join(name for _, name in sorted(open_corners, reverse=True)[:3]))
    return "\n".join(lines)


def as_json(track, memory, laps_left, config):
    """No sentences at all: the facts as one JSON object. Do models read data better than tables?"""
    keep = ("grip_used", "edge", "crashed", "off_line", "caused_crash")           # the last two only with senses_plus
    laps = [{"lap": lap["lap"], "time": lap["facts"]["time"], "crashes": lap["facts"]["crashes"],
             "corners": {name: dict({"speed": lap["speeds"][name]}, **{fact: c[fact] for fact in keep if fact in c})
                         for name, c in lap["facts"]["corners"].items()}}
            for lap in memory.older(config["memory_laps"]) + [memory.last()]]
    return json.dumps({"track": track.name, "laps_left": laps_left, "only_the_best_clean_lap_counts": True,
                       "grip_used": "1.0 = tyres at the limit, below 1.0 = can go faster", "laps": laps})


def in_words(track, memory, laps_left, config):
    """No measurements: one sentence per corner. The only number is the speed, because the brain must answer with one."""
    last = memory.last()
    lines = _head(track, memory, laps_left) + [""]
    for corner in track.corners:
        c = last["facts"]["corners"][corner["id"]]
        size = "tight" if corner["radius"] < 40 else "wide" if corner["radius"] > 60 else "medium"
        if c.get("caused_crash", c["crashed"]):
            feel = "the car CRASHED because of this bend"
        elif not c.get("tested", True):
            feel = "no real test, the car arrived slowly after a crash"
        elif c["grip_used"] < 0.85:
            feel = "easy, the tyres had a lot left"
        elif c["grip_used"] < 0.97:
            feel = "busy, the tyres had a little left"
        else:
            feel = "the tyres were at their limit"
        lines.append(f"{corner['id']}, a {size} {corner['direction']} bend, taken at {last['speeds'][corner['id']]:.2f}: {feel}.")
    return "\n".join(lines)


def _head(track, memory, laps_left):
    last = memory.last()
    crashes = "no crash" if last["facts"]["crashes"] == 0 else f"{last['facts']['crashes']} crash(es)"
    return [f"TRACK {track.name}: {track.length:.0f} m, {len(track.corners)} corners.",
            f"LAST LAP (lap {last['lap']}): {last['facts']['time']:.2f} s, {crashes}. "
            f"{laps_left} lap(s) left. Only your best clean lap counts."]


def _trouble(c):
    """Words for a corner where something went wrong (facts of senses_plus). Empty if nothing did."""
    if c["caused_crash"]:
        return "CRASH" if c["crashed"] else "CRASH: it threw the car off the road at the start of the next corner"
    if c["crashed"]:
        return "the car left the road here, thrown out by the corner before"
    return "" if c["tested"] else "no test (the car arrived slowly after a crash)"


def _need(lap, fact):
    if fact not in next(iter(lap["facts"]["corners"].values())):
        raise KeyError(f'this view needs the fact "{fact}": add sense=senses_plus.read_lap to your config')
