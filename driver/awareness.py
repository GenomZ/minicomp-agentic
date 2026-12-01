"""AWARENESS: put the facts into words and say what they mean.

This module writes the text the brain reads. Three parts:

    1. the last lap        from the SENSES    (always)
    2. older laps, notes   from the MEMORY    (if memory_laps > 0)
    3. what it means       AWARENESS proper   (if awareness is True)

Part 3 is the difference between "edge 0.4 m" and "T3 is at the limit, and you have 2 laps left".
"""


def describe_lap(track, memory, laps_left, config):
    """The situation after a lap, as text for the brain."""
    last = memory.last()
    facts = last["facts"]
    crash_text = "no crash" if facts["crashes"] == 0 else f"{facts['crashes']} crash(es)"
    lines = [f"TRACK {track.name}: {track.length:.0f} m, {len(track.corners)} corners.",
             "",
             f"LAST LAP (lap {last['lap']}): {facts['time']:.2f} s, {crash_text}.",
             "corner | bend       | speed | slowest  | grip used | edge"]
    for corner in track.corners:
        c = facts["corners"][corner["id"]]
        edge = "CRASHED" if c["crashed"] else f"{c['edge']:.1f} m"
        lines.append(f"{corner['id']:<6} | {corner['direction']:<5} R{corner['radius']:<3.0f} | {last['speeds'][corner['id']]:.2f}  "
                     f"| {c['min_speed']:4.1f} m/s | {c['grip_used']:4.0%}      | {edge}")

    older = memory.older(config["memory_laps"])
    if older:
        lines += ["", "MEMORY (older laps)"]
        for lap in older:
            speeds = " ".join(f"{k} {v:.2f}" for k, v in lap["speeds"].items())
            crashed = [k for k, c in lap["facts"]["corners"].items() if c["crashed"]]
            result = "crashed in " + ", ".join(crashed) if crashed else "clean"
            lines.append(f"lap {lap['lap']}: {lap['facts']['time']:.2f} s, {result} | {speeds}")
        notes = [f"- lap {lap['lap']}: {lap['note']}" for lap in older + [last] if lap["note"]]
        if notes:
            lines += ["your own notes:"] + notes

    if config["awareness"]:
        lines += ["", "AWARENESS (what this means)"]
        lines.append(f"- {laps_left} lap(s) left in this session. Only your best clean lap counts.")
        best = memory.best()
        if best:
            lines.append(f"- Best clean lap so far: lap {best['lap']}, {best['facts']['time']:.2f} s.")
        if older:
            change = facts["time"] - older[-1]["facts"]["time"]
            lines.append(f"- The last lap was {abs(change):.2f} s {'slower' if change > 0 else 'faster'} than the one before.")
        for corner in track.corners:
            name = corner["id"]
            c = facts["corners"][name]
            clean, crashed = memory.limits(name, config["memory_laps"])
            if c["crashed"]:
                hint = f"crashed at {last['speeds'][name]:.2f}: go slower here"
                if clean is not None:
                    hint += f" (it was clean at {clean:.2f})"
            elif crashed is not None:
                hint = f"stay below {crashed:.2f}: it crashed there before"
            elif c["grip_used"] < 0.85:
                hint = "lots of grip to spare: a big step up is safe (0.05 to 0.10)"
            elif c["grip_used"] < 0.97:
                hint = "a little grip to spare: a medium step up (0.03)"
            elif c["edge"] > 1.5:
                hint = "tyres at the limit, still room on the road: small steps up only (0.02)"
            else:
                hint = "at the limit and close to the edge: leave it"
            lines.append(f"- {name}: {hint}")
        if laps_left == 1:
            lines.append("- LAST LAP coming: no experiments. Use speeds you know are clean.")
    return "\n".join(lines)


def describe_tick(facts, recent, config):
    """The situation at one moment of a lap, as text for the brain (tick driver)."""
    side = "RIGHT" if facts["aim_angle"] > 0 else "LEFT"
    lines = [f"speed {facts['speed']} m/s",
             f"aim_angle {facts['aim_angle']} degrees (the road ahead is to the {side})",
             f"offset {facts['offset']} m from the middle of the road (+ = right); the nearest edge is {facts['edge']} m away"]
    if config["awareness"]:
        where = "you are in it" if facts["corner_in"] == 0 else f"in {facts['corner_in']} m"
        gap = round(facts["safe_speed"] - facts["speed"], 1)
        advice = f"you are {gap} m/s BELOW it: accelerate" if gap > 0 else f"you are {-gap} m/s ABOVE it: brake"
        lines.append(f"safe_speed {facts['safe_speed']} m/s for the road ahead ({advice})")
        lines.append(f"next corner {facts['corner']}: {facts['corner_direction'].upper()}, {where}")
    if recent:
        lines.append("your last decisions: " + "; ".join(recent))
    return "\n".join(lines)
