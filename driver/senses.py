"""SENSES: turn raw numbers from the car into a few facts.

The simulator records hundreds of numbers per lap. Nobody can think with that,
and a language model cannot either. The senses boil a lap down to one line per corner.

    read_lap(lap)    after a lap: what happened in every corner   (for the lap driver)
    read_tick(obs)   during a lap: what is in front of the car    (for the tick driver)
"""

import math

from racekit import CAR, grip_speed


def read_lap(lap):
    """One lap -> facts. Example:
    {"time": 41.2, "crashes": 0, "finished": True,
     "corners": {"T1": {"min_speed": 27.3, "grip_used": 0.71, "edge": 3.4, "crashed": False}, ...}}"""
    track = lap.track
    corners = {}
    for k, corner in enumerate(track.corners):
        ticks = [i for i, index in enumerate(lap.index) if track.sector[index] == k]       # the corner and the straights around it
        in_bend = [i for i in ticks if (lap.index[i] - corner["start"]) % track.n <= (corner["end"] - corner["start"]) % track.n]
        crashed = any(crash["corner"] == corner["id"] for crash in lap.crashes)
        corners[corner["id"]] = {
            "min_speed": round(min((lap.speed[i] for i in in_bend or ticks), default=0.0), 1),   # m/s, in the bend itself
            "grip_used": round(max((abs(lap.steering[i]) for i in ticks), default=0.0), 2),      # 1.0 = tyres at the limit
            "edge": 0.0 if crashed else round(min((track.half - abs(lap.offset[i]) for i in ticks), default=0.0), 1),   # closest to the edge, metres
            "crashed": crashed,
        }
    return {"time": lap.time, "crashes": len(lap.crashes), "finished": lap.finished, "corners": corners}


def read_tick(obs, track, look=1.2):
    """One moment -> facts about the road ahead. `look` = how many seconds ahead the aiming point is."""
    n, index, speed = track.n, obs["index"], obs["speed"]

    # where to aim: a point on the middle of the road, a bit ahead
    reach = max(8.0, look * speed)
    target = track.point(index + reach)
    angle = math.degrees(_wrap(obs["heading"] - math.atan2(target[1] - obs["y"], target[0] - obs["x"])))

    # how fast is safe: the tightest bend within braking distance
    safe = CAR["top_speed"]
    for ahead in range(0, 120, 4):
        bend_speed = 0.9 * grip_speed(1 / max(abs(track.curvature[(index + ahead) % n]), 1e-6))
        safe = min(safe, math.sqrt(bend_speed ** 2 + 2 * CAR["brake"] * 0.7 * ahead))

    corner = track.corner_at(index)
    to_corner = (corner["start"] - index) % n
    return {
        "speed": round(speed, 1),                       # m/s
        "safe_speed": round(safe, 1),                   # m/s: faster than this and the next bend is too tight
        "aim_angle": round(angle, 1),                   # degrees to the aiming point, + = right
        "offset": obs["offset"],                        # metres from the middle, + = right
        "edge": obs["edge"],                            # metres left before the car is off the road
        "corner": corner["id"],
        "corner_direction": corner["direction"],
        "corner_in": to_corner if to_corner < n / 2 else 0,   # metres to the corner, 0 = in it
    }


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi
