"""THE MATRIX: one lap as a picture. Rows = what the driver feels and does, columns = ticks.

    from planner import matrix
    grid = matrix.of_lap(lap, ticks=104)      # numpy array, shape (11, 104)
    matrix.ROWS                               # the name and the meaning of every row

Every column is one tick (0.25 s of race time). The lap fills the first columns. The
columns after the line are zero, and the row "on_lap" says where the lap ended.

Every row is divided by a fixed number, so that all rows live between about -1 and +1.
A network learns badly when one row is in hundreds and the next in hundredths.
"""

import math

import numpy as np

from racekit import CAR
from .follower import ROOM

ROWS = {                    # name: what it is, and what it is divided by
    # --- what the driver feels --------------------------------------------------------------
    "speed":         "m/s, divided by the top speed (40)",
    "offset":        "metres from the middle of the road, + = right, divided by half the width of the road",
    "heading_error": "radians between the car and the road, + = the car points right of the road, divided by 0.5",
    "progress":      "share of the lap done: 0 at the start, 1 at the line",
    "bend_here":     "how tight the road is where the car is: 1/radius, + = right bend, times 20",
    "bend_20m":      "the same, 20 metres ahead",
    "bend_50m":      "the same, 50 metres ahead",
    "safe_speed":    "m/s: the fastest the next bends allow (as in driver/senses.py), divided by the top speed",
    # --- what the driver does ---------------------------------------------------------------
    "throttle":      "-1 = full brake ... +1 = full power",
    "steering":      "-1 = full left ... +1 = full right",
    # --- where the lap is -------------------------------------------------------------------
    "on_lap":        "1 while the lap runs, 0 after the line",
}
NAMES = list(ROWS)


def of_lap(lap, ticks):
    """A lap (from run_lap) -> the matrix, numpy array of shape (rows, ticks). The lap must fit in `ticks` columns."""
    track, n = lap.track, lap.track.n
    index = np.asarray(lap.index)
    driven = len(index)
    if driven > ticks:
        raise ValueError(f"this lap has {driven} ticks and the matrix only {ticks} columns: make the matrix wider")

    metres = (np.diff(index, prepend=index[0]) + n // 2) % n - n // 2         # metres along the road in every tick
    rows = {
        "speed": np.asarray(lap.speed) / CAR["top_speed"],
        "offset": np.asarray(lap.offset) / track.half,
        "heading_error": _wrap(track.heading[index] - np.asarray(lap.heading)) / 0.5,
        "progress": np.cumsum(metres) / n,
        "bend_here": track.curvature[index] * 20,
        "bend_20m": track.curvature[(index + 20) % n] * 20,
        "bend_50m": track.curvature[(index + 50) % n] * 20,
        "safe_speed": safe_speeds(track)[index] / CAR["top_speed"],
        "throttle": np.asarray(lap.throttle),
        "steering": np.asarray(lap.steering),
        "on_lap": np.ones(driven),
    }
    grid = np.zeros((len(NAMES), ticks), dtype=np.float32)
    for row, name in enumerate(NAMES):
        grid[row, :driven] = rows[name]
    return grid


def start_plan(lap, ticks, line=True):
    """The lap written as a plan, shape (2, ticks), zeros after the line. The decoder writes a change to this.
    line=True    throttle, and where on the road the car was as a line (-1 = 1 m from the left edge ... +1 = 1 m from the right)
    line=False   throttle and steering, exactly as the simulator got them (replayed, they give the same lap again)"""
    out = np.zeros((2, ticks))
    driven = len(lap.t)
    out[0, :driven] = lap.throttle
    if line:
        out[1, :driven] = np.clip(np.asarray(lap.offset) / (lap.track.half - ROOM), -1, 1)
    else:
        out[1, :driven] = lap.steering
    return out


def width(laps, spare=0.15, unit=8):
    """How many columns the matrix needs: the longest of the laps plus `spare` (a share),
    rounded up to a multiple of `unit` (the encoder halves the columns a few times, so they must divide)."""
    longest = max(len(lap.t) for lap in laps)
    return int(math.ceil(longest * (1 + spare) / unit) * unit)


def safe_speeds(track):
    """The safe speed at every metre of the track: the tightest bend within braking distance.
    The same rule as read_tick in driver/senses.py, for all points at once."""
    bend = 0.9 * np.minimum(CAR["top_speed"], np.sqrt(CAR["grip"] / np.maximum(np.abs(track.curvature), 1e-6)))
    safe = np.full(track.n, CAR["top_speed"])
    for ahead in range(0, 120, 4):
        safe = np.minimum(safe, np.sqrt(np.roll(bend, -ahead) ** 2 + 2 * CAR["brake"] * 0.7 * ahead))
    return safe


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi
