"""SENSES, more of them: new facts from the same lap.

The standard senses keep four facts per corner. A lap holds much more: nine numbers
for every tick (lap.t, .x, .y, .heading, .speed, .index, .offset, .throttle, .steering).
Every fact here is a few lines that boil those lists down in another way.

    from lab import drive, senses_plus
    session = drive(track, dict(CONFIG, sense=senses_plus.read_lap))
    session.memory.last()["facts"]["corners"]["T3"]

    seconds        time spent in the sector of this corner (a crash penalty included)
    at_limit       seconds with the tyres at the limit        grip_used says IF, this says HOW LONG
    off_line       metres: the furthest the car was from the line the hands wanted to drive
    outside_room   metres left to the OUTSIDE edge of the bend    edge mixes the inside and the outside
    caused_crash   True = this corner threw the car off the road, wherever it then left it
    tested         False = there was a crash just before: the car arrived slowly, this lap says nothing here
"""

import math

from racekit import TICK
from driver import senses


def read_lap(lap):
    """The standard facts plus the new ones, per corner."""
    track = lap.track
    facts = senses.read_lap(lap)
    path = getattr(lap, "path", track.xy)             # the line of the hands (lab.drive stores it), else the middle of the road
    seconds = sector_seconds(lap)
    crashed = [crash["corner"] for crash in lap.crashes]            # where the car left the road
    blamed = [to_blame(lap, crash) for crash in lap.crashes]        # which corner caused it
    for k, corner in enumerate(track.corners):
        ticks = [i for i, index in enumerate(lap.index) if track.sector[index] == k and lap.t[i] > 3.0]   # not the standing start
        outside = 1 if corner["direction"] == "left" else -1                 # the outside of a left bend is on the right (+)
        facts["corners"][corner["id"]].update({
            "seconds": round(seconds[k], 2),
            "at_limit": sum(TICK for i in ticks if abs(lap.steering[i]) > 0.97),
            "off_line": round(max((math.hypot(lap.x[i] - path[lap.index[i]][0], lap.y[i] - path[lap.index[i]][1])
                                   for i in ticks), default=0.0), 1),
            "outside_room": round(min((track.half - outside * lap.offset[i] for i in ticks), default=track.half), 1),
            "caused_crash": corner["id"] in blamed,
            "tested": corner["id"] not in crashed and (k == 0 or track.corners[k - 1]["id"] not in crashed),
        })
    return facts


def to_blame(lap, crash):
    """Which corner caused this crash? A car that leaves the road before the bend has really begun
    (less than 10 m into it) was thrown out by the corner before."""
    track = lap.track
    k = [corner["id"] for corner in track.corners].index(crash["corner"])
    into_bend = (crash["index"] - track.corners[k]["start"] + track.n // 2) % track.n - track.n // 2
    return track.corners[k - 1]["id"] if into_bend < 10 else crash["corner"]


def time_at(lap, metres):
    """Race time at which the car was `metres` along the lap (a straight-line guess between two ticks)."""
    for i in range(1, len(lap.index)):
        if lap.index[i] >= metres:
            share = (metres - lap.index[i - 1]) / max(lap.index[i] - lap.index[i - 1], 1)
            return lap.t[i - 1] + share * (lap.t[i] - lap.t[i - 1])
    return lap.time


def sector_seconds(lap):
    """Seconds spent in each sector. A sector = a corner and half of the straight on each side of it."""
    track = lap.track
    borders = [0] + [i for i in range(1, track.n) if track.sector[i] != track.sector[i - 1]] + [track.n]
    seconds = [0.0] * len(track.corners)
    for start, end in zip(borders, borders[1:]):
        seconds[track.sector[start]] += time_at(lap, end) - time_at(lap, start)
    return seconds
