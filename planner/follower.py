"""THE FOLLOWER: the only part of the planner that looks at the road while the car drives.

The plan says, for every tick, how much throttle and WHERE ON THE ROAD the car should be
(the line: -1 = 1 metre from the left edge, 0 = the middle, +1 = 1 metre from the right edge).
The follower turns the line into steering, every tick, with two terms:

    bend     the steering this bend needs at this speed (from the curvature of the track)
    reflex   the reflex of notebook 1: steer back when the car points away from the road,
             or sits away from the line

Why not let the plan steer directly (CNN_CONFIG plan="pedals")? Then the car drives with its
eyes closed: a tiny change of the steering early in the lap moves the car metres away later on,
because the steering turns the car and the turning moves it. The gradient of the lap time is
then almost useless, and training finds hardly anything. With the follower a change of the line
at one tick changes the lap near that tick, and training works.

The same rule twice: with plain numbers for the real simulator, with PyTorch numbers for the twin.
"""

import math

import torch

from racekit import CAR

ROOM = 1.0       # metres a line of -1 or +1 keeps from the edge of the road


def steer(obs, track, line):
    """For the real simulator: obs from run_lap, the line of this tick (-1..+1) -> steering."""
    speed = obs["speed"]
    turn_limit = min(CAR["max_turn"], CAR["grip"] / max(speed, 0.1))
    bend = speed * track.curvature[obs["index"]] / turn_limit                     # steering this bend needs
    reflex = -obs["heading_error"] / 15 - (obs["offset"] - line * (track.half - ROOM)) / 4
    return bend + reflex


def steer_twin(twin, speed, index, heading, offset, line):
    """For the twin: the same rule, for a batch of cars, with PyTorch numbers. The car's numbers are
    rounded as run_lap rounds them in obs (so twin and simulator stay the same); the gradient passes the rounding."""
    speed, offset = _rounded(speed, 2), _rounded(offset, 2)
    heading_error = _rounded(torch.rad2deg((twin.road[index] - heading + math.pi) % (2 * math.pi) - math.pi), 1)
    turn_limit = (CAR["grip"] / speed.clamp(min=0.1)).clamp(max=CAR["max_turn"])
    bend = speed * twin.bend[index] / turn_limit
    reflex = -heading_error / 15 - (offset - line * (twin.half - ROOM)) / 4
    return (bend + reflex).clamp(-1, 1)                                            # the simulator clips too


def _rounded(value, digits):
    scale = 10.0 ** digits
    return value + (torch.round(value * scale) / scale - value).detach()
