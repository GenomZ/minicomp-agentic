"""HANDS: drive the car, every tick. Plain code, no model.

The hands get a plan from the brain ("take T3 at 1.05") and turn it into
throttle and steering, four times per second.

Three steps:
    1. racing_line   which path to follow (how much to cut the corners)
    2. speed_plan    how fast to be at every metre of that path
    3. drive         every tick: steer to the path, hold the planned speed
"""

import math
import numpy as np

from racekit import CAR, TICK
from racekit.track import curvature_of


class Hands:
    def __init__(self, track, corner_speed, config):
        self.track = track
        self.lookahead = config["lookahead"]
        self.path = racing_line(track, config["line"])
        self.speed = speed_plan(track, self.path, corner_speed)

    def drive(self, obs):
        """One decision: (throttle, steering)."""
        n, speed = self.track.n, obs["speed"]

        # --- steering: aim at a point further down the path
        reach = max(6.0, self.lookahead * speed)                       # metres ahead
        target = self.path[(obs["index"] + int(reach)) % n]
        dx, dy = target[0] - obs["x"], target[1] - obs["y"]
        angle = _wrap(obs["heading"] - math.atan2(dy, dx))             # + = target is to the right
        bend = 2 * math.sin(angle) / max(math.hypot(dx, dy), 1.0)      # the arc that reaches the target
        turn_limit = min(CAR["max_turn"], CAR["grip"] / max(speed, 0.1))
        steering = speed * bend / turn_limit                           # share of the grip we need

        # --- throttle: be at the planned speed one tick from now
        wanted = self.speed[(obs["index"] + int(speed * TICK) + 1) % n]
        change = (wanted - speed) / TICK + CAR["drag"] * speed          # m/s^2 we need (drag eats some)
        throttle = change / CAR["accel"] if change > 0 else change / CAR["brake"]

        return max(-1.0, min(1.0, throttle)), max(-1.0, min(1.0, steering))


def racing_line(track, line):
    """Bend the path as little as possible while staying on the road: wide in,
    tight at the apex, wide out. A path that bends less can be driven faster.
    line = 0: stay in the middle of the road.  line = 1: use all of the road."""
    room = line * (track.half - 1.0)                                   # metres we may leave the middle
    right = np.column_stack([np.sin(track.heading), -np.cos(track.heading)])
    sideways = np.zeros(track.n)                                       # metres, + = right
    for reach in (32, 16, 8, 4, 2):                                    # coarse first, then fine
        for _ in range(150):
            path = track.xy + sideways[:, None] * right
            bend = np.roll(path, reach, axis=0) - 2 * path + np.roll(path, -reach, axis=0)
            push = np.roll(bend, reach, axis=0) - 2 * bend + np.roll(bend, -reach, axis=0)
            sideways = np.clip(sideways - 0.05 * (push * right).sum(axis=1), -room, room)
    return track.xy + sideways[:, None] * right


def speed_plan(track, path, corner_speed, braking=0.9):
    """Target speed at every point of the path.
    corner_speed: {"T1": 1.0, ...}   1.0 = the grip limit of that bend, 1.1 = 10 % over it
    braking:      the share of the brakes the plan counts on (the rest is a reserve)"""
    radius = 1 / np.maximum(np.abs(curvature_of(path)), 1e-6)
    limit = np.minimum(CAR["top_speed"], np.sqrt(CAR["grip"] * radius))
    factor = np.array([corner_speed.get(track.corners[k]["id"], 1.0) for k in track.sector])
    speed = np.minimum(CAR["top_speed"], limit * factor)

    step = np.hypot(*(np.roll(path, -1, axis=0) - path).T)
    slow_down = 2 * CAR["brake"] * braking * step
    for _ in range(2):                                                 # walk backwards, twice round
        for i in range(track.n - 1, -1, -1):
            nxt = (i + 1) % track.n
            speed[i] = min(speed[i], math.sqrt(speed[nxt] ** 2 + slow_down[i]))
    return speed


def _smooth(values, window):
    kernel = np.hanning(window + 2)[1:-1]
    kernel /= kernel.sum()
    padded = np.concatenate([values[-window:], values, values[:window]])
    return np.convolve(padded, kernel, mode="same")[window:-window]


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi
