"""The simulator: one car, one lap, one clock.

    from racekit import get_track, run_lap

    def drive(obs):                 # called 4 times per second of race time
        return 1.0, 0.0             # (throttle, steering), both from -1 to +1

    lap = run_lap(get_track("oval"), drive)
    print(lap.time, lap.crashes)

The lap time is RACE time, not the time your computer needs. A driver that
thinks for ten seconds per decision gets the same lap time as a fast one:
the simulator waits.
"""

import math
from dataclasses import dataclass, field

TICK = 0.25          # seconds of race time between two decisions of the driver
SUBSTEP = 0.05       # the physics moves the car in smaller steps than that
CRASH_PENALTY = 5.0  # seconds added when the car leaves the track

CAR = {
    "top_speed": 40.0,   # m/s
    "accel": 12.0,       # m/s^2 at full throttle
    "brake": 25.0,       # m/s^2 at full brake
    "drag": 0.15,        # air resistance: slows the car a little, more at speed
    "grip": 20.0,        # m/s^2 sideways: the tyres cannot turn harder than this
    "max_turn": 1.5,     # rad/s: the fastest the car can rotate at low speed
}


def grip_speed(radius):
    """The fastest speed the tyres can hold on a bend of this radius (metres)."""
    return min(CAR["top_speed"], math.sqrt(CAR["grip"] * max(radius, 0.0)))


@dataclass
class Lap:
    """Everything that happened in one lap."""
    track: object
    time: float = 0.0                 # lap time in seconds, penalties included
    finished: bool = False
    crashes: list = field(default_factory=list)    # one dict per crash: time, index, corner, speed
    radio: list = field(default_factory=list)      # (tick, text): what the driver said
    # one entry per tick:
    t: list = field(default_factory=list)
    x: list = field(default_factory=list)
    y: list = field(default_factory=list)
    heading: list = field(default_factory=list)
    speed: list = field(default_factory=list)
    index: list = field(default_factory=list)
    offset: list = field(default_factory=list)
    throttle: list = field(default_factory=list)
    steering: list = field(default_factory=list)

    @property
    def clean(self):
        return self.finished and not self.crashes

    def __repr__(self):
        state = "FINISHED" if self.finished else "DID NOT FINISH"
        return f"Lap({self.track.name}: {state} {self.time:.2f} s, crashes {len(self.crashes)})"


def run_lap(track, drive, max_time=240.0):
    """Drive one lap from a standing start. `drive(obs)` returns (throttle, steering)
    or a dict {"throttle": .., "steering": .., "say": "radio message"}."""
    lap = Lap(track)
    x, y = map(float, track.point(0))
    heading, speed, index, offset = float(track.heading[0]), 0.0, 0, 0.0
    travelled, time, tick = 0.0, 0.0, 0

    while time < max_time:
        obs = {
            "tick": tick,
            "time": round(time, 2),
            "speed": round(speed, 2),                        # m/s
            "index": index,                                  # metres along the track
            "progress": round(travelled / track.length, 3),  # 0 = start, 1 = lap done
            "offset": round(offset, 2),                      # metres from the centre, + = right
            "edge": round(track.half - abs(offset), 2),      # metres left before the car is off
            "heading_error": round(math.degrees(_angle(track.heading[index] - heading)), 1),  # + = car points right of the road
            "x": round(x, 2), "y": round(y, 2), "heading": round(heading, 4),   # where the car is on the map
        }
        throttle, steering, say = _read_action(drive(obs))
        if say:
            lap.radio.append((tick, say))
        for name, value in (("t", time), ("x", x), ("y", y), ("heading", heading), ("speed", speed),
                            ("index", index), ("offset", offset), ("throttle", throttle), ("steering", steering)):
            getattr(lap, name).append(value)

        for _ in range(round(TICK / SUBSTEP)):
            before = travelled
            x, y, heading, speed, moved = _move(x, y, heading, speed, throttle, steering)
            new_index, offset = track.locate(x, y, index)
            travelled += ((new_index - index + track.n // 2) % track.n - track.n // 2) * 1.0
            index = new_index
            time += SUBSTEP

            if travelled >= track.length:                    # across the line: lap done
                over = (travelled - track.length) / max(travelled - before, 1e-9)
                lap.time = round(time - over * SUBSTEP, 2)
                lap.finished = True
                return lap

            if abs(offset) > track.half:                     # off the track: crash
                lap.crashes.append({"time": round(time, 2), "index": index, "speed": round(speed, 1),
                                    "corner": track.corner_at(index)["id"], "x": x, "y": y})
                x, y = map(float, track.point(index))        # marshals put the car back in the middle,
                heading, speed, offset = float(track.heading[index]), 0.0, 0.0   # standing still,
                time += CRASH_PENALTY                        # and that takes a while
                break
        tick += 1

    lap.time = round(time, 2)
    return lap


def _move(x, y, heading, speed, throttle, steering, dt=SUBSTEP):
    """Physics for one small step. Returns the new x, y, heading, speed and the distance moved."""
    if throttle >= 0:
        accel = throttle * CAR["accel"]
    else:
        accel = throttle * CAR["brake"]
    accel -= CAR["drag"] * speed
    new_speed = min(max(speed + accel * dt, 0.0), CAR["top_speed"])     # no reverse gear
    mid_speed = (speed + new_speed) / 2

    # Steering asks for a share of what the tyres can do. The faster the car,
    # the less it can turn: turn rate = grip / speed. This is why corners need braking.
    turn_limit = min(CAR["max_turn"], CAR["grip"] / max(mid_speed, 0.1))
    new_heading = heading - steering * turn_limit * dt                  # + steering = to the right
    mid_heading = (heading + new_heading) / 2
    moved = mid_speed * dt
    return (x + moved * math.cos(mid_heading), y + moved * math.sin(mid_heading),
            new_heading, new_speed, moved)


def _read_action(action):
    """Accept (throttle, steering) or a dict; clip both to -1..+1."""
    say = None
    if isinstance(action, dict):
        say = action.get("say")
        action = (action.get("throttle", 0.0), action.get("steering", 0.0))
    try:
        throttle, steering = float(action[0]), float(action[1])
    except (TypeError, ValueError, IndexError):
        throttle, steering = 0.0, 0.0
    if not (math.isfinite(throttle) and math.isfinite(steering)):
        throttle, steering = 0.0, 0.0
    return max(-1.0, min(1.0, throttle)), max(-1.0, min(1.0, steering)), say


def _angle(a):
    """Wrap an angle to -pi..+pi."""
    return (a + math.pi) % (2 * math.pi) - math.pi
