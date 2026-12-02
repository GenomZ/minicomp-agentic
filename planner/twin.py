"""THE TWIN: the simulator again, in PyTorch, so that the lap time has a gradient.

racekit/sim.py moves the car with plain Python numbers. To train a network to make a lap
SHORTER we must know, for every throttle and steering value of a plan, which way to move it
to win time. PyTorch can tell us, if every step of the car is done with PyTorch numbers:
it remembers how each number was made and can go back through the whole lap
(backpropagation through the simulator).

    twin = Twin(track)
    drive = twin.drive(plan)                      # plan: tensor (batch, 2, ticks): throttle and line
    drive = twin.drive(plan, line=False)          #                                 throttle and steering
    time, finished = lap_time(drive, twin)        # seconds, one per plan, with a gradient
    time.sum().backward()                         # plan.grad: seconds per unit of throttle and steering, every tick

The car is the same: the same physics (racekit/sim.py: _move, copied line by line), the
same 5 small steps per tick, the same way to find the car on the track. Two things differ:

    crash   the real simulator puts the car back in the middle and adds 5 s. That jump has
            no gradient, so the twin lets the car drive on and measures how far past the
            edge it went (`wall`). The real simulator stays the judge: plans are checked there.
    line    the real simulator counts whole metres. The twin also counts the part of a metre,
            so the lap time changes a little when the plan changes a little.
"""

import numpy as np
import torch

from racekit import CAR, TICK
from racekit.sim import SUBSTEP
from .follower import steer_twin

SUBSTEPS = round(TICK / SUBSTEP)          # 5 small steps per tick, as in run_lap
F64 = {"dtype": torch.float64}            # the real simulator computes in double precision: so does the twin


class Twin:
    def __init__(self, track):
        self.track, self.n, self.length, self.half = track, track.n, float(track.length), track.half
        heading = track.heading
        self.xy = torch.tensor(track.xy, **F64)                                                   # (n, 2): the middle of the road
        self.ahead = torch.tensor(np.column_stack([np.cos(heading), np.sin(heading)]), **F64)    # unit vector along the road
        self.right = torch.tensor(np.column_stack([np.sin(heading), -np.cos(heading)]), **F64)   # unit vector across, + = right
        self.road = torch.tensor(heading, **F64)                                                  # direction of the road (for the follower)
        self.bend = torch.tensor(track.curvature, **F64)                                          # 1/radius, + = right (for the follower)
        self.start = float(track.xy[0, 0]), float(track.xy[0, 1]), float(heading[0])
        self.window = torch.arange(-10, 40)                                                       # the search window of Track.locate

    def drive(self, plan, line=True):
        """Drive a batch of plans from a standing start. plan: tensor (batch, 2, ticks), for every tick:
        line=True    throttle and the line; the follower (planner/follower.py) steers to the line
        line=False   throttle and steering, eyes closed
        Returns a dict of tensors with one column per small step, shape (batch, ticks * 5):
            travelled   metres along the road since the start (the line is at track.length)
            offset      metres from the middle of the road, + = right
            speed       m/s"""
        plan = plan.to(torch.float64)
        plan = plan + (plan.clamp(-1, 1) - plan).detach()      # the simulator clips to -1..+1; the gradient passes anyway
        batch, _, ticks = plan.shape
        x, y, heading = (torch.full((batch,), value, **F64) for value in self.start)
        speed, offset = torch.zeros(batch, **F64), torch.zeros(batch, **F64)
        index = torch.zeros(batch, dtype=torch.long)
        whole = torch.zeros(batch, dtype=torch.long)             # whole metres travelled, counted as run_lap counts them

        travelled, offsets, speeds = [], [], []
        for tick in range(ticks):
            throttle = plan[:, 0, tick]
            if line:
                steering = steer_twin(self, speed, index, heading, offset, plan[:, 1, tick])
            else:
                steering = plan[:, 1, tick]
            for _ in range(SUBSTEPS):
                x, y, heading, speed = move(x, y, heading, speed, throttle, steering)
                new_index, along, offset = self.locate(x, y, index)
                whole = whole + (new_index - index + self.n // 2) % self.n - self.n // 2
                index = new_index
                travelled.append(whole + along)                  # whole metres + the part of a metre (with a gradient)
                offsets.append(offset)
                speeds.append(speed)
        return {"travelled": torch.stack(travelled, 1), "offset": torch.stack(offsets, 1), "speed": torch.stack(speeds, 1)}

    def locate(self, x, y, near):
        """Track.locate for a batch. WHICH point of the middle line is nearest is a choice (no gradient);
        WHERE the car is from that point, along the road and across it, has a gradient."""
        window = (near[:, None] + self.window[None, :]) % self.n                                   # (batch, 50) candidates
        gap = (self.xy[window, 0] - x.detach()[:, None]) ** 2 + (self.xy[window, 1] - y.detach()[:, None]) ** 2
        index = window.gather(1, gap.argmin(dim=1, keepdim=True)).squeeze(1)
        dx, dy = x - self.xy[index, 0], y - self.xy[index, 1]
        along = dx * self.ahead[index, 0] + dy * self.ahead[index, 1]
        across = dx * self.right[index, 0] + dy * self.right[index, 1]
        return index, along, across


def move(x, y, heading, speed, throttle, steering, dt=SUBSTEP):
    """racekit/sim.py: _move, line by line, with PyTorch numbers (a batch of cars at once)."""
    accel = torch.where(throttle >= 0, throttle * CAR["accel"], throttle * CAR["brake"])
    accel = accel - CAR["drag"] * speed
    new_speed = (speed + accel * dt).clamp(0.0, CAR["top_speed"])                 # no reverse gear
    mid_speed = (speed + new_speed) / 2
    turn_limit = (CAR["grip"] / mid_speed.clamp(min=0.1)).clamp(max=CAR["max_turn"])
    new_heading = heading - steering * turn_limit * dt                            # + steering = to the right
    mid_heading = (heading + new_heading) / 2
    moved = mid_speed * dt
    return x + moved * torch.cos(mid_heading), y + moved * torch.sin(mid_heading), new_heading, new_speed


def lap_time(drive, twin, slow=10.0):
    """The lap time of every plan in seconds, with a gradient, and whether it reached the line.
    Between the two small steps around the line it interpolates, as run_lap does.
    A plan that does not reach the line: the time of the whole plan, plus the missing metres at `slow` m/s."""
    travelled = drive["travelled"]
    steps = travelled.shape[1]
    over = travelled >= twin.length
    finished = over.any(dim=1)
    k = over.to(torch.float64).argmax(dim=1)                                      # the first small step past the line
    after = travelled.gather(1, k[:, None]).squeeze(1)                            # metres at time (k + 1) * dt
    before = travelled.gather(1, (k - 1).clamp(min=0)[:, None]).squeeze(1)        # metres at time k * dt
    before = torch.where(k > 0, before, torch.zeros_like(before))                 # (step 0 starts on the line)
    share = (twin.length - before) / (after - before).clamp(min=1e-6)             # where between the two steps the line is
    done = (k + share) * SUBSTEP
    not_done = steps * SUBSTEP + (twin.length - travelled[:, -1]).clamp(min=0) / slow
    return torch.where(finished, done, not_done), finished


def wall(drive, twin, margin=0.5):
    """How far past the edge the plans drove, before the line: the sum of (metres past the edge)² × seconds.
    The edge here is `margin` metres inside the real edge, so a plan keeps a little reserve.
    After the first metre the penalty grows in a straight line, not squared: a plan that is lost far
    off the road (the twin does not crash) must not drown all the other plans of the batch."""
    before_line = (drive["travelled"] < twin.length).to(torch.float64)          # after the line nothing counts
    past = (drive["offset"].abs() - (twin.half - margin)).clamp(min=0)
    penalty = torch.where(past < 1, past ** 2, 2 * past - 1)
    return (penalty * before_line).sum(dim=1) * SUBSTEP
