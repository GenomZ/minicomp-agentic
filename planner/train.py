"""TRAINING: a network that writes a plan for every tick, trained to make the lap short.

    from planner import CNN_CONFIG, train
    planner = train(CNN_CONFIG)              # practice on the tracks in CNN_CONFIG["tracks"]
    lap = planner.drive_lap("oval")          # a plan, driven in the REAL simulator
    show.lap(lap)

One training step:

    1. PICK     a few laps from the pool: laps driven by the hands of the lap driver (driver/hands.py)
    2. ENCODE   every lap as a matrix (planner/matrix.py), then the encoder -> a code
    3. DECODE   the code, then the decoder -> a change for every tick.
                The plan = the lap's own throttle and line + the change
    4. DRIVE    the plans in the twin (planner/twin.py): the simulator, in PyTorch.
                The follower (planner/follower.py) steers the car to the line of the plan
    5. SCORE    the loss = the twin's lap time + a penalty for driving past the edge
    6. LEARN    PyTorch goes back through the twin and the network: which way should every weight
                move to make the lap shorter? Move them a little (Adam, the usual optimiser).

Nobody shows the network a good lap. Its only teacher is the lap time.

THE EXAM. Every `check_every` steps the plans are driven in the real simulator (racekit/sim.py),
without any help: at tick k the car gets column k of the plan, whatever happened before.
The planner keeps the network of its best exam, as the learner of notebook 10 keeps its best table.

Everything runs on the processor. The twin is thousands of tiny steps, one after the other:
a graphics card does not make that faster.
"""

import copy
import random
import time

import numpy as np
import torch

from racekit import get_track, run_lap, TICK
from driver.hands import Hands
from . import matrix
from .follower import steer
from .net import EncoderDecoder
from .vit import VisionTransformer
from .twin import Twin, SUBSTEPS, lap_time, wall

CNN_CONFIG = {
    "name": "My Planner",             # shown on your result card
    "model": "a CNN encoder-decoder, trained through the simulator",      # shown on your result card

    # --- THE PLAN: what the decoder writes for every tick ---------------------------------
    "plan": "line",                   # "line"   = throttle and where on the road; the follower (planner/follower.py) steers
                                      # "pedals" = throttle and steering, eyes closed (try it: training finds hardly anything)

    # --- START LAPS: what the network is shown ------------------------------------------
    "tracks": ["oval"],               # practice tracks
    "start_laps": 16,                 # laps per track, driven by the hands (driver/hands.py), each with other random knobs
    "start_speed": (0.75, 1.0),       # range of the random corner speed (1.0 = the grip limit of each bend)
    "line": (0.2, 0.9),               # range of the random line (0 = middle of the road ... 1 = all of it)
    "lookahead": (0.6, 1.0),          # range of the random lookahead (seconds)
    "spare": 0.15,                    # the matrix has 15 % more columns than the slowest start lap has ticks

    # --- THE NETWORK ---------------------------------------------------------------------
    "network": "cnn",                 # "cnn" = convolutions (planner/net.py), "vit" = a vision transformer (planner/vit.py)
    "width": 32,                      # cnn: filters per layer
    "code": 8,                        # cnn: rows of the code in the middle
    "layers": 3,                      # cnn: each layer halves the columns: 3 layers = one column of the code per 8 ticks (2 s)
    "kernel": 5,                      # cnn: ticks seen by the first window of the encoder and the last of the decoder
    "patch": 8,                       # vit: ticks per patch (8 = 2 s, one column of the code per 8 ticks, as in the cnn)
    "dim": 32,                        # vit: numbers per token
    "heads": 4,                       # vit: attention heads: each looks at the lap in its own way
    "depth": 3,                       # vit: transformer blocks
    "residual": True,                 # True = the decoder writes a CHANGE to the lap it was shown
                                      # False = it writes the whole plan from nothing (much harder: try it)

    # --- TRAINING ------------------------------------------------------------------------
    "steps": 300,                     # training steps
    "batch": 8,                       # laps per track in one step
    "learning_rate": 1e-3,            # how far the weights move in one step (3e-4 = steadier, but learns less)
    "clip": 1.0,                      # a spike in the gradient is cut to this length: one bad lap cannot throw the network away
    "seed": 1,                        # the dice: the first weights, the start laps, the batches

    # --- THE LOSS: what "good" means -----------------------------------------------------
    "wall_margin": 0.5,               # metres: in the twin, the edge is this much inside the real edge
    "wall_weight": 20.0,              # seconds of penalty per (metre past that edge)² per second

    # --- THE EXAM ------------------------------------------------------------------------
    "check_every": 25,                # steps between two exams in the real simulator
    "check_laps": 4,                  # start laps per track at every exam (always the same ones)
    "learn_from_own_laps": True,      # True = clean exam laps join the pool: the network also learns to improve its own plans
}

# the same knobs, with the transformer as the network
VIT_CONFIG = dict(CNN_CONFIG, network="vit", name="My Transformer", model="a vision transformer, trained through the simulator")


def build_network(config):
    """The network of the config: the CNN (planner/net.py) or the transformer (planner/vit.py)."""
    rows = len(matrix.NAMES)
    if config["network"] == "vit":
        return VisionTransformer(rows, config["patch"], config["dim"], config["heads"], config["depth"])
    return EncoderDecoder(rows, config["width"], config["code"], config["layers"], config["kernel"])


class Place:
    """One track, ready for the planner: the track, its twin, the width of its matrix, and the laps to show."""

    def __init__(self, track, twin, ticks, start):
        self.track, self.twin, self.ticks = track, twin, ticks
        self.start = start            # the start laps, as entries (lap, matrix, start plan)
        self.own = []                 # clean exam laps of the network itself (with learn_from_own_laps)
        self.dropped = 0              # start laps left out because their plan crashes

    @property
    def pool(self):
        """The laps a training batch is picked from."""
        return self.start + self.own


class Planner:
    """The network and everything around it: the tracks with their twins and start laps, and the history."""

    def __init__(self, config=CNN_CONFIG):
        self.config = dict(config)
        torch.manual_seed(config["seed"])
        self.dice = random.Random(config["seed"])          # which laps go into a batch
        self.net = build_network(config)
        self.places = {}              # track name -> Place
        self.history = []             # one dict per training step and track: the twin's lap times, the wall
        self.exams = []               # one dict per exam and track: step, the laps shown, the real laps of their plans
        self.best_step = 0            # the exam whose network was kept
        self.seconds = 0.0            # how long the training took
        self.line = config["plan"] == "line"     # True: the plans hold a line, and the follower steers

    def add_track(self, track):
        """Get a track ready (a name or a Track): drive its start laps, size its matrix, build its twin."""
        track = get_track(track) if isinstance(track, str) else track
        if track.name not in self.places:
            laps = start_laps(track, self.config)
            ticks = matrix.width(laps, self.config["spare"], self.net.shrink)
            entries = [self.entry(lap, ticks) for lap in laps]
            # a start lap is only a good start if its plan drives a clean lap too (the follower cannot hold every line of the hands)
            entries = [entry for entry in entries if drive_plan(track, entry["start"], self.line).clean]
            if not entries:
                raise RuntimeError(f"no start lap on {track.name} whose plan the follower can drive: lower the start_speed range")
            self.places[track.name] = Place(track, Twin(track), ticks, entries)
            self.places[track.name].dropped = len(laps) - len(entries)
        return self.places[track.name]

    def entry(self, lap, ticks):
        """A lap, ready for the network: the lap, its matrix, the lap written as a plan."""
        return {"lap": lap, "matrix": matrix.of_lap(lap, ticks), "start": matrix.start_plan(lap, ticks, self.line)}

    def plans(self, entries):
        """ENCODE and DECODE a batch of laps. Returns the plans: tensor (batch, 2, ticks), with a gradient."""
        grid = torch.tensor(np.stack([entry["matrix"] for entry in entries]))
        change = self.net(grid).to(torch.float64)
        if not self.config["residual"]:
            return change                                                   # the decoder writes the whole plan
        start = torch.tensor(np.stack([entry["start"] for entry in entries]))
        return start + change                                               # the lap it was shown + the change

    def plan(self, lap, track=None):
        """The plan for one lap: numpy array (2, ticks), for every tick throttle and line (or steering, plan="pedals")."""
        place = self.add_track(track or lap.track)
        with torch.no_grad():
            return self.plans([self.entry(lap, place.ticks)])[0].numpy()

    def drive_lap(self, track=None, start=0, rounds=1):
        """Plan a lap and drive it in the REAL simulator. Returns the real lap.
        track    a name or a Track. Default: the first practice track. A new track gets its start laps first.
        start    which start lap the network is shown (a number), or a Lap of your own on that track
        rounds   1 = one plan. 3 = plan, drive, show the network its own lap, plan again: three times.
                 Returns the best lap of the rounds (clean first). It stops early after a crash.
        The lap has two extra fields: lap.plan (the plan it drove) and lap.shown (the lap the network was shown)."""
        place = self.add_track(track or self.config["tracks"][0])
        shown = place.start[start]["lap"] if isinstance(start, int) else start
        best = None
        for _ in range(rounds):
            plan = self.plan(shown, place.track)
            lap = drive_plan(place.track, plan, self.line)
            lap.plan, lap.shown = plan, shown
            if best is None or _score(lap) < _score(best):
                best = lap
            if not lap.clean or len(lap.t) > place.ticks:
                break                                                       # a crashed lap is no lap to start from
            shown = lap
        return best

    def exam(self, step):
        """Drive the plans for the first `check_laps` start laps of every practice track in the REAL simulator.
        Returns a score, smaller is better: first the number of laps that are not clean, then the mean lap time."""
        not_clean, mean_time = 0, 0.0
        for name in self.config["tracks"]:
            place = self.places[name]
            entries = place.start[:self.config["check_laps"]]
            with torch.no_grad():
                plans = self.plans(entries).numpy()
            laps = [drive_plan(place.track, plan, self.line) for plan in plans]
            self.exams.append({"step": step, "track": name, "shown": [entry["lap"] for entry in entries], "laps": laps})
            if self.config["learn_from_own_laps"] and step > 0:
                fits = [lap for lap in laps if lap.clean and len(lap.t) <= place.ticks]
                place.own = (place.own + [self.entry(lap, place.ticks) for lap in fits])[-len(place.start):]   # keep the newest
            not_clean += sum(not lap.clean for lap in laps)
            mean_time += float(np.mean([lap.time for lap in laps]))
        return not_clean, mean_time


def train(config=CNN_CONFIG, quiet=False):
    """Practice: config["steps"] training steps on the tracks of config["tracks"].
    Returns the planner, with the network of its best exam."""
    started = time.time()
    planner = Planner(config)
    for name in config["tracks"]:
        place = planner.add_track(name)
        if not quiet:
            times = [entry["lap"].time for entry in place.start]
            print(f"{name}: {len(times)} start laps from {min(times):.2f} to {max(times):.2f} s "
                  f"({place.dropped} dropped: their plan crashes) | "
                  f"matrix {len(matrix.NAMES)} x {place.ticks} | {place.ticks * SUBSTEPS} small steps in the twin per plan")
    optimiser = torch.optim.Adam(planner.net.parameters(), lr=config["learning_rate"])

    best = planner.exam(0)                                    # before training: the plans are the start laps
    best_weights = copy.deepcopy(planner.net.state_dict())
    if not quiet:
        _print_exam(planner, 0)

    for step in range(1, config["steps"] + 1):
        optimiser.zero_grad()
        for name in config["tracks"]:
            place = planner.places[name]
            batch = planner.dice.sample(place.pool, min(config["batch"], len(place.pool)))
            loss, report = loss_of(planner.plans(batch), place.twin, config)
            loss.backward()                                   # the gradients of all tracks add up
            planner.history.append(dict(report, step=step, track=name))
        torch.nn.utils.clip_grad_norm_(planner.net.parameters(), config["clip"])
        optimiser.step()

        if step % config["check_every"] == 0 or step == config["steps"]:
            score = planner.exam(step)
            if score < best:
                best, planner.best_step, best_weights = score, step, copy.deepcopy(planner.net.state_dict())
            if not quiet:
                _print_exam(planner, step)

    planner.net.load_state_dict(best_weights)                 # keep what worked best in the real simulator
    planner.seconds = time.time() - started
    if not quiet:
        print(f"best exam after {planner.best_step} steps | {planner.net.size()} weights | you waited {time.time() - started:.0f} s")
    return planner


def loss_of(plans, twin, config):
    """Drive the plans in the twin. The loss = lap time + wall_weight x (past the edge) + a pull back into -1..+1.
    Returns the loss (one number, with a gradient) and a report of what happened."""
    drive = twin.drive(plans, line=config["plan"] == "line")
    seconds, finished = lap_time(drive, twin)
    past_edge = wall(drive, twin, config["wall_margin"])
    outside = ((plans.abs() - 1).clamp(min=0) ** 2).sum(dim=(1, 2))         # the simulator clips: keep the plan near -1..+1
    loss = (seconds + config["wall_weight"] * past_edge + outside).mean()
    report = {"time": seconds.mean().item(), "best": seconds.min().item(), "wall": past_edge.mean().item(),
              "finished": finished.double().mean().item(), "loss": loss.item()}
    return loss, report


def start_laps(track, config):
    """Laps driven by the hands of the lap driver (driver/hands.py), each with other random knobs.
    Only clean laps are kept. They are what the network is shown: "here is a lap, make it faster"."""
    dice = random.Random(f"{config['seed']}-{track.name}")     # the same start laps for a track, whatever else happened
    laps, tries = [], 0
    while len(laps) < config["start_laps"] and tries < 4 * config["start_laps"]:
        tries += 1
        knobs = {"line": dice.uniform(*config["line"]), "lookahead": dice.uniform(*config["lookahead"])}
        corner_speed = dice.uniform(*config["start_speed"])
        hands = Hands(track, {corner["id"]: corner_speed for corner in track.corners}, knobs)
        lap = run_lap(track, hands.drive)
        if lap.clean:
            lap.knobs = {name: round(value, 2) for name, value in dict(knobs, start_speed=corner_speed).items()}
            laps.append(lap)
    if not laps:
        raise RuntimeError(f"no clean start lap on {track.name} in {tries} tries: lower the start_speed range")
    return laps


def drive_plan(track, plan, line=True):
    """Drive a plan in the REAL simulator (racekit/sim.py). At tick k the car gets column k of the plan.
    line=True    throttle and line: the follower steers to the line (it sees the road, the throttle does not)
    line=False   throttle and steering: no eyes, no corrections
    After the last column it rolls (throttle 0, steering 0). plan: array (2, ticks). Returns the Lap, as every run_lap does."""
    plan = np.clip(np.asarray(plan, dtype=float), -1.0, 1.0)
    ticks = plan.shape[1]

    def follow(obs):
        tick = obs["tick"]
        if tick >= ticks:
            return 0.0, 0.0
        return plan[0, tick], steer(obs, track, plan[1, tick]) if line else plan[1, tick]

    lap = run_lap(track, follow, max_time=ticks * TICK + 20.0)
    lap.decisions = ticks                                     # for show.card: "every tick (N decisions)"
    return lap


def _score(lap):
    """Smaller is better: clean laps first, then the lap time."""
    return (not lap.clean, not lap.finished, lap.time)


def _print_exam(planner, step):
    for exam in planner.exams[-len(planner.config["tracks"]):]:
        laps = exam["laps"]
        clean = [lap.time for lap in laps if lap.clean]
        twin = [row for row in planner.history if row["track"] == exam["track"] and row["step"] == step]
        twin_text = f"twin {twin[0]['time']:6.2f} s, wall {twin[0]['wall']:6.3f}" if twin else "before training (= start laps)"
        best_text = f"best clean {min(clean):6.2f} s" if clean else "no clean lap"
        print(f"step {step:4d} {exam['track']:>10} | {twin_text:<30} | exam: mean {np.mean([lap.time for lap in laps]):6.2f} s, "
              f"{best_text}, {len(clean)}/{len(laps)} clean")
