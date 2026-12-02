"""THE LEARNING DRIVER: nobody tells it how to drive. It finds out by trial and error.

This is reinforcement learning in its simplest form (Q-learning with a table):

    situation   what the car senses, sorted into a few boxes
    action      one throttle and one steering value, picked from a short list
    reward      the metres driven in this tick; a crash is a big minus
    table       for every situation and every action: how good was it so far?

Every tick: find the situation in the table, take the action with the highest value
(or sometimes a random one, to try something new), see the reward, correct the table.

    from rl import RL_CONFIG, train
    learner = train(track, RL_CONFIG)        # practice laps, with an exam lap now and then
    lap = learner.drive_lap()                # one lap with what it learned
    show.lap(lap)

learner.drive is a normal driver function, like every driver of this course:

    lap = run_lap(track, learner.drive)
"""

import bisect
import copy
import random
import time

from racekit import run_lap, TICK
from driver import senses

RL_CONFIG = {
    "name": "My Learner",             # shown on your result card
    "model": "a table, learned by trial and error",      # shown on your result card

    # --- PRACTICE ----------------------------------------------------------------------
    "laps": 300,                      # practice laps
    "exam_every": 10,                 # after every 10 practice laps: one exam lap (no experiments, no learning)
    "seed": 1,                        # the dice for the experiments. Another seed = another story.

    # --- LEARNING ----------------------------------------------------------------------
    "explore": 0.3,                   # share of random actions on the first lap; falls to 0 until the last lap
    "learning_rate": 0.2,             # how far one experience moves a number in the table (0 = learn nothing, 1 = forget the past)
    "discount": 0.9,                  # how much the future counts (0 = only this tick, 0.9 = about the next 10 ticks)
    "first_guess": 50.0,              # the value of an action that was never tried. High = curious: try everything once.

    # --- REWARD: what "good" means -----------------------------------------------------
    "crash_reward": -100.0,           # a normal tick earns the metres driven (0 to 10). A crash earns this.

    # --- SITUATION: what the driver can tell apart (the borders between the boxes) -----
    "aim_bins": [-20, -8, -3, 3, 8, 20],     # degrees to the aiming point on the road ahead, + = right
    "gap_bins": [-6, -2, 0, 2, 6],           # m/s: my speed minus the safe speed for the road ahead

    # --- ACTIONS: what the driver can do (the first of each list is tried first) -------
    "throttle": [1.0, 0.0, -1.0],
    "steering": [0.0, -0.15, 0.15, -0.4, 0.4, -1.0, 1.0],
}


def situation(obs, track, config):
    """What the car senses -> a box of the table. Two small numbers:
    aim: where is the road ahead?        0 = far left ... 6 = far right
    gap: am I too fast for what comes?   0 = much too slow ... 5 = much too fast
    The facts come from the same senses the tick driver uses (driver/senses.py)."""
    facts = senses.read_tick(obs, track)
    aim = bisect.bisect(config["aim_bins"], facts["aim_angle"])
    gap = bisect.bisect(config["gap_bins"], facts["speed"] - facts["safe_speed"])
    return aim, gap


class Learner:
    def __init__(self, track, config):
        self.track, self.config = track, dict(config)
        self.actions = [(throttle, steering) for throttle in config["throttle"] for steering in config["steering"]]
        self.table = {}                       # situation -> one value per action
        self.dice = random.Random(config["seed"])
        self.explore = 0.0                    # share of random actions right now
        self.learning = False                 # correct the table while driving?
        self.before = None                    # the last tick: (situation, number of the action, obs)
        self.exams = []                       # (practice laps so far, exam lap)
        self.best = None                      # the best exam lap

    def values(self, where):
        """The row of the table for one situation. A new situation starts with the first guess everywhere."""
        return self.table.setdefault(where, [self.config["first_guess"]] * len(self.actions))

    def drive(self, obs):
        """The driver function for run_lap: one decision (throttle, steering)."""
        now = situation(obs, self.track, self.config)
        if obs["tick"] == 0:
            self.before = None                                    # a new lap: nothing to learn from yet
        if self.learning and self.before:
            self.learn(now, obs)

        row = self.values(now)
        if self.dice.random() < self.explore:
            action = self.dice.randrange(len(self.actions))       # an experiment: any action
        else:
            action = row.index(max(row))                          # the best action it knows
        self.before = (now, action, obs)
        return self.actions[action]

    def learn(self, now, obs):
        """Correct ONE number in the table: the action of the last tick, with what happened since."""
        was, action, old = self.before
        crashed = obs["time"] - old["time"] > TICK + 1            # the clock jumped: that was the 5 s penalty
        if crashed:
            target = self.config["crash_reward"]                  # and nothing good comes after a crash
        else:
            n = self.track.n
            metres = (obs["index"] - old["index"] + n // 2) % n - n // 2
            target = metres + self.config["discount"] * max(self.values(now))    # reward now + the best it expects from here
        row = self.values(was)
        row[action] += self.config["learning_rate"] * (target - row[action])

    def practice_lap(self, explore=0.0):
        """One lap with experiments and with learning."""
        self.explore, self.learning = explore, True
        return run_lap(self.track, self.drive)

    def drive_lap(self, track=None):
        """One lap with what it knows: no experiments, no learning. `track`: drive on another track."""
        self.explore, self.learning = 0.0, False
        home, self.track = self.track, track or self.track
        lap = run_lap(self.track, self.drive)
        self.track = home
        lap.decisions = len(lap.t)                                # one decision per tick (for the result card)
        return lap


def train(track, config, quiet=False):
    """Practice for config["laps"] laps. Returns the learner with the table of its best exam lap."""
    learner = Learner(track, config)
    best_table, started = {}, time.time()
    for number in range(1, config["laps"] + 1):
        explore = config["explore"] * (1 - number / config["laps"])          # fewer experiments as it gets better
        learner.practice_lap(explore)

        if number % config["exam_every"] == 0 or number == config["laps"]:   # EXAM: show what you know
            lap = learner.drive_lap()
            learner.exams.append((number, lap))
            if learner.best is None or _score(lap) < _score(learner.best):
                learner.best, best_table = lap, copy.deepcopy(learner.table)
            if not quiet:
                print(f"after {number:4d} practice laps: exam lap {lap.time:6.2f} s  {_result(lap)}")

    learner.table = best_table                                               # keep what worked best
    if not quiet:
        print(f"best exam lap: {learner.best.time:.2f} s  {_result(learner.best)} | "
              f"{len(learner.table)} situations met | you waited {time.time() - started:.0f} s")
    return learner


def _score(lap):
    """Smaller is better: clean laps first, then the lap time."""
    return (not lap.clean, not lap.finished, lap.time)


def _result(lap):
    if not lap.finished:
        return "did not finish"
    return "clean" if lap.clean else f"{len(lap.crashes)} crash(es)"
