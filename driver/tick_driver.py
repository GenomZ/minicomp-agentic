"""THE TICK DRIVER: the brain thinks at every tick.

Same modules, different clock. The model itself holds the steering wheel:

    senses     what is in front of the car right now
    awareness  write that as text
    brain      the model answers with throttle and steering     (a model call, EVERY tick)
    guard      code clips the answer to -1..+1

There are no hands and no plan here: nothing but the model drives the car.
One lap is a few hundred model calls.
"""

import math
import time

from racekit import run_lap, TICK, llm
from . import senses, awareness, brain, guard


def drive_lap_every_tick(track, config, quiet=False):
    recent = []                                   # the model's own last decisions (its short memory)
    state = {"action": (1.0, 0.0), "busy_until": 0, "waiting": None, "decisions": 0}
    started, calls_before = time.time(), llm.STATS["calls"]

    def drive(obs):
        tick = obs["tick"]
        if state["waiting"] and tick >= state["busy_until"]:             # a late answer arrives now
            state["action"], state["waiting"] = state["waiting"], None

        if tick % config["think_every"] == 0 and tick >= state["busy_until"]:
            facts = senses.read_tick(obs, track)                                         # SENSES
            shown = recent[-config["tick_memory"]:] if config["tick_memory"] else []     # MEMORY (very short)
            situation = awareness.describe_tick(facts, shown, config)                    # AWARENESS
            asked = time.time()
            answer = brain.think_tick(situation, facts, config)                          # BRAIN
            action = guard.check_controls(answer)                                        # GUARD
            state["decisions"] += 1
            recent.append(f"speed {facts['speed']}, aim {facts['aim_angle']} -> throttle {action[0]:.1f}, steering {action[1]:.2f}")

            late = math.ceil((time.time() - asked) / TICK) if config["real_time"] else 0
            if late:                                                     # the car kept moving while the model thought
                state["waiting"], state["busy_until"] = action, tick + late
            else:
                state["action"] = action
            if not quiet and state["decisions"] % 20 == 0:
                print(f"  {obs['progress']:4.0%} of the lap | race time {obs['time']:5.1f} s | "
                      f"{state['decisions']} decisions | you waited {time.time() - started:4.0f} s")
        return state["action"]

    lap = run_lap(track, drive)
    lap.decisions = state["decisions"]
    lap.model_calls = llm.STATS["calls"] - calls_before
    lap.wall_seconds = time.time() - started
    if not quiet:
        result = "clean" if lap.clean else f"{len(lap.crashes)} crash(es)" if lap.finished else "did not finish"
        print(f"lap: {lap.time:.2f} s  {result} | {lap.decisions} decisions, {lap.model_calls} model calls, "
              f"you waited {lap.wall_seconds:.0f} s")
    return lap
