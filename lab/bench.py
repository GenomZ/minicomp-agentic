"""THE LAB BENCH: run experiments, keep a table.

The bench of notebook 4, with three additions: several runs of one experiment,
every combination of some knobs, and a file that keeps your results.

    from lab import Bench
    bench = Bench(track, dict(CONFIG, model="ollama:llama3.1:8b"))

    bench.run("baseline")
    bench.run("memory 0", runs=2, memory_laps=0)              # a model is a bit random: run it twice
    bench.grid(line=[0.5, 0.8], start_speed=[0.8, 0.9])       # all 4 combinations
    bench.table()                                             # everything so far, fastest first
    bench.pivot("line", "start_speed")                        # one knob down, one knob across

Every run is also written to results/experiments.csv, so a restart of the notebook loses nothing.
"""

import csv
import itertools
import time
from pathlib import Path

from racekit import llm
from driver import drive_session


class Bench:
    def __init__(self, track, base, driver=drive_session, log="results/experiments.csv"):
        self.track, self.base, self.driver, self.log = track, dict(base), driver, log
        self.rows = []

    def run(self, label, runs=1, **changes):
        """One experiment: the base config with `changes`, driven `runs` times. Returns the last session."""
        for number in range(1, runs + 1):
            config = dict(self.base, **changes)
            calls, waited = llm.STATS["calls"], llm.STATS["seconds"]
            session = self.driver(self.track, config, quiet=True)
            best = session.best
            failed = getattr(session, "problems", None)                   # the open driver counts them
            if failed is None:                                            # the standard driver: the rule answered for the model
                failed = sum(1 for t in session.thoughts if t["answer"]["source"] == "fake") if config["model"] != "fake" else 0
            row = {"experiment": label, "run": number, "track": self.track.name,
                   "best": best.time if best else None,
                   "on_lap": session.laps.index(best) + 1 if best else None,
                   "crashed_laps": sum(1 for lap in session.laps if lap.crashes),
                   "calls": llm.STATS["calls"] - calls, "failed": failed,
                   "waited": round(llm.STATS["seconds"] - waited),
                   "changes": {knob: _name(value) for knob, value in changes.items()}}
            self.rows.append(row)
            self._write(row)
            print(_line(row))
        return session

    def grid(self, runs=1, **knobs):
        """Every combination of the listed values: grid(line=[0.5, 0.8], model=["fake", MODEL]) runs 4 experiments."""
        for values in itertools.product(*knobs.values()):
            changes = dict(zip(knobs, values))
            self.run(" ".join(f"{knob}={_name(value)}" for knob, value in changes.items()), runs=runs, **changes)

    def table(self):
        """All runs so far, the fastest first. Runs without a clean lap come last."""
        for row in sorted(self.rows, key=lambda row: row["best"] or 999):
            print(_line(row))

    def pivot(self, down, across):
        """Best clean lap for two knobs: one down the side, one across the top (the best run of each combination)."""
        cells = {}
        for row in self.rows:
            if down in row["changes"] and across in row["changes"]:
                key = (row["changes"][down], row["changes"][across])
                cells[key] = min(cells.get(key) or 999, row["best"] or 999)
        rows, columns = list(dict.fromkeys(key[0] for key in cells)), list(dict.fromkeys(key[1] for key in cells))
        width = max([len(str(value)) for value in rows + columns] + [8]) + 2
        print(f"{down + ' / ' + across:<{max(width, len(down) + len(across) + 5)}}" + "".join(f"{str(c):>{width}}" for c in columns))
        for r in rows:
            cell_texts = ["-" if (r, c) not in cells else "no clean" if cells[(r, c)] == 999 else f"{cells[(r, c)]:.2f}" for c in columns]
            print(f"{str(r):<{max(width, len(down) + len(across) + 5)}}" + "".join(f"{text:>{width}}" for text in cell_texts))

    def _write(self, row):
        if not self.log:
            return
        path = Path(self.log)
        path.parent.mkdir(exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if new:
                writer.writerow(["when", *row])
            writer.writerow([time.strftime("%Y-%m-%d %H:%M"), *row.values()])


def _name(value):
    """A knob can be a function: show its name."""
    return getattr(value, "__name__", value)


def _line(row):
    label = row["experiment"] + (f" (run {row['run']})" if row["run"] > 1 else "")
    best = f"{row['best']:.2f} s on lap {row['on_lap']}" if row["best"] else "no clean lap"
    model = f" | {row['calls']} model calls, {row['failed']} failed, waited {row['waited']} s" if row["calls"] or row["failed"] else ""
    return f"{label:<36} best {best:<20} | crashed laps {row['crashed_laps']}{model}"
