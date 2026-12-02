"""Pictures for the learning driver.

    from rl import pictures
    pictures.on_track(learner)       exam laps drawn on the track: watch it learn
    pictures.learning(learner)       the exam lap times during practice
    pictures.table(learner)          what it learned: the best action for every situation

One lap on the track: show.lap(lap) and show.replay(lap), as everywhere in this course.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from racekit.show import _draw_lap, _headline, INK, SOFT, BLUE, RED

POWER, ROLL, BRAKE, UNSEEN = "#cfe3fa", "#e9e9e9", "#fbd3bd", "#ffffff"      # the cell colours of the table


def on_track(learner, laps=None):
    """Exam laps on the track, side by side. Light blue = slow, dark blue = fast, red X = crash.
    laps: after how many practice laps, e.g. [10, 50, 100, 300]. Without it: four moments, the last is the best exam."""
    exams = learner.exams
    if laps is None:
        best_at = next(number for number, lap in exams if lap is learner.best)
        early = [exams[k][0] for k in (0, len(exams) // 8, len(exams) // 3)]
        laps = [number for number in dict.fromkeys(early) if number < best_at] + [best_at]
    chosen = [min(exams, key=lambda exam: abs(exam[0] - wanted)) for wanted in laps]

    fig, axes = plt.subplots(1, len(chosen), figsize=(3.6 * len(chosen), 3.5), squeeze=False)
    for ax, (number, lap) in zip(axes[0], chosen):
        line = _draw_lap(ax, lap, labels=False)
        ax.set_title(f"after {number} practice laps\n{_headline(lap)}", fontsize=10, loc="left",
                     color=INK if lap.clean else RED)
    bar = fig.colorbar(line, ax=list(axes[0]), shrink=0.7, pad=0.02)
    bar.set_label("speed (m/s)")
    bar.outline.set_visible(False)
    plt.show()


def learning(learner):
    """The lap time of every exam lap. Blue dot = clean, red X = with a crash or not finished."""
    numbers = np.array([number for number, lap in learner.exams])
    times = np.array([lap.time for number, lap in learner.exams])
    clean = np.array([lap.clean for number, lap in learner.exams])
    top = (times[clean].min() if clean.any() else times.min()) * 2.2          # crashed laps can be very long: cut the scale
    shown = np.minimum(times, top)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(numbers, shown, color="#c9c9c9", lw=1, zorder=1)
    ax.plot(numbers[~clean], shown[~clean], "X", ms=9, color=RED, mec="white", mew=1, zorder=3)
    ax.plot(numbers[clean], shown[clean], "o", ms=8, color=BLUE, mec="white", mew=1.2, zorder=4)
    if clean.any():
        best = int(np.argmin(np.where(clean, times, np.inf)))
        ax.annotate(f"best: {times[best]:.2f} s", (numbers[best], times[best]), xytext=(0, -16),
                    textcoords="offset points", ha="center", fontsize=9, fontweight="bold", color=INK)
    handles = [Line2D([], [], marker="o", ls="", ms=8, color=BLUE, label="clean exam lap"),
               Line2D([], [], marker="X", ls="", ms=9, color=RED, label="crash or not finished")]
    if (times > top).any():
        handles.append(Line2D([], [], ls="", label=f"on the top line: slower than {top:.0f} s"))
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9)
    ax.set_xlabel("practice laps")
    ax.set_ylabel("exam lap time (s)")
    ax.set_xlim(0, numbers.max() * 1.03)
    ax.set_ylim(top * 0.36, top * 1.04)
    ax.grid(axis="x", visible=False)
    ax.set_title("Exam laps during practice: lower is faster", loc="left", fontsize=12)
    plt.show()


def table(learner):
    """The table as a picture: for every situation, the action with the highest value.
    Across: where the road ahead is. Down: how fast the car is, compared with the safe speed."""
    config = learner.config
    aims, gaps = len(config["aim_bins"]) + 1, len(config["gap_bins"]) + 1
    fig, ax = plt.subplots(figsize=(1.45 * aims + 1.6, 0.62 * gaps + 1.5))
    for gap in range(gaps):
        for aim in range(aims):
            row = learner.table.get((aim, gap))
            seen = row is not None and any(value != config["first_guess"] for value in row)
            text, color = "never met", UNSEEN
            if seen:
                throttle, steering = learner.actions[row.index(max(row))]
                word = "power" if throttle > 0 else "brake" if throttle < 0 else "roll"
                color = POWER if throttle > 0 else BRAKE if throttle < 0 else ROLL
                side = "straight" if steering == 0 else f"{'right' if steering > 0 else 'left'} {abs(steering):g}"
                text = f"{word}\n{side}"
            ax.add_patch(plt.Rectangle((aim, gap), 1, 1, facecolor=color, edgecolor="white", lw=2.5))
            ax.text(aim + 0.5, gap + 0.5, text, ha="center", va="center", fontsize=8.5, color=INK if seen else "#b0b0b0")

    ax.set_xlim(0, aims)
    ax.set_ylim(gaps, 0)                                                      # too slow at the top, too fast at the bottom
    ax.set_xticks(np.arange(aims) + 0.5, _boxes(config["aim_bins"], "°"), fontsize=8.5)
    rows = _boxes(config["gap_bins"], "")
    rows[0], rows[-1] = f"much too slow\n({rows[0]})", f"much too fast\n({rows[-1]})"
    ax.set_yticks(np.arange(gaps) + 0.5, rows, fontsize=8.5)
    ax.set_xlabel("aim angle: where the road ahead is   (left of the car  <-   -> right of the car)")
    ax.set_ylabel("my speed minus the safe speed (m/s)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(handles=[Patch(color=POWER, label="power"), Patch(color=ROLL, label="roll"), Patch(color=BRAKE, label="brake")],
              loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=3, frameon=False, fontsize=9)
    ax.set_title("What it learned: the best action in every situation", loc="left", fontsize=12, pad=38)
    plt.show()


def _boxes(borders, unit):
    """Names for the boxes between the borders: [-2, 0, 2] -> 'below -2', '-2 to 0', '0 to 2', 'above 2'."""
    names = [f"below {borders[0]:g}{unit}"]
    names += [f"{low:g} to {high:g}{unit}" for low, high in zip(borders, borders[1:])]
    return names + [f"above {borders[-1]:g}{unit}"]
