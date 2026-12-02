"""Pictures for the planner.

    from planner import pictures
    pictures.matrix(lap)                  one lap as the network sees it: rows = what the driver feels and does, columns = ticks
    pictures.gradient(lap, grad)          what the twin says: at which ticks would more throttle, or a line more to the right, win time?
    pictures.inside(planner)              the way through the network: the matrix, the code, the change, the plan
    pictures.training(planner)            the lap time during training: in the twin, and at the exams in the real simulator
    pictures.pedals({"a": lap1, ...})     throttle, steering and where on the road, tick by tick, for up to four laps
    pictures.contest({"CNN": a, ...})     several planners on the same start laps: a table, the exams, every start lap
    pictures.attention(planner)           the transformer only: which part of the lap every patch looks at

One lap on the track: show.lap(lap), show.replay(lap), show.compare({...}), as everywhere in this course.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import torch

from racekit import TICK
from racekit.show import _headline, INK, SOFT, BLUE, ORANGE, AQUA, VIOLET, RED, SPEED_COLORS
from .matrix import NAMES, of_lap, width

MINUS_PLUS = LinearSegmentedColormap.from_list("minus_plus", [ORANGE, "#efefef", BLUE])   # orange = minus, grey = 0, blue = plus


def matrix(lap, ticks=None, title="", patches=None):
    """One lap as the network sees it. Blue = plus, orange = minus, grey = zero. Every row is scaled to about -1..+1.
    patches=8: white lines every 8 ticks, the patches a vision transformer cuts the matrix into."""
    ticks = ticks or width([lap])
    grid = of_lap(lap, ticks)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    image = _image(ax, grid, NAMES, ticks)
    cut = ""
    if patches:
        for border in range(patches, ticks, patches):
            ax.axvline(border * TICK, color="white", lw=2)
        cut = f", cut into {ticks // patches} patches of {patches} ticks"
    ax.set_xlabel("race time (s): one column = one tick = 0.25 s")
    ax.set_title(f"{title + ': ' if title else ''}{_headline(lap)}  |  the matrix: {grid.shape[0]} rows x {ticks} ticks{cut}",
                 loc="left", fontsize=12)
    _bar(fig, image, ax)
    plt.show()


def gradient(lap, grad, line=True):
    """What the twin says about one lap: for every tick, how many seconds the lap would win with
    0.1 more throttle (top) or 0.1 more to the right (bottom: the line, or the steering with line=False) at that tick.
    grad = plan.grad, shape (2, ticks). At full power the car cannot give more: a bar there is a wish the simulator cannot grant."""
    won = -np.asarray(grad)[:, :len(lap.t)] * 0.1
    seconds = np.arange(won.shape[1]) * TICK
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True)
    second = "the line 0.1 more to the right" if line else "0.1 more steering to the right"
    for ax, row, name in zip(axes, won, ["0.1 more throttle", second]):
        ax.bar(seconds, row, width=TICK * 0.8, align="edge", color=np.where(row >= 0, BLUE, ORANGE))
        ax.axhline(0, color="#bdbdbd", lw=0.8)
        ax.set_ylabel("seconds won")
        ax.set_title(f"{name} at this tick", loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
    axes[1].set_xlabel("race time (s)")
    fig.suptitle(f"The gradient of the lap time ({_headline(lap)}): blue = wins time, orange = loses time",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    plt.show()


def inside(planner, lap=None, track=None):
    """The way through the network for one lap (default: the first start lap of the first practice track):
    the matrix the encoder reads, the code in the middle, the change the decoder writes, and the plan."""
    place = planner.add_track(track or (lap.track if lap else planner.config["tracks"][0]))
    lap = lap or place.start[0]["lap"]
    entry = planner.entry(lap, place.ticks)
    with torch.no_grad():
        code = planner.net.encode(torch.tensor(entry["matrix"])[None])
        change = planner.net.decode(code)[0].double().numpy()
    code = code[0].numpy()
    plan = np.clip(entry["start"] + change if planner.config["residual"] else change, -1, 1)
    second = "line" if planner.line else "steering"

    biggest = lambda values: max(float(np.abs(values).max()), 1e-9)
    panels = [
        (entry["matrix"], NAMES, f"1. what the encoder reads: the matrix, {len(NAMES)} rows x {place.ticks} ticks"),
        (code / biggest(code), [f"code {k + 1}" for k in range(len(code))],
         f"2. the code: {code.shape[0]} rows x {code.shape[1]} columns, one column per {planner.net.shrink} ticks "
         f"(scaled: the largest number is {biggest(code):.2f})"),
        (change / biggest(change), ["throttle", second],
         f"3. what the decoder writes: a change for every tick (scaled: the largest change is {biggest(change):.3f})"),
        (plan, ["throttle", second], f"4. the plan = the lap's throttle and {second} + the change"
         if planner.config["residual"] else "4. the plan = what the decoder wrote"),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [min(len(rows), 12) + 1.5 for _, rows, _ in panels]})
    for ax, (values, rows, title) in zip(axes, panels):
        image = _image(ax, values, rows, place.ticks)
        ax.set_title(title, loc="left", fontsize=10.5)
    axes[-1].set_xlabel("race time (s)")
    _bar(fig, image, list(axes))
    fig.suptitle(f"Inside the network: {lap.track.name}, the lap shown is {_headline(lap)}", x=0.01, ha="left", fontsize=12)
    plt.show()


def training(planner):
    """The lap time during training, one picture per practice track.
    Grey line: the mean lap time of the batch in the twin, step by step.
    Dots: the exams in the real simulator (the mean of the exam laps). Blue dot = all clean, red X = at least one crash.
    Below: how far past the edge the twin drove (the wall penalty, before it is weighted)."""
    names = planner.config["tracks"]
    fig, axes = plt.subplots(2, len(names), figsize=(10 if len(names) == 1 else 5.5 * len(names), 5.4), squeeze=False,
                             sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for column, name in enumerate(names):
        top, bottom = axes[0, column], axes[1, column]
        rows = [row for row in planner.history if row["track"] == name]
        exams = [exam for exam in planner.exams if exam["track"] == name]
        steps = np.array([row["step"] for row in rows])
        twin = np.array([row["time"] for row in rows])
        exam_steps = np.array([exam["step"] for exam in exams])
        exam_times = np.array([np.mean([lap.time for lap in exam["laps"]]) for exam in exams])
        clean = np.array([all(lap.clean for lap in exam["laps"]) for exam in exams])

        ceiling = exam_times[0] * 1.25                                    # crashed laps can be very long: cut the scale
        top.plot(steps, np.minimum(twin, ceiling), color="#c9c9c9", lw=1.5, zorder=1)
        shown = np.minimum(exam_times, ceiling)
        top.plot(exam_steps[~clean], shown[~clean], "X", ms=9, color=RED, mec="white", mew=1, zorder=3)
        top.plot(exam_steps[clean], shown[clean], "o", ms=8, color=BLUE, mec="white", mew=1.2, zorder=4)
        kept = next((k for k, exam in enumerate(exams) if exam["step"] == planner.best_step), None)
        if kept is not None:
            top.annotate(f"kept: {exam_times[kept]:.2f} s", (exam_steps[kept], shown[kept]), xytext=(0, -16),
                         textcoords="offset points", ha="center", fontsize=9, fontweight="bold", color=INK)
        handles = [Line2D([], [], color="#c9c9c9", lw=1.5, label="twin: mean of the batch"),
                   Line2D([], [], marker="o", ls="", ms=8, color=BLUE, label="exam, real simulator: all clean"),
                   Line2D([], [], marker="X", ls="", ms=9, color=RED, label="exam: a crash or not finished")]
        top.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.5)
        low = min(twin.min() if len(twin) else ceiling, exam_times.min())
        top.set_ylim(low * 0.97, ceiling * 1.02)
        top.set_ylabel("lap time (s)")
        top.grid(axis="x", visible=False)
        top.set_title(f"{name}: lower is faster (the top line = slower than {ceiling:.0f} s)", loc="left", fontsize=11)

        bottom.plot(steps, [row["wall"] for row in rows], color=ORANGE, lw=1.5)
        bottom.set_ylabel("past the edge\n(m² s)")
        bottom.set_xlabel("training step")
        bottom.grid(axis="x", visible=False)
    fig.tight_layout()
    plt.show()


def pedals(laps):
    """Throttle, steering and where on the road, tick by tick, for up to four laps. laps = {"name": lap, ...}"""
    colors = [BLUE, ORANGE, AQUA, VIOLET]
    fig, (up, middle, down) = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for (name, lap), color in zip(laps.items(), colors):
        up.plot(lap.t, lap.throttle, color=color, lw=1.6, drawstyle="steps-post", label=f"{name}  ({_headline(lap)})")
        middle.plot(lap.t, lap.steering, color=color, lw=1.6, drawstyle="steps-post")
        down.plot(lap.t, lap.offset, color=color, lw=1.6)
    for ax, label in ((up, "throttle\n(+1 power, -1 brake)"), (middle, "steering\n(+1 right, -1 left)")):
        ax.axhline(0, color="#bdbdbd", lw=0.8)
        ax.set_ylim(-1.1, 1.1)
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    half = next(iter(laps.values())).track.half
    for edge in (-half, 0, half):
        down.axhline(edge, color="#bdbdbd", lw=0.8 if edge == 0 else 1.6)
    down.set_ylim(-half - 0.6, half + 0.6)
    down.set_ylabel("where on the road\n(m, + = right; grey = edges)")
    down.grid(axis="x", visible=False)
    down.set_xlabel("race time (s)")
    up.legend(loc="lower right", frameon=False, fontsize=9)
    up.set_title("What the driver did at every tick", loc="left", fontsize=12)
    plt.show()


def contest(planners, laps=8):
    """Several planners, trained on the same track with the same start laps. planners = {"name": planner, ...}
    Prints a table, then two pictures. Left: the exams during training (the mean of the exam laps).
    Right: the first `laps` start laps (grey ring) and what each planner made of them (a dot; an X = with a crash)."""
    colors = [BLUE, ORANGE, AQUA, VIOLET]
    first = next(iter(planners.values()))
    track = first.config["tracks"][0]
    print(f"{'':>16} {'weights':>8} {'training':>9} {'best exam':>10} {'at step':>8} | the {laps} start laps: {'shown':>7} -> {'plan':>7}  clean")
    driven = {}
    for name, planner in planners.items():
        starts = planner.places[track].start[:laps]
        driven[name] = [planner.drive_lap(track, start=k) for k in range(len(starts))]
        kept = [lap.time for exam in planner.exams if exam["step"] == planner.best_step and exam["track"] == track for lap in exam["laps"]]
        shown = np.mean([entry["lap"].time for entry in starts])
        plans = np.mean([lap.time for lap in driven[name]])
        clean = sum(lap.clean for lap in driven[name])
        print(f"{name:>16} {planner.net.size():>8} {planner.seconds:>7.0f} s {np.mean(kept):>8.2f} s {planner.best_step:>8} |"
              f" {'':>16}{shown:>7.2f} -> {plans:>7.2f}  {clean}/{len(starts)}")

    ceiling = max(np.mean([lap.time for lap in exam["laps"]]) for planner in planners.values()
                  for exam in planner.exams[:1]) * 1.25                       # crashed laps can be very long: cut the scale
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    for (name, planner), color in zip(planners.items(), colors):
        exams = [exam for exam in planner.exams if exam["track"] == track]
        steps = np.array([exam["step"] for exam in exams])
        times = np.minimum([np.mean([lap.time for lap in exam["laps"]]) for exam in exams], ceiling)
        clean = np.array([all(lap.clean for lap in exam["laps"]) for exam in exams])
        left.plot(steps, times, color=color, lw=2, label=name, zorder=2)
        left.plot(steps[clean], times[clean], "o", ms=7, color=color, mec="white", mew=1.2, zorder=3)
        left.plot(steps[~clean], times[~clean], "X", ms=9, color=color, mec="white", mew=1, zorder=3)
    left.set_xlabel("training step")
    left.set_ylabel("exam: mean lap time (s)")
    left.set_ylim(top=ceiling * 1.02)
    left.legend(loc="upper right", frameon=False, fontsize=9)
    left.grid(axis="x", visible=False)
    left.set_title(f"Exams during training ({track}): lower is faster, X = a crash", loc="left", fontsize=11)

    count = len(planners)
    for k, entry in enumerate(first.places[track].start[:laps]):
        right.plot(k, min(entry["lap"].time, ceiling), "o", ms=10, mfc="none", mec="#9a9a9a", mew=1.8, zorder=2)
    for number, ((name, laps_driven), color) in enumerate(zip(driven.items(), colors)):
        shift = (number - (count - 1) / 2) * 0.18
        for k, lap in enumerate(laps_driven):
            right.plot(k + shift, min(lap.time, ceiling), "o" if lap.clean else "X", ms=7 if lap.clean else 9,
                       color=color, mec="white", mew=1, zorder=3)
    handles = [Line2D([], [], marker="o", ls="", ms=10, mfc="none", mec="#9a9a9a", mew=1.8, label="the lap shown")]
    handles += [Line2D([], [], marker="o", ls="", ms=7, color=color, label=f"plan: {name}") for name, color in zip(planners, colors)]
    right.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    right.set_xticks(range(len(first.places[track].start[:laps])))
    right.set_xlabel("start lap")
    right.set_ylabel("lap time (s)")
    right.set_ylim(top=ceiling * 1.02)
    right.grid(axis="x", visible=False)
    right.set_title("Every start lap, and its plans (top line = slower)", loc="left", fontsize=11)
    fig.tight_layout()
    plt.show()


def attention(planner, lap=None, block=-1):
    """Where the transformer looks, for one lap (default: the first start lap). One row per patch: how its attention
    is spread over all the patches of the lap (each row sums to 1). Dark = it looks there a lot. block=-1: the last block.
    The strip on top: grey = the lap shown is in a bend there."""
    if planner.config["network"] != "vit":
        print("attention: only for the transformer (network='vit')")
        return
    place = planner.add_track(lap.track if lap else planner.config["tracks"][0])
    lap = lap or place.start[0]["lap"]
    looked = planner.net.attention(torch.tensor(planner.entry(lap, place.ticks)["matrix"])[None])
    weights = looked[block][0].numpy()
    count, span = len(weights), planner.net.patch * TICK
    track = lap.track
    in_bend = np.zeros(place.ticks)
    for tick, index in enumerate(lap.index):
        in_bend[tick] = any((index - corner["start"]) % track.n <= (corner["end"] - corner["start"]) % track.n
                            for corner in track.corners)
    bends = in_bend.reshape(count, planner.net.patch).mean(axis=1)

    fig, (strip, ax) = plt.subplots(2, 1, figsize=(7, 7.6), sharex=True, gridspec_kw={"height_ratios": [0.45, 10]})
    strip.imshow(bends[None], cmap=LinearSegmentedColormap.from_list("bend", ["#ffffff", "#9a9a9a"]), vmin=0, vmax=1,
                 aspect="auto", extent=[0, count * span, 1, 0])
    strip.set_yticks([0.5], ["in a bend"], fontsize=8.5)
    strip.tick_params(length=0)
    strip.grid(False)
    image = ax.imshow(weights, cmap=SPEED_COLORS, vmin=0, vmax=weights.max(), aspect="auto", interpolation="nearest",
                      extent=[0, count * span, count * span, 0])
    ax.set_xlabel("... looks at this part of the lap (race time, s)")
    ax.set_ylabel("the patch at this time (s) ...")
    ax.grid(False)
    lap_end = len(lap.t) * TICK
    for axis in (strip, ax):
        axis.axvline(lap_end, color=INK, lw=1)
    ax.axhline(lap_end, color=INK, lw=1)
    ax.text(lap_end + 0.3, 0.6, "the line", fontsize=8.5, color=INK, va="top")
    bar = fig.colorbar(image, ax=[strip, ax], shrink=0.6, pad=0.02)
    bar.set_label("share of the attention")
    bar.outline.set_visible(False)
    which = len(looked) + block + 1 if block < 0 else block + 1
    strip.set_title(f"Where the transformer looks: block {which} of {len(looked)}\n{lap.track.name}, the lap shown is {_headline(lap)}",
                    loc="left", fontsize=11)
    plt.show()


def _image(ax, values, rows, ticks):
    """A matrix as coloured cells, stretched over the race time of `ticks` ticks."""
    image = ax.imshow(np.clip(values, -1, 1), cmap=MINUS_PLUS, vmin=-1, vmax=1, aspect="auto",
                      interpolation="nearest", extent=[0, ticks * TICK, len(rows), 0])
    named = np.arange(0, len(rows), max(1, len(rows) // 8))                  # many rows (the transformer's code): name a few
    ax.set_yticks(named + 0.5, [rows[k] for k in named], fontsize=8.5)
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def _bar(fig, image, ax):
    bar = fig.colorbar(image, ax=ax, shrink=0.8, pad=0.01)
    bar.set_ticks([-1, 0, 1], labels=["-1", "0", "+1"])
    bar.outline.set_visible(False)
    return bar
