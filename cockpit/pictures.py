"""Pictures for notebooks 11 and 12.

    pictures.pieces(found)              the pieces (tokens) of a text, as coloured boxes
    pictures.choices(steps)             the answer piece by piece; the real choices as bars
    pictures.many({"0.0": answers, ...})     many answers to the same question
    pictures.sweep(asked, rule, "aim_angle") one number in, one number out: the model against the rule
    pictures.sensors(lap, ticks)        what the distance sensors saw, at a few moments of a lap
    pictures.seen_and_done(lap)         the whole lap: metres of road ahead, speed, and the controls

One lap on the track: show.lap(lap) and show.replay(lap), as everywhere in this course.
"""

import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from racekit.show import _draw_road, _draw_lap, _headline, INK, SOFT, BLUE, ORANGE, RED, AQUA

BOXES = ["#cfe3fa", "#fde0cf", "#d7f0de", "#e6defa", "#f9ecc0"]       # one colour per piece, in turn


# ---------------------------------------------------------------------- notebook 11
def pieces(found, title=""):
    """Every piece in its own coloured box. A line break in the text starts a new row."""
    if not found:
        return
    rows, row = [], []
    for piece in found:
        parts = piece.split("\n")
        for k, part in enumerate(parts):
            if part:
                row.append(part)
            if k < len(parts) - 1:
                rows.append(row)
                row = []
    rows.append(row)
    rows = [r for r in rows if r] or [[""]]

    char, height = 0.13, 0.42                               # inches per character, per row
    width = max(sum(len(p) + 0.6 for p in r) for r in rows) * char + 0.4
    fig, ax = plt.subplots(figsize=(min(max(width, 4), 13), height * len(rows) + 0.5))
    count = 0
    for y, row in enumerate(rows):
        x = 0.0
        for piece in row:
            w = len(piece) * char
            ax.add_patch(FancyBboxPatch((x, -y - 0.8), w, 0.6, boxstyle="round,pad=0.02,rounding_size=0.06",
                                        fc=BOXES[count % len(BOXES)], ec="white", lw=1.5))
            ax.text(x + w / 2, -y - 0.5, piece.replace(" ", "␣"), ha="center", va="center",
                    family="monospace", fontsize=12, color=INK)
            x += w + 0.6 * char
            count += 1
    ax.set_xlim(-0.05, min(max(width, 4), 13) - 0.3)
    ax.set_ylim(-len(rows) - 0.1, 0.05)
    ax.axis("off")
    ax.set_title(title or f"{len(found)} pieces (␣ = a space; a line break is a piece too, or part of one)",
                 loc="left", fontsize=11, color=SOFT)
    plt.show()


def choices(steps, sure=0.95, most=4):
    """Top: the answer piece by piece, darker = less sure. Bottom: the (at most four) least sure pieces,
    with the other candidates the model considered."""
    if not steps:
        return
    unsure = sorted(k for k, (_, chance, _) in enumerate(steps) if chance < sure)
    unsure = sorted(sorted(unsure, key=lambda k: steps[k][1])[:most])          # the least sure ones, in their order
    fig = plt.figure(figsize=(12, 4.6 if unsure else 1.6))
    top = fig.add_axes([0.02, 0.72 if unsure else 0.1, 0.96, 0.24 if unsure else 0.8])
    char = 1.0
    x = 0.0
    for k, (piece, chance, _) in enumerate(steps):
        w = max(len(piece), 1) * char
        color = ORANGE if chance < sure else "#e9e6de"
        top.add_patch(FancyBboxPatch((x, 0), w, 1, boxstyle="round,pad=0.05,rounding_size=0.2",
                                     fc=color, alpha=0.25 + 0.75 * (1 - chance) if chance < sure else 1, ec="white"))
        top.text(x + w / 2, 0.5, piece.replace(" ", "␣"), ha="center", va="center", family="monospace", fontsize=12)
        if chance < sure:
            top.text(x + w / 2, -0.45, f"{chance:.0%}", ha="center", va="center", fontsize=9, color=SOFT)
        x += w + 0.4
    top.set_xlim(-0.5, max(x, 40))
    top.set_ylim(-0.9, 1.2)
    top.axis("off")
    top.set_title("the answer, piece by piece (orange = the model had a real choice)", loc="left", fontsize=11, color=SOFT)

    for n, k in enumerate(unsure):
        ax = fig.add_axes([0.06 + n * 0.24, 0.1, 0.17, 0.42])
        piece, _, others = steps[k]
        others = [(o, p) for o, p in others if p >= 0.005]                     # leave out what is below 0.5 %
        before = "".join(p for p, _, _ in steps[max(0, k - 4):k])
        names = [o.replace(" ", "␣") or "''" for o, _ in others][::-1]
        values = [p for _, p in others][::-1]
        colors = [ORANGE if o == piece else "#c9c4b8" for o, _ in others][::-1]
        ax.barh(names, values, color=colors)
        for y, v in enumerate(values):
            ax.text(v + 0.02, y, f"{v:.0%}", va="center", fontsize=9, color=SOFT)
        ax.set_xlim(0, 1.15)
        ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(False)
        ax.set_title(f"after …{before[-14:]!r}", fontsize=9, loc="left", color=SOFT, family="monospace")
    plt.show()


def many(results):
    """results = {"temperature 0": [(throttle, steering), ...], ...}: every answer is a dot."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.6 + 0.75 * len(results)), sharey=True)
    for ax, k, label in zip(axes, (0, 1), ("throttle", "steering")):
        for y, (name, answers) in enumerate(results.items()):
            values = np.array([a[k] for a in answers])
            jitter = np.random.default_rng(y).uniform(-0.15, 0.15, len(values))
            ax.scatter(values, y + jitter, s=50, color=[BLUE, ORANGE, AQUA][y % 3], alpha=0.7, edgecolor="white")
            spread = f"{len(set(np.round(values, 2)))} different"
            ax.text(1.12, y, spread, va="center", fontsize=9, color=SOFT)
        ax.set_xlim(-1.1, 1.45)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_title(label, loc="left", fontsize=11)
    axes[0].set_yticks(range(len(results)), list(results))
    axes[0].set_ylim(-0.6, len(results) - 0.4)
    plt.tight_layout()
    plt.show()


def sweep(asked, rule, number, model=""):
    """Left: steering, right: throttle, against the number that was changed. Line = the rule, dots = the model."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, k, label in zip(axes, (2, 1), ("steering", "throttle")):
        ax.plot([r[0] for r in rule], [r[k] for r in rule], color=SOFT, lw=2, ls="--", label="the rule (notebook 5)")
        if asked:
            ax.plot([a[0] for a in asked], [a[k] for a in asked], "o-", color=ORANGE, lw=1.5, ms=7,
                    label=model or "the model")
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_ylim(-1.15, 1.15)
        ax.set_xlabel(number)
        ax.set_title(f"{label} answered", loc="left", fontsize=11)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------- notebook 12
def _rays(ax, track, x, y, heading, seen, zorder=7):
    for angle, metres in seen.items():
        direction = heading - math.radians(angle)
        end = (x + metres * math.cos(direction), y + metres * math.sin(direction))
        ax.plot([x, end[0]], [y, end[1]], color=ORANGE, lw=1.6, zorder=zorder)
        ax.plot(*end, "o", color=ORANGE, ms=4, zorder=zorder)
        ax.text(end[0], end[1], f" {metres:.0f}", fontsize=9, color=INK, zorder=zorder + 1, clip_on=True)


def _car(ax, x, y, heading, zorder=9):
    """A small arrow-head at the car, pointing where the car points."""
    ahead = np.array([math.cos(heading), math.sin(heading)])
    side = np.array([-ahead[1], ahead[0]])
    here = np.array([x, y])
    shape = [here + 5 * ahead, here - 3 * ahead + 2.6 * side, here - 1.5 * ahead, here - 3 * ahead - 2.6 * side]
    ax.fill(*np.array(shape).T, color=INK, ec="white", lw=1, zorder=zorder)


def sensors(lap, ticks=None, size=50):
    """What the sensors saw at a few moments of the lap (orange lines, metres at the end),
    and what was decided. ticks: which moments, e.g. [10, 40, 70]. Without it: four moments."""
    ticks = ticks or [int(len(lap.t) * f) for f in (0.05, 0.3, 0.55, 0.8)]
    fig, axes = plt.subplots(1, len(ticks), figsize=(3.4 * len(ticks), 3.8), squeeze=False)
    for ax, tick in zip(axes[0], ticks):
        x, y, heading = lap.x[tick], lap.y[tick], lap.heading[tick]
        _draw_road(ax, lap.track, labels=False)
        _rays(ax, lap.track, x, y, heading, lap.seen[tick])
        _car(ax, x, y, heading)
        ax.set_xlim(x - size, x + size)
        ax.set_ylim(y - size, y + size)
        throttle, steering = lap.decided[tick]
        ax.set_title(f"{lap.t[tick]:.1f} s, {lap.speed[tick]:.0f} m/s\nthrottle {throttle:+.1f}, steering {steering:+.2f}",
                     loc="left", fontsize=10)
    plt.tight_layout()
    plt.show()


def seen_and_done(lap):
    """Top: metres of road straight ahead, and the speed. Bottom: throttle and steering. Against race time."""
    t = np.array(lap.t)
    ahead = np.array([s.get(0, min(s.values())) for s in lap.seen])
    throttle = np.array([d[0] for d in lap.decided])
    steering = np.array([d[1] for d in lap.decided])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    top.plot(t, ahead, color=ORANGE, lw=2, label="road straight ahead (m)")
    top.plot(t, lap.speed, color=BLUE, lw=2, label="speed (m/s)")
    top.set_ylim(0, 105)
    top.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    top.set_title(f"what the car saw, and what it did: {_headline(lap)}", loc="left", fontsize=11)
    bottom.step(t, throttle, where="post", color=INK, lw=1.4, label="throttle")
    bottom.step(t, steering, where="post", color=AQUA, lw=1.4, label="steering (+ = right)")
    bottom.set_ylim(-1.15, 1.15)
    bottom.set_xlabel("race time (s)")
    bottom.legend(frameon=False, fontsize=9, loc="lower right", ncol=2)
    for crash in lap.crashes:
        for ax in (top, bottom):
            ax.axvline(crash["time"], color=RED, lw=1, ls=":")
    plt.tight_layout()
    plt.show()
