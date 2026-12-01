"""Pictures: look at tracks, laps and sessions.

    from racekit import show
    show.track(track)            the track with its corners
    show.lap(lap)                one lap: the line, coloured by speed
    show.replay(lap)             the same lap as an animation
    show.compare({"a": lap1, "b": lap2})     speed of several laps along the track
    show.session(session)        lap times of a session, and what the brain changed
    show.thought(session, 3)     what the brain read and answered after lap 3
    show.card(session)           your result card as a PNG, for the Slack channel
"""

import json
import uuid
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from .sim import CAR

INK, SOFT, GRID, ROAD = "#191919", "#666666", "#e3e3e3", "#eeeeee"
BLUE, ORANGE, AQUA, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#dc3c3d"
SPEED_COLORS = LinearSegmentedColormap.from_list("speed", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


# ---------------------------------------------------------------------- the track
def _edges(track):
    right = np.column_stack([np.sin(track.heading), -np.cos(track.heading)])
    close = lambda line: np.vstack([line, line[:1]])
    return close(track.xy - track.half * right), close(track.xy + track.half * right)


def _draw_road(ax, track, labels=True):
    left, right = _edges(track)
    ax.fill(*np.vstack([left, right[::-1]]).T, color=ROAD, zorder=1)
    ax.plot(*left.T, color="#bdbdbd", lw=1, zorder=2)
    ax.plot(*right.T, color="#bdbdbd", lw=1, zorder=2)
    start, side = track.xy[0], track.right_of(0)
    ax.plot(*np.array([start - track.half * side, start + track.half * side]).T, color=INK, lw=2.5, zorder=3)
    if labels:
        for corner in track.corners:
            outside = -1 if corner["direction"] == "right" else 1          # put the label on the outside of the bend
            spot = track.xy[corner["apex"]] + outside * (track.half + 9) * track.right_of(corner["apex"])
            ax.text(*spot, corner["id"], ha="center", va="center", fontsize=9, color=SOFT, zorder=4)
    ax.set_aspect("equal")
    ax.axis("off")


def track(track):
    """The track: grey road, corner names, start line (black). The car drives anticlockwise or clockwise as drawn from the line."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    _draw_road(ax, track)
    arrow_from, arrow_to = track.xy[8], track.xy[40]
    ax.annotate("", arrow_to, arrow_from, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.5}, zorder=5)
    ax.set_title(f"{track.name}: {track.length:.0f} m, {len(track.corners)} corners", loc="left", fontsize=12)
    plt.show()


# ---------------------------------------------------------------------- one lap
def _draw_lap(ax, lap, labels=True):
    _draw_road(ax, lap.track, labels)
    points = np.column_stack([lap.x, lap.y])
    pieces = np.stack([points[:-1], points[1:]], axis=1)
    jumps = np.hypot(*(points[1:] - points[:-1]).T) > 25                   # a crash moves the car: do not draw that
    line = LineCollection(pieces[~jumps], cmap=SPEED_COLORS, array=np.array(lap.speed[:-1])[~jumps],
                          linewidths=3, zorder=6, capstyle="round")
    line.set_clim(0, CAR["top_speed"])
    ax.add_collection(line)
    for crash in lap.crashes:
        ax.plot(crash["x"], crash["y"], marker="X", ms=11, color=RED, mec="white", mew=1.2, zorder=8)
        ax.text(crash["x"] + 6, crash["y"] + 6, "crash", color=RED, fontsize=9, zorder=8)
    return line


def _headline(lap):
    if not lap.finished:
        return "did not finish"
    if lap.crashes:
        return f"{lap.time:.2f} s with {len(lap.crashes)} crash(es)"
    return f"{lap.time:.2f} s, clean"


def lap(lap, title=""):
    """One lap. Light blue = slow, dark blue = fast. A red X = crash."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    line = _draw_lap(ax, lap)
    bar = fig.colorbar(line, ax=ax, shrink=0.6, pad=0.02)
    bar.set_label("speed (m/s)")
    bar.outline.set_visible(False)
    ax.set_title(f"{title + ': ' if title else ''}{_headline(lap)}", loc="left", fontsize=12)
    plt.show()


def compare(laps):
    """Speed along the track for up to four laps. laps = {"name": lap, ...}"""
    colors = [BLUE, ORANGE, AQUA, VIOLET]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    track_ = next(iter(laps.values())).track
    for corner in track_.corners:
        width = (corner["end"] - corner["start"]) % track_.n
        ax.axvspan(corner["start"], corner["start"] + width, color="#f4f4f4", zorder=0)
        ax.text(corner["start"] + width / 2, CAR["top_speed"] + 1.5, corner["id"], ha="center", fontsize=8, color=SOFT)
    for (name, one), color in zip(laps.items(), colors):
        index, speed = np.array(one.index), np.array(one.speed)
        speed = np.where(np.diff(index, prepend=index[0]) < -50, np.nan, speed)
        ax.plot(index, speed, color=color, lw=2, label=f"{name}  ({_headline(one)})")
    ax.set_xlabel("metres from the start line")
    ax.set_ylabel("speed (m/s)")
    ax.set_xlim(0, track_.n)
    ax.set_ylim(0, CAR["top_speed"] + 4)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Speed along the lap (grey bands = corners)", loc="left", fontsize=12)
    plt.show()


# ---------------------------------------------------------------------- a session
def session(session):
    """Left: the lap times of the session. Right: the corner speeds the brain chose, lap by lap."""
    laps = session.laps
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})

    numbers = np.arange(1, len(laps) + 1)
    times = [one.time for one in laps]
    best = session.best
    left.bar(numbers, times, width=0.62, color=[BLUE if one.clean else "#f2b8b8" for one in laps])
    for number, one in zip(numbers, laps):
        if not one.clean:
            left.text(number, one.time + 0.3, "crash" if one.finished else "out", ha="center", color=RED, fontsize=8)
        elif one is best:
            left.text(number, one.time + 0.3, f"{one.time:.2f}", ha="center", color=INK, fontsize=9, fontweight="bold")
    clean_times = [one.time for one in laps if one.clean] or times
    left.set_ylim(min(clean_times) * 0.9, max(times) * 1.04)
    left.set_xticks(numbers)
    left.set_xlabel("lap")
    left.set_ylabel("lap time (s)")
    left.grid(axis="x", visible=False)
    left.set_title("Lap times (best lap in bold)", loc="left", fontsize=11)

    corners = [corner["id"] for corner in session.track.corners]
    table = np.array([[one.speeds[c] for one in laps] for c in corners])
    image = right.imshow(table, cmap=SPEED_COLORS, aspect="auto", vmin=table.min() - 0.02, vmax=table.max() + 0.02)
    for row, corner in enumerate(corners):
        for col, one in enumerate(laps):
            crashed = any(crash["corner"] == corner for crash in one.crashes)
            dark = image.norm(table[row, col]) > 0.55
            right.text(col, row, "crash" if crashed else f"{table[row, col]:.2f}", ha="center", va="center", fontsize=8,
                       color=RED if crashed and not dark else "white" if dark else INK,
                       fontweight="bold" if crashed else "normal")
    right.set_xticks(range(len(laps)), numbers)
    right.set_yticks(range(len(corners)), corners)
    right.set_xlabel("lap")
    right.grid(False)
    right.set_title("Corner speeds chosen for each lap (1.00 = grip limit)", loc="left", fontsize=11)
    fig.tight_layout()
    plt.show()


def thought(session, lap=1):
    """Print what the brain read after `lap`, what it answered, and what the guard did."""
    found = [t for t in session.thoughts if t["lap"] == lap]
    if not found:
        print(f"no thought after lap {lap} (the brain thinks after laps 1 to {len(session.thoughts)})")
        return
    t = found[0]
    print("=" * 30, f"WHAT THE BRAIN READ after lap {lap}", "=" * 30)
    print(t["situation"])
    print("\n" + "=" * 30, f"WHAT THE BRAIN ANSWERED ({t['answer']['source']})", "=" * 30)
    print(t["answer"]["raw"] or json.dumps({k: t["answer"][k] for k in ("speeds", "say")}, indent=1))
    print("\n" + "=" * 30, "WHAT THE GUARD DID", "=" * 30)
    print("\n".join(t["guard"]) or "nothing: the proposal was inside the limits")


# ---------------------------------------------------------------------- result card
def card(result, config=None, folder="results"):
    """Save your result as a PNG and show it. Post the file in the Slack channel.
    card(session)        the best clean lap of a lap-driver session
    card(lap, config)    one lap of the tick driver"""
    session = result if hasattr(result, "laps") else None
    if session:
        config = session.config
        lap = session.best or min(session.laps, key=lambda one: one.time)
    else:
        lap = result
    fig = plt.figure(figsize=(11, 5.6))
    ax = fig.add_axes([0.02, 0.04, 0.60, 0.9])
    _draw_lap(ax, lap, labels=False)
    x = 0.66
    fig.text(x, 0.86, config["name"], fontsize=24, fontweight="bold")
    fig.text(x, 0.79, f"track: {lap.track.name}", fontsize=12, color=SOFT)
    fig.text(x, 0.60, f"{lap.time:.2f} s" if lap.finished else "DNF", fontsize=48, fontweight="bold",
             color=INK if lap.clean else RED)
    fig.text(x, 0.53, "clean lap" if lap.clean else f"{len(lap.crashes)} crash(es): does not count", fontsize=12,
             color=SOFT if lap.clean else RED)
    lines = [f"brain: {config['model']}"]
    if hasattr(lap, "decisions"):
        lines.append(f"mode: every tick ({lap.decisions} decisions)")
    else:
        lines.append(f"mode: once per lap ({config['laps']} laps)" + (f", best was lap {session.laps.index(lap) + 1}" if session else ""))
        lines.append(f"line {config['line']}  lookahead {config['lookahead']}  start speed {config['start_speed']}")
        lines.append(f"memory {config['memory_laps']} laps  awareness {'on' if config['awareness'] else 'off'}  max step {config['max_step']}")
    for row, text in enumerate(lines):
        fig.text(x, 0.42 - row * 0.055, text, fontsize=10.5, color=INK if row == 0 else SOFT)
    fig.text(x, 0.08, "light blue = slow, dark blue = fast", fontsize=9, color=SOFT)

    Path(folder).mkdir(exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() else "_" for ch in config["name"]).strip("_") or "driver"
    path = Path(folder) / f"{safe_name}_{lap.track.name}.png"
    fig.savefig(path, dpi=130)
    plt.show()
    print(f"saved: {path.resolve()}")


# ---------------------------------------------------------------------- animation
def replay(lap, speed=2):
    """Play a lap as an animation. Buttons: play/pause, 1x 2x 4x, and a slider to scrub."""
    from IPython.display import HTML, display
    display(HTML(replay_html(lap, speed)))


def replay_data(lap):
    left, right = _edges(lap.track)
    step = max(1, lap.track.n // 400)
    return {
        "name": lap.track.name,
        "left": np.round(left[::step], 1).tolist(), "right": np.round(right[::step], 1).tolist(),
        "start": [np.round(lap.track.xy[0] - lap.track.half * lap.track.right_of(0), 1).tolist(),
                  np.round(lap.track.xy[0] + lap.track.half * lap.track.right_of(0), 1).tolist()],
        "t": np.round(lap.t, 2).tolist(), "x": np.round(lap.x, 1).tolist(), "y": np.round(lap.y, 1).tolist(),
        "h": np.round(lap.heading, 3).tolist(), "v": np.round(lap.speed, 1).tolist(),
        "crashes": [[c["time"], round(c["x"], 1), round(c["y"], 1)] for c in lap.crashes],
        "radio": [[lap.t[tick], text] for tick, text in lap.radio if tick < len(lap.t)],
        "time": lap.time, "finished": lap.finished, "top": CAR["top_speed"],
    }


def replay_html(lap, speed=2):
    name = "replay_" + uuid.uuid4().hex[:8]
    return (_REPLAY_PAGE.replace("__ID__", name).replace("__SPEED__", str(speed))
            .replace("__DATA__", json.dumps(replay_data(lap))))


_REPLAY_PAGE = """
<div id="__ID__" style="font-family:system-ui,sans-serif;background:#fff;color:#191919;border:1px solid #e3e3e3;border-radius:8px;padding:10px;max-width:760px">
  <canvas width="740" height="440" style="width:100%;display:block"></canvas>
  <div style="display:flex;gap:8px;align-items:center;margin-top:6px;font-size:13px">
    <button data-a="play" style="width:64px">pause</button>
    <button data-s="1">1x</button><button data-s="2">2x</button><button data-s="4">4x</button>
    <input type="range" min="0" max="1000" value="0" style="flex:1">
    <span data-a="clock" style="width:150px;text-align:right;font-variant-numeric:tabular-nums"></span>
  </div>
</div>
<script>
(function () {
  const D = __DATA__, root = document.getElementById("__ID__");
  const cv = root.querySelector("canvas"), g = cv.getContext("2d");
  const slider = root.querySelector("input"), clock = root.querySelector('[data-a="clock"]');
  const playBtn = root.querySelector('[data-a="play"]');
  let rate = __SPEED__, playing = true, now = 0, last = null;
  const end = D.t[D.t.length - 1];
  const xs = D.left.concat(D.right).map(p => p[0]), ys = D.left.concat(D.right).map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const k = Math.min((cv.width - 40) / (x1 - x0), (cv.height - 70) / (y1 - y0));
  const ox = (cv.width - k * (x1 - x0)) / 2, oy = (cv.height - 30 - k * (y1 - y0)) / 2;
  const P = (x, y) => [ox + (x - x0) * k, cv.height - 30 - oy - (y - y0) * k];
  const shade = v => { const f = Math.max(0, Math.min(1, v / D.top));
    return `rgb(${Math.round(204 - 190 * f)},${Math.round(227 - 166 * f)},${Math.round(253 - 127 * f)})`; };
  function path(points) { g.beginPath(); points.forEach((p, i) => { const q = P(p[0], p[1]); i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); }); }
  function draw() {
    g.clearRect(0, 0, cv.width, cv.height);
    path(D.left.concat(D.right.slice().reverse())); g.fillStyle = "#eeeeee"; g.fill();
    g.lineWidth = 1; g.strokeStyle = "#bdbdbd"; path(D.left); g.stroke(); path(D.right); g.stroke();
    g.lineWidth = 3; g.strokeStyle = "#191919"; path(D.start); g.stroke();
    let i = 0; while (i < D.t.length - 2 && D.t[i + 1] <= now) i++;
    g.lineWidth = 3; g.lineCap = "round";
    for (let j = 1; j <= i; j++) {
      if (Math.hypot(D.x[j] - D.x[j - 1], D.y[j] - D.y[j - 1]) > 25) continue;
      const a = P(D.x[j - 1], D.y[j - 1]), b = P(D.x[j], D.y[j]);
      g.strokeStyle = shade(D.v[j]); g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
    }
    D.crashes.forEach(c => { if (c[0] <= now) { const q = P(c[1], c[2]); g.fillStyle = "#dc3c3d";
      g.font = "bold 16px system-ui"; g.fillText("\\u2715 crash", q[0] + 6, q[1] - 6); } });
    const f = Math.max(0, Math.min(1, (now - D.t[i]) / Math.max(D.t[i + 1] - D.t[i], 1e-6)));
    const far = Math.hypot(D.x[i + 1] - D.x[i], D.y[i + 1] - D.y[i]) > 25;
    const cx = far ? D.x[i] : D.x[i] + f * (D.x[i + 1] - D.x[i]), cy = far ? D.y[i] : D.y[i] + f * (D.y[i + 1] - D.y[i]);
    const q = P(cx, cy);
    g.save(); g.translate(q[0], q[1]); g.rotate(-D.h[i]);
    g.fillStyle = "#f47230"; g.strokeStyle = "#fff"; g.lineWidth = 1.5;
    g.beginPath(); g.roundRect(-9, -5, 18, 10, 3); g.fill(); g.stroke(); g.restore();
    let said = ""; D.radio.forEach(r => { if (r[0] <= now) said = r[1]; });
    g.fillStyle = "#191919"; g.font = "13px system-ui";
    g.fillText(D.name + "   speed " + D.v[i].toFixed(0) + " m/s", 12, cv.height - 10);
    if (said) { g.fillStyle = "#666"; g.fillText("\\u201c" + said.slice(0, 70) + "\\u201d", 230, cv.height - 10); }
    const done = now >= end;
    clock.textContent = done ? (D.finished ? "lap " + D.time.toFixed(2) + " s" : "did not finish") : now.toFixed(1) + " s";
    slider.value = Math.round(1000 * now / end);
  }
  function frame(ts) {
    if (!root.isConnected) return;
    if (last !== null && playing) { now = Math.min(end, now + rate * (ts - last) / 1000); if (now >= end) { playing = false; playBtn.textContent = "again"; } }
    last = ts; draw(); requestAnimationFrame(frame);
  }
  playBtn.onclick = () => { if (now >= end) now = 0; playing = !playing; playBtn.textContent = playing ? "pause" : "play"; };
  root.querySelectorAll("[data-s]").forEach(b => b.onclick = () => { rate = +b.dataset.s; });
  slider.oninput = () => { now = end * slider.value / 1000; playing = false; playBtn.textContent = "play"; };
  requestAnimationFrame(frame);
})();
</script>
"""
