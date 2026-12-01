"""Tracks.

A track is a closed centre line with a constant width. The car is "on track"
while it is closer to the centre line than half the width.

    from racekit import get_track
    track = get_track("school")
    track.corners        # list of corners: id, direction, radius, where it is

Convention used everywhere in this project:  + = RIGHT,  - = LEFT.
"""

import numpy as np

STEP = 1.0   # metres between two points of the centre line


class Track:
    def __init__(self, name, control_points, width=12.0):
        self.name = name
        self.width = width
        self.half = width / 2

        self.xy = _smooth_closed_line(np.array(control_points, dtype=float))
        self.n = len(self.xy)                    # number of points = length in metres
        self.length = self.n * STEP

        ahead = np.roll(self.xy, -1, axis=0) - self.xy
        self.heading = np.arctan2(ahead[:, 1], ahead[:, 0])        # direction of travel
        self.curvature = curvature_of(self.xy)                     # 1 / radius, + = right turn
        self.corners = _find_corners(self.curvature)
        self.sector = _sectors(self.corners, self.n)               # which corner each point belongs to

    # ------------------------------------------------------------------ geometry helpers
    def point(self, index):
        """Centre-line point at `index` metres from the start (wraps around)."""
        return self.xy[int(index) % self.n]

    def right_of(self, index):
        """Unit vector pointing to the right-hand side of the track at `index`."""
        h = self.heading[int(index) % self.n]
        return np.array([np.sin(h), -np.cos(h)])

    def locate(self, x, y, near):
        """Where is the car? Returns (index, offset): metres along the track and
        metres to the side of the centre line (+ = right). `near` is the last known index."""
        window = (np.arange(-10, 40) + int(near)) % self.n
        distance = np.hypot(self.xy[window, 0] - x, self.xy[window, 1] - y)
        index = int(window[np.argmin(distance)])
        to_car = np.array([x, y]) - self.xy[index]
        return index, float(to_car @ self.right_of(index))

    def corner_at(self, index):
        """The corner whose sector contains `index`."""
        return self.corners[self.sector[int(index) % self.n]]

    def __repr__(self):
        return f"Track({self.name!r}, {self.length:.0f} m, {len(self.corners)} corners)"


# ---------------------------------------------------------------------- building a track
def _smooth_closed_line(points):
    """Round the corners of a closed polygon (Chaikin corner cutting), then resample every STEP metres."""
    for _ in range(7):
        nxt = np.roll(points, -1, axis=0)
        cut = np.empty((2 * len(points), 2))
        cut[0::2] = 0.75 * points + 0.25 * nxt
        cut[1::2] = 0.25 * points + 0.75 * nxt
        points = cut
    closed = np.vstack([points, points[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    dist = np.concatenate([[0], np.cumsum(seg)])
    n = int(dist[-1] // STEP)
    at = np.linspace(0, dist[-1], n, endpoint=False)
    return np.column_stack([np.interp(at, dist, closed[:, 0]), np.interp(at, dist, closed[:, 1])])


def curvature_of(xy, smooth=15):
    """Curvature (1/radius) at every point of a closed line. + = turning right."""
    ahead = np.roll(xy, -1, axis=0) - xy
    heading = np.unwrap(np.arctan2(ahead[:, 1], ahead[:, 0]))
    turn = np.roll(heading, -1) - heading
    turn = (turn + np.pi) % (2 * np.pi) - np.pi                   # the wrap-around point
    step = np.hypot(ahead[:, 0], ahead[:, 1])
    curvature = -turn / np.maximum(step, 1e-9)                    # minus: heading goes DOWN in a right turn
    kernel = np.ones(smooth) / smooth
    padded = np.concatenate([curvature[-smooth:], curvature, curvature[:smooth]])
    return np.convolve(padded, kernel, mode="same")[smooth:-smooth]


def _find_corners(curvature, max_radius=75.0, min_length=8, join_gap=15):
    """A corner = a stretch where the radius is tighter than `max_radius` metres."""
    n = len(curvature)
    tight = np.abs(curvature) > 1 / max_radius
    side = np.sign(curvature) * tight                              # -1 left, 0 straight, +1 right
    start_at = int(np.argmin(tight))                               # begin on a straight
    corners, i = [], 0
    while i < n:
        j = (start_at + i) % n
        if side[j] == 0:
            i += 1
            continue
        length = 0
        while length < n and side[(j + length) % n] == side[j]:
            length += 1
        same_as_last = corners and corners[-1]["direction"] == side[j] and (j - corners[-1]["end"]) % n < join_gap
        if same_as_last:                                           # two bumps of one bend: join them
            corners[-1]["end"] = int((j + length - 1) % n)
        elif length >= min_length:
            corners.append({"direction": side[j], "start": int(j), "end": int((j + length - 1) % n)})
        i += length
    corners.sort(key=lambda c: c["start"])
    for number, corner in enumerate(corners, start=1):
        inside = (corner["start"] + np.arange((corner["end"] - corner["start"]) % n + 1)) % n
        corner["id"] = f"T{number}"
        corner["apex"] = int(inside[np.argmax(np.abs(curvature[inside]))])
        corner["radius"] = round(float(1 / abs(curvature[corner["apex"]])), 1)
        corner["direction"] = "right" if corner["direction"] > 0 else "left"
    return corners


def _sectors(corners, n):
    """Give every point of the track to the nearest corner. A sector = a corner
    plus half of the straight before it and half of the straight after it."""
    sector = np.zeros(n, dtype=int)
    for k, corner in enumerate(corners):
        nxt = corners[(k + 1) % len(corners)]
        gap = (nxt["start"] - corner["end"]) % n
        border = corner["end"] + gap // 2
        for i in range(corner["end"], corner["end"] + gap + 1):
            sector[i % n] = k if i <= border else (k + 1) % len(corners)
        for i in range(corner["start"], corner["start"] + (corner["end"] - corner["start"]) % n + 1):
            sector[i % n] = k
    return sector


# ---------------------------------------------------------------------- the tracks
# Each track is a list of (x, y) corner points in metres. The start line is
# between the first and the second point. Draw your own: add a list here.
LAYOUTS = {
    # warm-up: two long straights, two wide ends
    "oval": [(0, 0), (160, 0), (200, 40), (200, 90), (160, 130), (0, 130), (-40, 90), (-40, 40)],

    # practice: a bit of everything
    "school": [(0, 0), (220, 0), (300, 40), (300, 130), (240, 160), (190, 120), (130, 150),
               (150, 230), (60, 270), (-20, 230), (10, 150), (-50, 110), (-60, 30)],

    # race day
    "grand_prix": [(0, 0), (280, 0), (350, 30), (370, 110), (310, 150), (250, 110), (190, 150),
                   (230, 230), (330, 250), (350, 330), (270, 370), (150, 340), (120, 260),
                   (40, 280), (-40, 240), (-20, 160), (-90, 110), (-70, 20)],
}


def get_track(name="school"):
    return Track(name, LAYOUTS[name])
