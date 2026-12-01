"""MEMORY: what the driver remembers from one lap to the next.

Without memory the brain sees only the last lap. It cannot know that the speed
it wants to try is the one that crashed two laps ago.
"""


class Memory:
    def __init__(self):
        self.laps = []                # one entry per lap, oldest first

    def add(self, speeds, facts, note=""):
        """Remember a lap: the corner speeds we drove, what happened, the brain's own note."""
        self.laps.append({"lap": len(self.laps) + 1, "speeds": dict(speeds), "facts": facts, "note": note})

    def last(self):
        return self.laps[-1]

    def older(self, how_many):
        """The laps before the last one, at most `how_many` of them."""
        return self.laps[:-1][-how_many:] if how_many > 0 else []

    def best(self):
        """The fastest lap that finished without a crash (None if there is none yet)."""
        clean = [lap for lap in self.laps if lap["facts"]["finished"] and lap["facts"]["crashes"] == 0]
        return min(clean, key=lambda lap: lap["facts"]["time"]) if clean else None

    def limits(self, corner, how_many):
        """What the remembered laps say about one corner:
        (the highest speed that was clean, the lowest speed that crashed)."""
        clean, crashed = None, None
        for lap in self.older(how_many) + [self.last()]:
            speed = lap["speeds"][corner]
            if lap["facts"]["corners"][corner]["crashed"]:
                crashed = speed if crashed is None else min(crashed, speed)
            else:
                clean = speed if clean is None else max(clean, speed)
        return clean, crashed
