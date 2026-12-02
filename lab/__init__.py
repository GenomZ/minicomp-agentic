"""lab: reference experiments. One short file per part of the driver, in the order of the loop.

    senses_plus -> views -> clocks -> brains -> guards        and midlap, tick_plus for other clocks
    (senses)      (awareness) (when)   (brain)   (guard)

The driver you race with is in driver/. Nothing here changes it.
"""

from .open_driver import drive
from .bench import Bench
from . import senses_plus, views, clocks, brains, guards, midlap, tick_plus
