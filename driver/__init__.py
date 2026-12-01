"""driver: the agentic racing driver. Six small modules, meant to be read.

    senses -> memory -> awareness -> brain -> guard -> hands
"""

from .config import CONFIG
from .lap_driver import drive_session, Session
from .tick_driver import drive_lap_every_tick
