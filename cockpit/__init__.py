"""cockpit: the model at the wheel, numbers in and numbers out. Notebooks 11 and 12.

    probe.py       look inside one decision: the pieces the model reads, its choices,
                   many answers to one question, one number changed at a time        (notebook 11)
    eyes.py        distance sensors, a rule that drives with them, a quiz,
                   and a lap with the model at the wheel                             (notebook 12)
    pictures.py    the pictures of notebooks 11 and 12

Nothing here changes driver/ or racekit/.
"""

from . import probe, eyes, pictures
from .eyes import EYES_CONFIG, drive_lap_with_eyes
