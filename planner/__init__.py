"""planner: a plan for every tick, written by a network whose only teacher is the lap time. Notebooks 13 and 14.

    matrix.py      one lap as a matrix: rows = what the driver feels and does, columns = ticks
    follower.py    the follower: steers the car to the line of the plan (the only part that looks at the road)
    twin.py        the simulator again, in PyTorch: the lap time gets a gradient
    net.py         the encoder and the decoder: convolutions (a CNN)
    vit.py         the encoder and the decoder: a vision transformer (the same job, with attention)
    train.py       CNN_CONFIG, the start laps, the training, the exam in the real simulator      read this
    pictures.py    the pictures of notebooks 13 and 14

Needs PyTorch: pip install torch (the processor build is enough). Nothing here changes driver/ or racekit/.
"""

from . import matrix
from .net import EncoderDecoder
from .vit import VisionTransformer
from .twin import Twin, lap_time, wall
from . import follower
from .train import CNN_CONFIG, VIT_CONFIG, Planner, train, drive_plan, start_laps
from . import pictures
