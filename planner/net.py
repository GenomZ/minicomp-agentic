"""THE NETWORK: an encoder and a decoder, both made of convolutions (a CNN).

    encoder   the matrix of a lap   (11 rows x T ticks)    ->  the code   (8 rows x T/8)
    decoder   the code                                     ->  a change for every tick (2 rows x T: throttle, line)

A convolution is a small window that slides along the ticks. The window is as tall as the
matrix (all its rows) and a few ticks wide, so every number it writes looks at everything the
driver felt and did in a short moment. That is a 2D convolution whose window is as tall as the
picture; PyTorch calls it Conv1d, because it only slides in one direction: along time.

The encoder halves the number of columns `layers` times. With 3 layers one column of the code
stands for 8 ticks = 2 seconds of race (and, because the windows overlap, it has seen more).
The decoder does the opposite: it doubles the columns `layers` times, back to one per tick.

The last layer of the decoder starts at zero: before any training the change is zero
everywhere, and the plan is exactly the lap the network was shown. Training moves it from there.
"""

from torch import nn


class EncoderDecoder(nn.Module):
    def __init__(self, rows, width=32, code=8, layers=3, kernel=5):
        super().__init__()
        pad = kernel // 2
        encoder = [nn.Conv1d(rows, width, kernel, padding=pad), nn.GELU()]               # read: all rows, `kernel` ticks
        for _ in range(layers):
            encoder += [nn.Conv1d(width, width, 4, stride=2, padding=1), nn.GELU()]       # half as many columns
        encoder += [nn.Conv1d(width, code, 1)]                                            # squeeze to `code` rows

        decoder = [nn.Conv1d(code, width, 1), nn.GELU()]
        for _ in range(layers):
            decoder += [nn.ConvTranspose1d(width, width, 4, stride=2, padding=1), nn.GELU()]   # twice as many columns
        decoder += [nn.Conv1d(width, 2, kernel, padding=pad)]                             # write: throttle and steering

        self.encoder, self.decoder = nn.Sequential(*encoder), nn.Sequential(*decoder)
        nn.init.zeros_(self.decoder[-1].weight)                                           # change nothing before training
        nn.init.zeros_(self.decoder[-1].bias)
        self.shrink = 2 ** layers                                                         # the columns must divide by this

    def encode(self, grid):
        """(batch, rows, T) -> the code (batch, code, T / shrink)"""
        return self.encoder(grid)

    def decode(self, code):
        """the code -> a change for every tick (batch, 2, T)"""
        return self.decoder(code)

    def forward(self, grid):
        return self.decode(self.encode(grid))

    def size(self):
        """How many numbers the network learns."""
        return sum(weights.numel() for weights in self.parameters())
