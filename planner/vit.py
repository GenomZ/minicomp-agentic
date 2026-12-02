"""THE TRANSFORMER: the same job as net.py (the CNN), done with attention instead of convolutions.

    encoder   the matrix of a lap (11 rows x T ticks)
              -> cut into patches: all 11 rows x `patch` ticks (8 ticks = 2 s of race)
              -> every patch becomes one token: `dim` numbers (one linear layer)
              -> + where the patch is in the lap (its position)
              -> `depth` transformer blocks: every token looks at ALL the other tokens (attention)
              -> the code: `dim` rows x T/patch columns, one column per patch
    decoder   every column of the code -> the change of its own `patch` ticks, throttle and line (one linear layer)

This is a vision transformer (ViT): it reads a picture in patches. Here the patches are as tall
as the matrix, because the rows of the matrix are not a picture in that direction: row 3 is not
"next to" row 4 in the way tick 3 is next to tick 4.

The difference to the CNN in one sentence: a convolution sees a few ticks at a time and needs
several layers to see further; attention lets every patch see the whole lap in one step,
and learns where to look.

As in the CNN, the last layer starts at zero: before training the change is zero everywhere.
"""

import math

import torch
from torch import nn


class Block(nn.Module):
    """One transformer block: every token looks at all tokens (attention), then thinks alone (a small MLP)."""

    def __init__(self, dim, heads, mlp):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp), nn.GELU(), nn.Linear(dim * mlp, dim))
        self.looked = None                                     # the last attention weights: who looked at whom

    def forward(self, tokens):
        seen = self.norm1(tokens)
        looked, weights = self.attention(seen, seen, seen, need_weights=True)    # weights: averaged over the heads
        self.looked = weights.detach()                         # (batch, tokens, tokens), every row sums to 1
        tokens = tokens + looked
        return tokens + self.mlp(self.norm2(tokens))


class VisionTransformer(nn.Module):
    def __init__(self, rows, patch=8, dim=32, heads=4, depth=3, mlp=2):
        super().__init__()
        self.patch, self.dim = patch, dim
        self.embed = nn.Linear(rows * patch, dim)              # a patch (11 x 8 numbers) -> a token (dim numbers)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2 * patch)                  # a token -> throttle and line for its `patch` ticks
        nn.init.zeros_(self.head.weight)                       # change nothing before training
        nn.init.zeros_(self.head.bias)
        self.shrink = patch                                    # the columns must divide by this

    def encode(self, grid):
        """(batch, rows, T) -> the code (batch, dim, T / patch): one column per patch, as in the CNN."""
        batch, rows, ticks = grid.shape
        patches = grid.reshape(batch, rows, ticks // self.patch, self.patch).permute(0, 2, 1, 3)
        tokens = self.embed(patches.reshape(batch, ticks // self.patch, rows * self.patch))
        tokens = tokens + positions(tokens.shape[1], self.dim)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens).transpose(1, 2)

    def decode(self, code):
        """the code -> a change for every tick (batch, 2, T)"""
        batch, _, count = code.shape
        out = self.head(code.transpose(1, 2))                  # (batch, patches, 2 * patch)
        return out.reshape(batch, count, 2, self.patch).permute(0, 2, 1, 3).reshape(batch, 2, count * self.patch)

    def forward(self, grid):
        return self.decode(self.encode(grid))

    def attention(self, grid):
        """Who looks at whom, in every block: a list of (batch, patches, patches) tensors.
        Row i is patch i: how much of its attention goes to every patch of the lap (the row sums to 1)."""
        with torch.no_grad():
            self.encode(grid)
        return [block.looked for block in self.blocks]

    def size(self):
        """How many numbers the network learns."""
        return sum(weights.numel() for weights in self.parameters())


def positions(count, dim):
    """Where every patch is in the lap, as `dim` waves of different lengths (the sine positions of the
    first transformer). No weights to learn, so it works for a lap of any length, also on a new track."""
    where = torch.arange(count, dtype=torch.float32)[:, None]
    speed = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    waves = torch.zeros(count, dim)
    waves[:, 0::2] = torch.sin(where * speed)
    waves[:, 1::2] = torch.cos(where * speed)
    return waves
