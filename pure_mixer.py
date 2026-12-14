"""Standalone CPU inference for the Pure INT8 MLP-Mixer v2 checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F


class WindowMixerBlock(nn.Module):
    """Mix time within a shifted window, then mix channels at each time step."""

    def __init__(self, channels, window, shift):
        super().__init__()
        self.window = window
        self.shift = shift
        self.token_mlp = self.mlp(window)
        self.channel_mlp = self.mlp(channels)
        self.token_sum = nn.quantized.QFunctional()
        self.channel_sum = nn.quantized.QFunctional()

    @staticmethod
    def mlp(width):
        return nn.Sequential(
            nn.quantized.Linear(width, width),
            nn.Identity(),  # Preserve the checkpoint's folded batch-norm slot.
            nn.ReLU(),
            nn.quantized.Linear(width, width),
        )

    def forward(self, x):
        batch, frames, channels = x.shape
        right = (-frames - self.shift) % self.window
        # Pad both ends so shifted windows never wrap across chunk boundaries.
        padded = F.pad(x, (0, 0, self.shift, right))
        windows = padded.reshape(batch, -1, self.window, channels)
        mixed = self.token_mlp(windows.transpose(2, 3)).transpose(2, 3)
        mixed = mixed.reshape(batch, -1, channels)[:, self.shift:self.shift + frames]
        x = self.token_sum.add(x, mixed)
        return self.channel_sum.add(x, self.channel_mlp(x))


class PureMLPMixerINT8(nn.Module):
    """Map [batch, 1, 1, samples] to [batch, 1, ceil(samples/3), 5]."""

    basecaller_defaults = {"chunksize": 3996, "overlap": 498, "batchsize": 32}

    def __init__(self):
        super().__init__()
        self.alphabet = ["N", "A", "C", "G", "T"]
        self.stride = 3
        self.features = 96
        self.qbias = 0.0
        self.qscale = 1.0
        self.register_buffer("input_scale", torch.ones(()))
        self.patch = nn.Sequential(
            nn.quantized.Linear(self.stride, self.features),
            nn.Identity(),
            nn.ReLU(),
        )
        self.encoder = nn.Sequential(*(
            WindowMixerBlock(self.features, window=32, shift=16 if i % 2 else 0)
            for i in range(12)
        ))
        self.decoder = nn.quantized.Linear(self.features, len(self.alphabet))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:3] != (1, 1):
            raise ValueError("Pure INT8 Mixer expects [batch, 1, 1, samples]")
        x = torch.quantize_per_tensor(x, float(self.input_scale), 128, torch.quint8)
        patches = F.pad(x, (0, -x.size(-1) % self.stride)).reshape(x.size(0), -1, self.stride)
        logits = self.decoder(self.encoder(self.patch(patches))).dequantize()
        return F.softmax(logits, dim=-1).unsqueeze(1)
