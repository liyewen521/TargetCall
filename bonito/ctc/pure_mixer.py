"""Convolution-free Mixer for nanopore signals."""

import torch
from torch import nn
from torch.nn import functional as F

from .modeltinynoskipx011 import LightCallCTC


class FeatureBatchNorm(nn.BatchNorm1d):
    def forward(self, x):
        return super().forward(x.reshape(-1, self.num_features)).reshape_as(x)


class WindowMixerBlock(nn.Module):
    def __init__(self, channels, channel_hidden, window, token_hidden, shift, int8):
        super().__init__()
        self.window = window
        self.shift = shift
        linear = nn.quantized.Linear if int8 else nn.Linear
        add = nn.quantized.QFunctional if int8 else nn.quantized.FloatFunctional
        self.token_mlp = self.mlp(linear, window, token_hidden, int8)
        self.channel_mlp = self.mlp(linear, channels, channel_hidden, int8)
        self.token_sum = add()
        self.channel_sum = add()

    @staticmethod
    def mlp(linear, features, hidden, int8):
        layers = nn.Sequential(
            linear(features, hidden),
            nn.Identity() if int8 else FeatureBatchNorm(hidden),
            nn.ReLU(),
            linear(hidden, features),
        )
        if not int8:
            nn.init.normal_(layers[-1].weight, std=.01)
            nn.init.zeros_(layers[-1].bias)
        return layers

    def forward(self, x):
        batch, frames, channels = x.shape
        right = (-frames - self.shift) % self.window
        # Padding lets shifted windows mix neighboring windows without wrapping the chunk.
        padded = F.pad(x, (0, 0, self.shift, right))
        windows = padded.reshape(batch, -1, self.window, channels)
        mixed = self.token_mlp(windows.transpose(2, 3)).transpose(2, 3)
        mixed = mixed.reshape(batch, -1, channels)[:, self.shift:self.shift + frames]
        x = self.token_sum.add(x, mixed)
        return self.channel_sum.add(x, self.channel_mlp(x))


class PureMLPMixer(LightCallCTC):
    """Patch projection followed by shifted time-window and per-token channel MLPs."""

    def __init__(self, config, int8=False):
        super().__init__(config)
        mixer = config['mixer']
        self.features = mixer['channels']
        window = mixer['window']
        self.cpu_only = int8
        linear = nn.quantized.Linear if int8 else nn.Linear
        self.patch = nn.Sequential(
            linear(self.stride, self.features),
            nn.Identity() if int8 else FeatureBatchNorm(self.features),
            nn.ReLU(),
        )
        self.encoder = nn.Sequential(*(
            WindowMixerBlock(
                self.features, mixer['channel_hidden'], window,
                mixer['token_hidden'], window // 2 if i % 2 else 0, int8,
            )
            for i in range(mixer['depth'])
        ))
        self.decoder = linear(self.features, len(self.alphabet))

    def logits(self, x):
        batch, channels, samples = x.shape
        if channels != 1:
            raise ValueError('Pure MLP-Mixer expects one signal channel.')
        patches = F.pad(x, (0, -samples % self.stride)).reshape(batch, -1, self.stride)
        return self.decoder(self.encoder(self.patch(patches))).transpose(0, 1)

    def forward(self, x):
        return F.softmax(self.logits(x), dim=-1)


class PureMLPMixerINT8(PureMLPMixer):
    def __init__(self, config):
        super().__init__(config, int8=True)
        self.register_buffer('input_scale', torch.ones(()))

    def logits(self, x):
        quantized = torch.quantize_per_tensor(x, float(self.input_scale), 128, torch.quint8)
        return super().logits(quantized).dequantize()
