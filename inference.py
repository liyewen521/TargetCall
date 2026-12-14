"""Standalone, explicit TargetCall inference models.

Each model lives in its own PyTorch module and returns NDWC softmax
probabilities ``[batch, 1, time, 5]``. The convolutional models use flattened
weights. The Pure INT8 Mixer loads its packed PyTorch checkpoint directly.
"""

import os

import torch

from default import DefaultModel
from pure_mixer import PureMLPMixerINT8
from tinyx0111 import TinyX0111Model
from tinyx011 import TinyX011Model
from tinyx01 import TinyX01Model
from tinyx2 import TinyX2Model
from tinyx3 import TinyX3Model
from tinyx3_ivfs import Model as TinyX3IVFSModel


MODEL_CLASSES = {
    "default": DefaultModel,
    "TINYX0111": TinyX0111Model,
    "TINYX011": TinyX011Model,
    "TINYX011_PURE_MIXER_INT8": PureMLPMixerINT8,
    "TINYX01": TinyX01Model,
    "TINYX2": TinyX2Model,
    "TINYX3": TinyX3Model,
    "tinyx3_ivfs": TinyX3IVFSModel,
}

WEIGHTS_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")


def create_model(name="default"):
    """Construct a model without loading any weights."""
    try:
        model_class = MODEL_CLASSES[name]
    except KeyError as error:
        available = ", ".join(MODEL_CLASSES)
        raise ValueError(f"unknown model '{name}'; choose from: {available}") from error
    return model_class()


def to_deploy_shapes(state):
    """Give 1D conv weights their H=1 dimension so they fit Conv2d layers."""
    return {
        key: value.unsqueeze(2) if value.dim() == 3 else value
        for key, value in state.items()
    }


def flatten_state_dict(state):
    """Strip wrapper prefixes and adapt conv weights to the deploy layout."""
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    elif "state_dict" in state:
        state = state["state_dict"]
    elif "model" in state:
        state = state["model"]
    return to_deploy_shapes({
        key[7:] if key.startswith("module.") else key: value
        for key, value in state.items()
    })


def load_weights(model, weights, map_location="cpu", strict=True):
    """Load a standalone model from a checkpoint or an in-memory state dict."""
    packed = isinstance(model, PureMLPMixerINT8)
    if packed and torch.device(map_location).type != "cpu":
        raise ValueError("Pure INT8 Mixer requires CPU quantized kernels. Select --device cpu.")
    if isinstance(weights, (str, bytes, os.PathLike)):
        state = torch.load(weights, map_location=map_location)
    else:
        state = weights
    # Quantized Linear stores packed tuples and version metadata on the state dict.
    if not packed:
        state = flatten_state_dict(state)
    model.load_state_dict(state, strict=strict)
    return model


def load_model(name="default", weights=None, device="cpu"):
    """Construct, load, and prepare a model for inference."""
    model = create_model(name)
    if weights is None:
        if isinstance(model, PureMLPMixerINT8):
            weights = os.path.join(WEIGHTS_DIRECTORY, name, "weights_2.tar")
        else:
            weights = os.path.join(WEIGHTS_DIRECTORY, name + ".pt")
    load_weights(model, weights, map_location=device)
    model.to(device)
    model.eval()
    return model


__all__ = [
    "DefaultModel",
    "TinyX0111Model",
    "TinyX011Model",
    "PureMLPMixerINT8",
    "TinyX01Model",
    "TinyX2Model",
    "TinyX3Model",
    "TinyX3IVFSModel",
    "MODEL_CLASSES",
    "WEIGHTS_DIRECTORY",
    "create_model",
    "to_deploy_shapes",
    "flatten_state_dict",
    "load_weights",
    "load_model",
]
