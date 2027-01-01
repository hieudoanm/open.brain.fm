"""Open multimodal brain foundation-model components."""

from .config import OpenBrainModelConfig, StrokeModelConfig, get_preset
from .modalities import MODALITY_SPECS, NeuralModalitySpec, get_modality_spec, modality_names
from .model import OpenBrainFoundationModel, StrokeBrainFoundationModel
from .patchify import patchify, unpatchify
from .positional import FourierPositionEncoder
from .unification import ChannelUnificationModule, CoordinateReconstructionDecoder

__all__ = [
    "ChannelUnificationModule",
    "CoordinateReconstructionDecoder",
    "FourierPositionEncoder",
    "OpenBrainFoundationModel",
    "OpenBrainModelConfig",
    "MODALITY_SPECS",
    "NeuralModalitySpec",
    "StrokeBrainFoundationModel",
    "StrokeModelConfig",
    "get_modality_spec",
    "get_preset",
    "modality_names",
    "patchify",
    "unpatchify",
]
__version__ = "0.1.0"
