"""HBC-Net: hierarchy-conditioned binary output learning utilities.

The package implements the HBC-specific method components described in the
Neurocomputing manuscript: the ordinary-binary codebook, target conversion,
masked Dice--BCE losses, hierarchy-conditioned gated-affine modulation,
progressive branch activation, deterministic semantic reconstruction,
component filtering, metrics, and execution manifests.

The U-Mamba/nnU-Net backbone used for the reported experiments is treated as an
external, version-bound dependency. See ``integrations/nnunetv2`` and the
reproducibility documentation before attributing a checkpoint to the paper.
"""

from .codebook import HBCCodebook
from .decoding import DecodeConfig, decode_probabilities
from .losses import HBCMultiBranchLoss
from .model import HBCNet3D, HBCNetOutput
from .version import __version__

__all__ = [
    "DecodeConfig",
    "HBCCodebook",
    "HBCMultiBranchLoss",
    "HBCNet3D",
    "HBCNetOutput",
    "__version__",
    "decode_probabilities",
]
