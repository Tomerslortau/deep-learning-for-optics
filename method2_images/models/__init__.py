"""
models package

Contains model architectures and loss functions for image-metadata fusion and prediction tasks.
"""

from .losses import NonStandardizedSubsetL1Loss
from .multi_resnet18_mlp import MultiResNet18_MLP