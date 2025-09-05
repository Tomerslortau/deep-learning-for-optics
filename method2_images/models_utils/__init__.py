"""
model_utils package

Contains model architectures and loss functions for the predictions of deviation vectors (faults) according to given images
"""

from .losses import NonStandardizedSubsetL1Loss
from .ResNet18 import ResNet18
