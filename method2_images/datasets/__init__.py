"""
datasets package

Contains dataset classes and utilities for loading and preprocessing
multi-image and fault-labeled datasets stored in HDF5 format.
"""

from .images_faults_dataset import ImagesFaultsDataset, ImagesFaultsDataLoaderGenerator
from .stats_utils import Stats