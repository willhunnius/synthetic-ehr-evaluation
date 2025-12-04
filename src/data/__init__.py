"""
Data loading and preprocessing module.

This module handles:
    - Loading eICU/MIMIC data
    - Preprocessing and feature engineering
    - Feature selection for different dimensionalities
    - Train/test splitting with stratification
"""

from .loader import EICUDataLoader, MIMICDataLoader
from .preprocessing import DataPreprocessor
from .feature_selection import FeatureSelector
from .mimic_demo_loader import MIMICDemoLoader, download_mimic_demo

__all__ = [
    "EICUDataLoader",
    "MIMICDataLoader",
    "MIMICDemoLoader",
    "download_mimic_demo",
    "DataPreprocessor",
    "FeatureSelector",
]

