"""
DL4H Final Project: Synthetic EHR Generation with Commercial LLMs

This package implements the reproducibility study of Lin et al. (2025):
"A Case Study Exploring the Current Landscape of Synthetic Medical Record 
Generation with Commercial LLMs"

Modules:
    - data: Data loading and preprocessing
    - generation: LLM-based synthetic data generation
    - evaluation: Fidelity, utility, privacy, and fairness metrics
    - utils: Utility functions and helpers
"""

__version__ = "1.0.0"
__author__ = "DL4H Team"

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"

# Results directories
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
LOGS_DIR = RESULTS_DIR / "logs"

# Config directory
CONFIG_DIR = PROJECT_ROOT / "config"

