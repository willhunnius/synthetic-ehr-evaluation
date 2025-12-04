"""
Evaluation Module

Comprehensive evaluation of synthetic data quality:
    - Fidelity: KL divergence, statistical similarity
    - Utility: Downstream task performance (mortality prediction)
    - Privacy: Membership inference attack resistance
    - Fairness: Demographic parity across groups
"""

from .fidelity import FidelityEvaluator, compute_kl_divergence
from .utility import UtilityEvaluator, train_mortality_predictor
from .privacy import PrivacyEvaluator, membership_inference_attack
from .fairness import FairnessEvaluator, compute_demographic_parity

__all__ = [
    "FidelityEvaluator",
    "compute_kl_divergence",
    "UtilityEvaluator",
    "train_mortality_predictor",
    "PrivacyEvaluator",
    "membership_inference_attack",
    "FairnessEvaluator",
    "compute_demographic_parity",
]

