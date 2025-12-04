"""
Fairness Evaluation Module

Evaluates fairness of synthetic data across demographic groups.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import entropy
from loguru import logger


def compute_demographic_parity(
    data: pd.DataFrame,
    target_column: str,
    sensitive_attribute: str,
) -> Dict[str, float]:
    """
    Compute demographic parity metrics.
    
    Demographic parity requires that the positive outcome rate is equal
    across all groups.
    
    Args:
        data: Dataset with predictions/outcomes
        target_column: Target/outcome column
        sensitive_attribute: Protected attribute column
        
    Returns:
        Dictionary with parity metrics
    """
    if sensitive_attribute not in data.columns:
        return {"error": f"Attribute {sensitive_attribute} not found"}
    
    groups = data[sensitive_attribute].dropna().unique()
    positive_rates = {}
    
    for group in groups:
        group_data = data[data[sensitive_attribute] == group]
        positive_rate = group_data[target_column].mean()
        positive_rates[str(group)] = float(positive_rate)
    
    rates = list(positive_rates.values())
    
    return {
        "positive_rates": positive_rates,
        "max_disparity": float(max(rates) - min(rates)) if rates else 0.0,
        "disparity_ratio": float(min(rates) / max(rates)) if max(rates) > 0 else 1.0,
    }


class FairnessEvaluator:
    """
    Comprehensive fairness evaluation for synthetic data.
    
    Evaluates:
        - Demographic representation in synthetic data
        - Outcome parity across groups
        - KL divergence of group distributions
    """
    
    def __init__(
        self,
        sensitive_attributes: List[str] = None,
        target_column: str = "actualhospitalmortality",
    ):
        """
        Initialize the fairness evaluator.
        
        Args:
            sensitive_attributes: List of protected attributes
            target_column: Target column name
        """
        self.sensitive_attributes = sensitive_attributes or ["gender", "ethnicity"]
        self.target_column = target_column
        self._results: Dict[str, Any] = {}
    
    def evaluate_representation(
        self,
        real_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        attribute: str,
    ) -> Dict[str, float]:
        """
        Evaluate if synthetic data preserves group representation.
        
        Args:
            real_data: Real dataset
            synthetic_data: Synthetic dataset
            attribute: Sensitive attribute to evaluate
            
        Returns:
            Dictionary with representation metrics
        """
        if attribute not in real_data.columns or attribute not in synthetic_data.columns:
            return {"error": f"Attribute {attribute} not found"}
        
        # Get distribution in real data
        real_dist = real_data[attribute].value_counts(normalize=True)
        syn_dist = synthetic_data[attribute].value_counts(normalize=True)
        
        # Align distributions
        all_groups = set(real_dist.index) | set(syn_dist.index)
        real_probs = np.array([real_dist.get(g, 1e-10) for g in all_groups])
        syn_probs = np.array([syn_dist.get(g, 1e-10) for g in all_groups])
        
        # Normalize
        real_probs = real_probs / real_probs.sum()
        syn_probs = syn_probs / syn_probs.sum()
        
        # Compute KL divergence
        kl_div = entropy(real_probs, syn_probs)
        
        return {
            "real_distribution": {str(k): float(v) for k, v in real_dist.items()},
            "synthetic_distribution": {str(k): float(v) for k, v in syn_dist.items()},
            "kl_divergence": float(kl_div),
            "representation_score": float(1.0 / (1.0 + kl_div)),  # Higher is better
        }
    
    def evaluate_outcome_parity(
        self,
        real_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        attribute: str,
    ) -> Dict[str, Any]:
        """
        Compare outcome rates across groups in real vs synthetic data.
        
        Args:
            real_data: Real dataset
            synthetic_data: Synthetic dataset
            attribute: Sensitive attribute
            
        Returns:
            Dictionary with parity metrics
        """
        real_parity = compute_demographic_parity(
            real_data, self.target_column, attribute
        )
        syn_parity = compute_demographic_parity(
            synthetic_data, self.target_column, attribute
        )
        
        if "error" in real_parity or "error" in syn_parity:
            return {"error": "Could not compute parity"}
        
        # Compare parity metrics
        real_rates = real_parity.get("positive_rates", {})
        syn_rates = syn_parity.get("positive_rates", {})
        
        # Compute rate differences per group
        rate_differences = {}
        for group in set(real_rates.keys()) & set(syn_rates.keys()):
            rate_differences[group] = abs(real_rates[group] - syn_rates[group])
        
        return {
            "real_parity": real_parity,
            "synthetic_parity": syn_parity,
            "rate_differences": rate_differences,
            "mean_rate_difference": float(np.mean(list(rate_differences.values()))) if rate_differences else 0.0,
            "parity_preserved": max(rate_differences.values()) < 0.05 if rate_differences else True,
        }
    
    def evaluate_group_utility(
        self,
        synthetic_train: pd.DataFrame,
        real_test: pd.DataFrame,
        attribute: str,
    ) -> Dict[str, float]:
        """
        Evaluate model utility across demographic groups.
        
        Args:
            synthetic_train: Synthetic training data
            real_test: Real test data
            attribute: Sensitive attribute
            
        Returns:
            Dictionary with per-group utility metrics
        """
        from sklearn.metrics import roc_auc_score
        
        try:
            from xgboost import XGBClassifier
        except ImportError:
            return {"error": "xgboost not installed"}
        
        if attribute not in real_test.columns:
            return {"error": f"Attribute {attribute} not found in test data"}
        
        # Train model on synthetic data
        feature_cols = [c for c in synthetic_train.columns 
                       if c != self.target_column and c != attribute]
        
        X_train = synthetic_train[feature_cols].fillna(0)
        y_train = synthetic_train[self.target_column]
        
        model = XGBClassifier(n_estimators=100, max_depth=6, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate per group
        group_metrics = {}
        groups = real_test[attribute].dropna().unique()
        
        for group in groups:
            group_test = real_test[real_test[attribute] == group]
            if len(group_test) < 10:
                continue
            
            X_test = group_test[feature_cols].fillna(0)
            y_test = group_test[self.target_column]
            
            if len(y_test.unique()) < 2:
                continue
            
            y_pred = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_pred)
            group_metrics[str(group)] = float(auc)
        
        if not group_metrics:
            return {"error": "No groups with sufficient data"}
        
        auc_values = list(group_metrics.values())
        
        return {
            "group_auc": group_metrics,
            "mean_auc": float(np.mean(auc_values)),
            "min_auc": float(np.min(auc_values)),
            "max_auc": float(np.max(auc_values)),
            "auc_gap": float(np.max(auc_values) - np.min(auc_values)),
        }
    
    def evaluate(
        self,
        real_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        real_test: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Run comprehensive fairness evaluation.
        
        Args:
            real_data: Real dataset
            synthetic_data: Synthetic dataset
            real_test: Optional real test set for utility evaluation
            
        Returns:
            Dictionary with all fairness metrics
        """
        logger.info("Evaluating fairness...")
        
        results = {}
        
        for attr in self.sensitive_attributes:
            if attr not in real_data.columns:
                logger.warning(f"Attribute {attr} not found, skipping...")
                continue
            
            attr_results = {
                "representation": self.evaluate_representation(
                    real_data, synthetic_data, attr
                ),
                "outcome_parity": self.evaluate_outcome_parity(
                    real_data, synthetic_data, attr
                ),
            }
            
            if real_test is not None:
                attr_results["group_utility"] = self.evaluate_group_utility(
                    synthetic_data, real_test, attr
                )
            
            results[attr] = attr_results
        
        # Overall fairness score
        representation_scores = []
        for attr, attr_results in results.items():
            if "representation" in attr_results and "representation_score" in attr_results["representation"]:
                representation_scores.append(attr_results["representation"]["representation_score"])
        
        results["overall"] = {
            "mean_representation_score": float(np.mean(representation_scores)) if representation_scores else 0.0,
            "attributes_evaluated": list(results.keys()),
        }
        
        self._results = results
        return results

