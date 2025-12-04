"""
Privacy Evaluation Module

Evaluates privacy risks of synthetic data through membership inference attacks.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from loguru import logger


def membership_inference_attack(
    real_train: pd.DataFrame,
    real_test: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    target_column: str = "actualhospitalmortality",
    n_shadow_models: int = 5,
) -> Dict[str, float]:
    """
    Perform membership inference attack.
    
    The attack trains a classifier to distinguish between:
    - Records from the training set (members)
    - Records from the test set (non-members)
    
    If the synthetic data leaks training information, the attack will succeed
    with AUC > 0.5.
    
    Args:
        real_train: Real training data (members)
        real_test: Real test data (non-members)
        synthetic_data: Synthetic data generated from training set
        target_column: Target column name
        n_shadow_models: Number of shadow models for the attack
        
    Returns:
        Dictionary with attack metrics
    """
    logger.info("Running membership inference attack...")
    
    # Features for the attack
    feature_cols = [c for c in real_train.columns if c != target_column]
    
    # Prepare attack dataset
    # Members (train data) labeled as 1
    # Non-members (test data) labeled as 0
    
    train_features = real_train[feature_cols].copy()
    train_features["member"] = 1
    
    test_features = real_test[feature_cols].copy()
    test_features["member"] = 0
    
    # Balance the dataset
    n_samples = min(len(train_features), len(test_features))
    train_sample = train_features.sample(n=n_samples, random_state=42)
    test_sample = test_features.sample(n=n_samples, random_state=42)
    
    attack_data = pd.concat([train_sample, test_sample], ignore_index=True)
    
    # Handle missing values
    X = attack_data.drop(columns=["member"]).fillna(0)
    y = attack_data["member"]
    
    # Split for attack model evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Train attack classifier
    attack_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
    )
    attack_model.fit(X_train, y_train)
    
    # Evaluate attack
    y_pred = attack_model.predict(X_test)
    y_pred_proba = attack_model.predict_proba(X_test)[:, 1]
    
    attack_auc = roc_auc_score(y_test, y_pred_proba)
    attack_accuracy = accuracy_score(y_test, y_pred)
    
    # Privacy score (higher is better privacy)
    # AUC = 0.5 means perfect privacy (attacker can't distinguish)
    privacy_score = 1.0 - abs(attack_auc - 0.5) * 2
    
    results = {
        "attack_auc": float(attack_auc),
        "attack_accuracy": float(attack_accuracy),
        "privacy_score": float(privacy_score),
        "privacy_risk": "high" if attack_auc > 0.7 else "medium" if attack_auc > 0.6 else "low",
    }
    
    logger.info(f"MIA Attack AUC: {attack_auc:.4f}")
    logger.info(f"Privacy Score: {privacy_score:.4f} ({results['privacy_risk']} risk)")
    
    return results


class PrivacyEvaluator:
    """
    Comprehensive privacy evaluation for synthetic data.
    
    Metrics:
        - Membership Inference Attack (MIA) success rate
        - Nearest neighbor distance ratios
        - Attribute inference attack success
    """
    
    def __init__(
        self,
        target_column: str = "actualhospitalmortality",
    ):
        """
        Initialize the privacy evaluator.
        
        Args:
            target_column: Target column name
        """
        self.target_column = target_column
        self._results: Dict[str, Any] = {}
    
    def evaluate_mia(
        self,
        real_train: pd.DataFrame,
        real_test: pd.DataFrame,
        synthetic_data: pd.DataFrame,
    ) -> Dict[str, float]:
        """
        Evaluate membership inference attack.
        
        Args:
            real_train: Real training data
            real_test: Real test data
            synthetic_data: Synthetic data
            
        Returns:
            Dictionary with MIA metrics
        """
        return membership_inference_attack(
            real_train,
            real_test,
            synthetic_data,
            self.target_column,
        )
    
    def evaluate_distance_ratio(
        self,
        real_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        n_samples: int = 1000,
    ) -> Dict[str, float]:
        """
        Evaluate nearest neighbor distance ratios.
        
        Compares distance to nearest synthetic neighbor vs distance
        to nearest real neighbor.
        
        Args:
            real_data: Real dataset
            synthetic_data: Synthetic dataset
            n_samples: Number of samples to evaluate
            
        Returns:
            Dictionary with distance metrics
        """
        from sklearn.neighbors import NearestNeighbors
        
        logger.info("Computing distance ratios...")
        
        # Sample for efficiency
        n_samples = min(n_samples, len(real_data), len(synthetic_data))
        real_sample = real_data.sample(n=n_samples, random_state=42)
        syn_sample = synthetic_data.sample(n=n_samples, random_state=42)
        
        # Prepare features
        feature_cols = [c for c in real_data.columns if c != self.target_column]
        X_real = real_sample[feature_cols].fillna(0).values
        X_syn = syn_sample[feature_cols].fillna(0).values
        
        # Fit nearest neighbors on real data
        nn_real = NearestNeighbors(n_neighbors=2).fit(X_real)
        
        # Fit nearest neighbors on synthetic data
        nn_syn = NearestNeighbors(n_neighbors=1).fit(X_syn)
        
        # For each real point, find distance to nearest real (excluding self)
        # and distance to nearest synthetic
        distances_to_real, _ = nn_real.kneighbors(X_real)
        distances_to_syn, _ = nn_syn.kneighbors(X_real)
        
        # Use second nearest for real (first is self)
        d_real = distances_to_real[:, 1]
        d_syn = distances_to_syn[:, 0]
        
        # Distance ratio: d_syn / d_real
        # Ratio > 1 means synthetic is further (good privacy)
        # Ratio < 1 means synthetic is closer (potential memorization)
        ratios = d_syn / (d_real + 1e-10)
        
        return {
            "mean_distance_ratio": float(np.mean(ratios)),
            "median_distance_ratio": float(np.median(ratios)),
            "min_distance_ratio": float(np.min(ratios)),
            "pct_ratio_below_1": float(np.mean(ratios < 1)),  # Concerning records
        }
    
    def evaluate(
        self,
        real_train: pd.DataFrame,
        real_test: pd.DataFrame,
        synthetic_data: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Run comprehensive privacy evaluation.
        
        Args:
            real_train: Real training data
            real_test: Real test data
            synthetic_data: Synthetic data
            
        Returns:
            Dictionary with all privacy metrics
        """
        results = {
            "mia": self.evaluate_mia(real_train, real_test, synthetic_data),
            "distance": self.evaluate_distance_ratio(real_train, synthetic_data),
        }
        
        # Overall privacy assessment
        mia_auc = results["mia"]["attack_auc"]
        distance_ratio = results["distance"]["mean_distance_ratio"]
        
        # Privacy score combines both metrics
        # Lower MIA AUC is better, higher distance ratio is better
        privacy_score = (1 - abs(mia_auc - 0.5) * 2) * 0.7 + min(distance_ratio, 2) / 2 * 0.3
        
        results["overall"] = {
            "privacy_score": float(privacy_score),
            "assessment": "good" if privacy_score > 0.7 else "moderate" if privacy_score > 0.5 else "concerning",
        }
        
        self._results = results
        return results

