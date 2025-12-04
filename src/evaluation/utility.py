"""
Utility Evaluation Module

Measures synthetic data utility through downstream task performance.
Primary task: ICU mortality prediction using XGBoost.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from loguru import logger

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


def train_mortality_predictor(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    target_column: str = "actualhospitalmortality",
    model_params: Optional[Dict] = None,
) -> Tuple[Any, Dict[str, float]]:
    """
    Train XGBoost classifier for ICU mortality prediction.
    
    Args:
        train_data: Training data (can be real or synthetic)
        test_data: Test data (should always be real)
        target_column: Name of target column
        model_params: XGBoost parameters
        
    Returns:
        Tuple of (trained model, evaluation metrics)
    """
    if XGBClassifier is None:
        raise ImportError("xgboost not installed. Run: pip install xgboost")
    
    # Default parameters
    default_params = {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "use_label_encoder": False,
        "eval_metric": "logloss",
    }
    
    if model_params:
        default_params.update(model_params)
    
    # Prepare data
    feature_cols = [c for c in train_data.columns if c != target_column]
    
    X_train = train_data[feature_cols]
    y_train = train_data[target_column]
    X_test = test_data[feature_cols]
    y_test = test_data[target_column]
    
    # Encode categorical columns
    for col in X_train.columns:
        if X_train[col].dtype == 'object':
            # Simple label encoding for categorical
            X_train[col] = pd.Categorical(X_train[col]).codes
            X_test[col] = pd.Categorical(X_test[col]).codes
    
    # Handle any remaining NaN values (only for numeric columns)
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    X_train[numeric_cols] = X_train[numeric_cols].fillna(X_train[numeric_cols].median())
    X_test[numeric_cols] = X_test[numeric_cols].fillna(X_train[numeric_cols].median())
    
    # Train model
    model = XGBClassifier(**default_params)
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_pred_proba),
        "auprc": average_precision_score(y_test, y_pred_proba),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }
    
    return model, metrics


class UtilityEvaluator:
    """
    Comprehensive utility evaluation for synthetic data.
    
    Implements Train-on-Synthetic, Test-on-Real (TSTR) evaluation paradigm.
    """
    
    def __init__(
        self,
        target_column: str = "actualhospitalmortality",
        model_params: Optional[Dict] = None,
        cv_folds: int = 5,
    ):
        """
        Initialize the utility evaluator.
        
        Args:
            target_column: Name of target column
            model_params: XGBoost parameters
            cv_folds: Number of cross-validation folds
        """
        self.target_column = target_column
        self.model_params = model_params or {}
        self.cv_folds = cv_folds
        self._results: Dict[str, Any] = {}
    
    def evaluate_tstr(
        self,
        synthetic_train: pd.DataFrame,
        real_test: pd.DataFrame,
    ) -> Dict[str, float]:
        """
        Train-on-Synthetic, Test-on-Real evaluation.
        
        This is the primary evaluation paradigm from the paper.
        
        Args:
            synthetic_train: Synthetic training data
            real_test: Real test data
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Evaluating TSTR (Train-Synthetic, Test-Real)...")
        
        _, metrics = train_mortality_predictor(
            synthetic_train,
            real_test,
            self.target_column,
            self.model_params,
        )
        
        logger.info(f"TSTR AUC: {metrics['auc']:.4f}")
        logger.info(f"TSTR AUPRC: {metrics['auprc']:.4f}")
        
        return metrics
    
    def evaluate_trtr(
        self,
        real_train: pd.DataFrame,
        real_test: pd.DataFrame,
    ) -> Dict[str, float]:
        """
        Train-on-Real, Test-on-Real evaluation (baseline).
        
        Args:
            real_train: Real training data
            real_test: Real test data
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Evaluating TRTR (Train-Real, Test-Real) baseline...")
        
        _, metrics = train_mortality_predictor(
            real_train,
            real_test,
            self.target_column,
            self.model_params,
        )
        
        logger.info(f"TRTR AUC: {metrics['auc']:.4f}")
        logger.info(f"TRTR AUPRC: {metrics['auprc']:.4f}")
        
        return metrics
    
    def evaluate_combined(
        self,
        real_train: pd.DataFrame,
        synthetic_train: pd.DataFrame,
        real_test: pd.DataFrame,
        synthetic_ratio: float = 0.5,
    ) -> Dict[str, float]:
        """
        Evaluate with combined real and synthetic training data.
        
        Args:
            real_train: Real training data
            synthetic_train: Synthetic training data
            real_test: Real test data
            synthetic_ratio: Ratio of synthetic data in combined set
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating combined training (synthetic ratio: {synthetic_ratio})...")
        
        # Sample from synthetic data
        n_synthetic = int(len(real_train) * synthetic_ratio / (1 - synthetic_ratio))
        n_synthetic = min(n_synthetic, len(synthetic_train))
        
        synthetic_sample = synthetic_train.sample(n=n_synthetic, random_state=42)
        combined_train = pd.concat([real_train, synthetic_sample], ignore_index=True)
        
        _, metrics = train_mortality_predictor(
            combined_train,
            real_test,
            self.target_column,
            self.model_params,
        )
        
        return metrics
    
    def evaluate_cross_validation(
        self,
        data: pd.DataFrame,
        data_type: str = "real",
    ) -> Dict[str, float]:
        """
        Cross-validation evaluation.
        
        Args:
            data: Dataset to evaluate
            data_type: Label for logging ("real" or "synthetic")
            
        Returns:
            Dictionary of CV metrics
        """
        logger.info(f"Running {self.cv_folds}-fold CV on {data_type} data...")
        
        if XGBClassifier is None:
            raise ImportError("xgboost not installed")
        
        feature_cols = [c for c in data.columns if c != self.target_column]
        X = data[feature_cols].fillna(data[feature_cols].median())
        y = data[self.target_column]
        
        model = XGBClassifier(
            **{**{"n_estimators": 100, "max_depth": 6, "random_state": 42},
               **self.model_params}
        )
        
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        
        auc_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
        
        return {
            "mean_auc": float(np.mean(auc_scores)),
            "std_auc": float(np.std(auc_scores)),
            "min_auc": float(np.min(auc_scores)),
            "max_auc": float(np.max(auc_scores)),
        }
    
    def evaluate(
        self,
        real_train: pd.DataFrame,
        real_test: pd.DataFrame,
        synthetic_train: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Run comprehensive utility evaluation.
        
        Args:
            real_train: Real training data
            real_test: Real test data
            synthetic_train: Synthetic training data
            
        Returns:
            Dictionary with all utility metrics
        """
        results = {
            "tstr": self.evaluate_tstr(synthetic_train, real_test),
            "trtr": self.evaluate_trtr(real_train, real_test),
        }
        
        # Calculate utility gap
        results["utility_gap"] = {
            "auc_gap": results["trtr"]["auc"] - results["tstr"]["auc"],
            "auprc_gap": results["trtr"]["auprc"] - results["tstr"]["auprc"],
        }
        
        self._results = results
        
        logger.info(f"Utility gap (AUC): {results['utility_gap']['auc_gap']:.4f}")
        
        return results
    
    def get_feature_importance(
        self,
        train_data: pd.DataFrame,
        n_top: int = 20,
    ) -> List[Tuple[str, float]]:
        """
        Get feature importance from trained model.
        
        Args:
            train_data: Training data
            n_top: Number of top features to return
            
        Returns:
            List of (feature_name, importance) tuples
        """
        if XGBClassifier is None:
            return []
        
        feature_cols = [c for c in train_data.columns if c != self.target_column]
        X = train_data[feature_cols].fillna(train_data[feature_cols].median())
        y = train_data[self.target_column]
        
        model = XGBClassifier(n_estimators=100, max_depth=6, random_state=42)
        model.fit(X, y)
        
        importance = list(zip(feature_cols, model.feature_importances_))
        importance.sort(key=lambda x: x[1], reverse=True)
        
        return importance[:n_top]

