"""
Feature Selection Module

Handles selection of feature subsets for different dimensionality experiments.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, SelectKBest, f_classif
from loguru import logger


class FeatureSelector:
    """
    Selector for creating feature subsets.
    
    Based on Lin et al. (2025), we test different dimensionalities:
        - 5 features: Minimal set
        - 10 features: Optimal for LLMs (AUC ~0.82)
        - 15 features: Moderate complexity
        - 20 features: Increased complexity
        - 83 features: Full feature set (AUC ~0.51)
    """
    
    # Pre-defined feature sets from the paper
    FEATURE_SETS = {
        # 10-feature set: Demographics + key vitals + key labs + outcome
        "10_features": [
            "age",
            "gender",
            "admissionweight",
            "heartrate_mean",
            "systemicsystolic_mean",
            "respiratoryrate_mean",
            "glucose_mean",
            "creatinine_mean",
            "WBC_mean",
            "actualhospitalmortality",
        ],
        
        # 5-feature set: Most critical features
        "5_features": [
            "age",
            "gender",
            "heartrate_mean",
            "creatinine_mean",
            "actualhospitalmortality",
        ],
        
        # 15-feature set: Extended critical features
        "15_features": [
            "age",
            "gender",
            "admissionweight",
            "admissionheight",
            "heartrate_mean",
            "systemicsystolic_mean",
            "systemicdiastolic_mean",
            "respiratoryrate_mean",
            "temperature_mean",
            "glucose_mean",
            "creatinine_mean",
            "BUN_mean",
            "WBC_mean",
            "Hgb_mean",
            "actualhospitalmortality",
        ],
        
        # 20-feature set: More comprehensive
        "20_features": [
            "age",
            "gender",
            "ethnicity",
            "admissionweight",
            "admissionheight",
            "heartrate_mean",
            "heartrate_max",
            "systemicsystolic_mean",
            "systemicdiastolic_mean",
            "respiratoryrate_mean",
            "temperature_mean",
            "sao2_mean",
            "glucose_mean",
            "creatinine_mean",
            "BUN_mean",
            "WBC_mean",
            "Hgb_mean",
            "platelets_mean",
            "apachescore",
            "actualhospitalmortality",
        ],
    }
    
    # Feature groups for hierarchical generation
    FEATURE_GROUPS = {
        "demographics": [
            "age", "gender", "ethnicity", "admissionweight", "admissionheight",
            "unittype", "unitadmitsource", "unitstaytype",
        ],
        "vitals": [
            "heartrate_mean", "heartrate_min", "heartrate_max",
            "systemicsystolic_mean", "systemicsystolic_min", "systemicsystolic_max",
            "systemicdiastolic_mean", "systemicdiastolic_min", "systemicdiastolic_max",
            "respiratoryrate_mean", "temperature_mean", "sao2_mean",
        ],
        "labs": [
            "glucose_mean", "creatinine_mean", "BUN_mean",
            "sodium_mean", "potassium_mean", "chloride_mean", "bicarbonate_mean",
            "WBC_mean", "Hgb_mean", "Hct_mean", "platelets_mean",
            "bilirubin_mean", "albumin_mean", "lactate_mean",
        ],
        "severity": [
            "apachescore", "predictedhospitalmortality",
        ],
        "outcome": [
            "actualhospitalmortality",
        ],
    }
    
    def __init__(self, target_column: str = "actualhospitalmortality"):
        """
        Initialize the feature selector.
        
        Args:
            target_column: Name of the target column
        """
        self.target_column = target_column
        self._selected_features: Optional[List[str]] = None
        self._feature_importance: Optional[Dict[str, float]] = None
    
    def get_predefined_set(
        self, 
        n_features: int,
        df: Optional[pd.DataFrame] = None,
    ) -> List[str]:
        """
        Get a predefined feature set.
        
        Args:
            n_features: Number of features (5, 10, 15, 20, or 83 for all)
            df: DataFrame to check for available features
            
        Returns:
            List of feature names
        """
        if n_features == 83 or n_features == "all":
            if df is not None:
                return df.columns.tolist()
            raise ValueError("DataFrame required for 'all' features")
        
        key = f"{n_features}_features"
        if key not in self.FEATURE_SETS:
            available = list(self.FEATURE_SETS.keys())
            raise ValueError(
                f"No predefined set for {n_features} features. "
                f"Available: {available}"
            )
        
        features = self.FEATURE_SETS[key].copy()
        
        # Filter to available features if df provided
        if df is not None:
            available = set(df.columns)
            features = [f for f in features if f in available]
            
            if len(features) < n_features:
                logger.warning(
                    f"Only {len(features)} of {n_features} features available"
                )
        
        return features
    
    def select_by_importance(
        self,
        df: pd.DataFrame,
        n_features: int,
        method: str = "mutual_info",
    ) -> List[str]:
        """
        Select top features by importance.
        
        Args:
            df: Input DataFrame
            n_features: Number of features to select
            method: Selection method ("mutual_info" or "f_classif")
            
        Returns:
            List of selected feature names
        """
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        
        # Handle categorical columns
        X = pd.get_dummies(X)
        
        if method == "mutual_info":
            scores = mutual_info_classif(X, y, random_state=42)
        elif method == "f_classif":
            scores, _ = f_classif(X, y)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Create importance dictionary
        self._feature_importance = dict(zip(X.columns, scores))
        
        # Sort and select top features
        sorted_features = sorted(
            self._feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Always include target
        selected = [f for f, _ in sorted_features[:n_features - 1]]
        selected.append(self.target_column)
        
        self._selected_features = selected
        return selected
    
    def select_by_groups(
        self,
        df: pd.DataFrame,
        groups: List[str],
    ) -> List[str]:
        """
        Select features by clinical groups.
        
        Args:
            df: Input DataFrame
            groups: List of group names to include
            
        Returns:
            List of selected feature names
        """
        features = []
        for group in groups:
            if group in self.FEATURE_GROUPS:
                group_features = self.FEATURE_GROUPS[group]
                features.extend([f for f in group_features if f in df.columns])
        
        # Remove duplicates while preserving order
        seen = set()
        unique_features = []
        for f in features:
            if f not in seen:
                seen.add(f)
                unique_features.append(f)
        
        self._selected_features = unique_features
        return unique_features
    
    def select_features(
        self,
        df: pd.DataFrame,
        n_features: int = 10,
        method: str = "predefined",
    ) -> pd.DataFrame:
        """
        Select features and return filtered DataFrame.
        
        Args:
            df: Input DataFrame
            n_features: Number of features to select
            method: Selection method ("predefined", "mutual_info", "f_classif")
            
        Returns:
            DataFrame with selected features only
        """
        if method == "predefined":
            features = self.get_predefined_set(n_features, df)
        else:
            features = self.select_by_importance(df, n_features, method)
        
        # Ensure target is included
        if self.target_column not in features:
            features.append(self.target_column)
        
        # Filter DataFrame
        available_features = [f for f in features if f in df.columns]
        
        logger.info(f"Selected {len(available_features)} features: {available_features}")
        
        return df[available_features]
    
    def get_feature_schema(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Get schema information for selected features.
        
        Useful for prompting LLMs with feature constraints.
        
        Args:
            df: DataFrame with selected features
            
        Returns:
            Dictionary with feature schemas
        """
        schema = {}
        
        for col in df.columns:
            if df[col].dtype in [np.float64, np.float32]:
                schema[col] = {
                    "type": "float",
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()),
                }
            elif df[col].dtype in [np.int64, np.int32]:
                schema[col] = {
                    "type": "integer",
                    "min": int(df[col].min()),
                    "max": int(df[col].max()),
                    "mean": float(df[col].mean()),
                }
            else:
                schema[col] = {
                    "type": "categorical",
                    "categories": df[col].dropna().unique().tolist(),
                    "distribution": df[col].value_counts(normalize=True).to_dict(),
                }
        
        return schema
    
    def get_group_statistics(
        self,
        df: pd.DataFrame,
        grouping_vars: List[str] = ["gender", "age_group"],
    ) -> Dict[str, pd.DataFrame]:
        """
        Calculate statistics by demographic groups.
        
        For Group-Based generation strategy.
        
        Args:
            df: Input DataFrame
            grouping_vars: Variables to group by
            
        Returns:
            Dictionary mapping group names to statistics DataFrames
        """
        # Create age groups if not present
        if "age_group" in grouping_vars and "age_group" not in df.columns:
            if "age" in df.columns:
                df = df.copy()
                df["age_group"] = pd.cut(
                    df["age"],
                    bins=[0, 40, 60, 75, 100],
                    labels=["18-40", "40-60", "60-75", "75+"]
                )
        
        # Filter to available grouping vars
        grouping_vars = [v for v in grouping_vars if v in df.columns]
        
        if not grouping_vars:
            logger.warning("No valid grouping variables found")
            return {}
        
        group_stats = {}
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        for name, group_df in df.groupby(grouping_vars):
            if isinstance(name, tuple):
                group_name = "_".join(str(x) for x in name)
            else:
                group_name = str(name)
            
            stats = group_df[numerical_cols].describe().T
            stats["mortality_rate"] = group_df[self.target_column].mean()
            stats["count"] = len(group_df)
            
            group_stats[group_name] = stats
        
        return group_stats

