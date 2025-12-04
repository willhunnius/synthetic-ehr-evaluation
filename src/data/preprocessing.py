"""
Data Preprocessing Module

Handles cleaning, transformation, and preparation of EHR data for 
synthetic generation and evaluation.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from loguru import logger


class DataPreprocessor:
    """
    Preprocessor for EHR data.
    
    Handles:
        - Missing value imputation
        - Categorical encoding
        - Normalization
        - Feature extraction
        - Train/test splitting
    """
    
    # Target variable name
    TARGET_COLUMN = "actualhospitalmortality"
    
    # Columns to exclude from features
    EXCLUDE_COLUMNS = [
        "patientunitstayid",
        "patienthealthsystemstayid",
        "uniquepid",
    ]
    
    # Categorical columns
    CATEGORICAL_COLUMNS = [
        "gender",
        "ethnicity",
        "unittype",
        "unitadmitsource",
        "unitstaytype",
    ]
    
    def __init__(
        self,
        handle_missing: str = "median",
        normalize: bool = True,
        categorical_encoding: str = "onehot",
    ):
        """
        Initialize the preprocessor.
        
        Args:
            handle_missing: Strategy for missing values ("median", "mean", "drop")
            normalize: Whether to normalize numerical features
            categorical_encoding: Encoding for categorical features ("onehot", "label")
        """
        self.handle_missing = handle_missing
        self.normalize = normalize
        self.categorical_encoding = categorical_encoding
        
        # Fitted transformers
        self._label_encoders: Dict[str, LabelEncoder] = {}
        self._scaler: Optional[StandardScaler] = None
        self._feature_stats: Dict[str, Dict[str, float]] = {}
        self._fitted = False
    
    def _convert_age(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert age column, handling '> 89' values."""
        if "age" in df.columns:
            df = df.copy()
            # Handle '> 89' format common in eICU
            df["age"] = df["age"].replace("> 89", "90")
            df["age"] = pd.to_numeric(df["age"], errors="coerce")
        return df
    
    def _convert_mortality(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert mortality column to binary."""
        if self.TARGET_COLUMN in df.columns:
            df = df.copy()
            # Handle string values
            df[self.TARGET_COLUMN] = df[self.TARGET_COLUMN].map({
                "ALIVE": 0, "EXPIRED": 1,
                "Alive": 0, "Expired": 1,
                0: 0, 1: 1,
                "0": 0, "1": 1,
            })
            df[self.TARGET_COLUMN] = pd.to_numeric(
                df[self.TARGET_COLUMN], 
                errors="coerce"
            ).fillna(0).astype(int)
        return df
    
    def _impute_missing(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Impute missing values.
        
        Args:
            df: Input DataFrame
            fit: Whether to fit imputation statistics
            
        Returns:
            DataFrame with imputed values
        """
        df = df.copy()
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            if df[col].isna().any():
                if fit:
                    if self.handle_missing == "median":
                        self._feature_stats[col] = {"impute_value": df[col].median()}
                    elif self.handle_missing == "mean":
                        self._feature_stats[col] = {"impute_value": df[col].mean()}
                    else:
                        continue  # Skip for "drop"
                
                if col in self._feature_stats:
                    df[col] = df[col].fillna(self._feature_stats[col]["impute_value"])
        
        if self.handle_missing == "drop":
            df = df.dropna()
        
        return df
    
    def _encode_categorical(
        self, 
        df: pd.DataFrame, 
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Encode categorical variables.
        
        Args:
            df: Input DataFrame
            fit: Whether to fit encoders
            
        Returns:
            DataFrame with encoded categorical variables
        """
        df = df.copy()
        cat_cols = [c for c in self.CATEGORICAL_COLUMNS if c in df.columns]
        
        if self.categorical_encoding == "label":
            for col in cat_cols:
                if fit:
                    self._label_encoders[col] = LabelEncoder()
                    # Handle unseen categories
                    df[col] = df[col].fillna("Unknown")
                    self._label_encoders[col].fit(df[col].astype(str))
                
                if col in self._label_encoders:
                    df[col] = df[col].fillna("Unknown").astype(str)
                    # Handle unseen categories at transform time
                    known_classes = set(self._label_encoders[col].classes_)
                    df[col] = df[col].apply(
                        lambda x: x if x in known_classes else "Unknown"
                    )
                    df[col] = self._label_encoders[col].transform(df[col])
        
        elif self.categorical_encoding == "onehot":
            for col in cat_cols:
                df[col] = df[col].fillna("Unknown").astype(str)
            df = pd.get_dummies(df, columns=cat_cols, prefix=cat_cols)
        
        return df
    
    def _normalize_features(
        self, 
        df: pd.DataFrame, 
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Normalize numerical features.
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler
            
        Returns:
            DataFrame with normalized features
        """
        if not self.normalize:
            return df
        
        df = df.copy()
        
        # Get numerical columns excluding target
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if self.TARGET_COLUMN in numerical_cols:
            numerical_cols.remove(self.TARGET_COLUMN)
        
        # Remove ID columns
        numerical_cols = [c for c in numerical_cols if c not in self.EXCLUDE_COLUMNS]
        
        if fit:
            self._scaler = StandardScaler()
            df[numerical_cols] = self._scaler.fit_transform(df[numerical_cols])
        elif self._scaler is not None:
            df[numerical_cols] = self._scaler.transform(df[numerical_cols])
        
        return df
    
    def fit_transform(
        self, 
        df: pd.DataFrame,
        save_metadata: bool = True,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> pd.DataFrame:
        """
        Fit the preprocessor and transform the data.
        
        Args:
            df: Input DataFrame
            save_metadata: Whether to save feature metadata
            output_dir: Directory to save metadata
            
        Returns:
            Preprocessed DataFrame
        """
        logger.info(f"Preprocessing {len(df)} samples...")
        
        # Initial cleaning
        df = self._convert_age(df)
        df = self._convert_mortality(df)
        
        # Drop excluded columns
        cols_to_drop = [c for c in self.EXCLUDE_COLUMNS if c in df.columns]
        df = df.drop(columns=cols_to_drop)
        
        # Calculate and store feature statistics before transformation
        self._calculate_feature_stats(df)
        
        # Apply transformations
        df = self._impute_missing(df, fit=True)
        df = self._encode_categorical(df, fit=True)
        df = self._normalize_features(df, fit=True)
        
        self._fitted = True
        
        # Save metadata
        if save_metadata and output_dir:
            self.save_metadata(output_dir)
        
        logger.info(f"Preprocessed data shape: {df.shape}")
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessor.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Preprocessed DataFrame
        """
        if not self._fitted:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")
        
        df = self._convert_age(df)
        df = self._convert_mortality(df)
        
        cols_to_drop = [c for c in self.EXCLUDE_COLUMNS if c in df.columns]
        df = df.drop(columns=cols_to_drop)
        
        df = self._impute_missing(df, fit=False)
        df = self._encode_categorical(df, fit=False)
        df = self._normalize_features(df, fit=False)
        
        return df
    
    def _calculate_feature_stats(self, df: pd.DataFrame) -> None:
        """Calculate statistics for each feature."""
        for col in df.columns:
            if col in self.EXCLUDE_COLUMNS:
                continue
            
            if col not in self._feature_stats:
                self._feature_stats[col] = {}
            
            if df[col].dtype in [np.float64, np.int64, float, int]:
                self._feature_stats[col].update({
                    "type": "numerical",
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()),
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "median": float(df[col].median()),
                    "missing_rate": float(df[col].isna().mean()),
                })
            else:
                value_counts = df[col].value_counts(normalize=True).to_dict()
                self._feature_stats[col].update({
                    "type": "categorical",
                    "categories": list(df[col].dropna().unique()),
                    "distribution": {str(k): float(v) for k, v in value_counts.items()},
                    "missing_rate": float(df[col].isna().mean()),
                })
    
    def get_feature_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get computed feature statistics."""
        return self._feature_stats
    
    def save_metadata(self, output_dir: Union[str, Path]) -> None:
        """Save preprocessing metadata to JSON."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        metadata = {
            "config": {
                "handle_missing": self.handle_missing,
                "normalize": self.normalize,
                "categorical_encoding": self.categorical_encoding,
            },
            "feature_stats": self._feature_stats,
        }
        
        with open(output_dir / "feature_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Saved metadata to {output_dir / 'feature_metadata.json'}")
    
    def load_metadata(self, input_dir: Union[str, Path]) -> None:
        """Load preprocessing metadata from JSON."""
        input_dir = Path(input_dir)
        
        with open(input_dir / "feature_metadata.json", "r") as f:
            metadata = json.load(f)
        
        self.handle_missing = metadata["config"]["handle_missing"]
        self.normalize = metadata["config"]["normalize"]
        self.categorical_encoding = metadata["config"]["categorical_encoding"]
        self._feature_stats = metadata["feature_stats"]
        self._fitted = True
        
        logger.info(f"Loaded metadata from {input_dir / 'feature_metadata.json'}")


def prepare_data_splits(
    df: pd.DataFrame,
    target_column: str = "actualhospitalmortality",
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets.
    
    Args:
        df: Input DataFrame
        target_column: Name of target column for stratification
        test_size: Fraction of data for test set
        random_state: Random seed
        stratify: Whether to stratify by target
        
    Returns:
        Tuple of (train_df, test_df)
    """
    stratify_col = df[target_column] if stratify else None
    
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )
    
    logger.info(f"Train set: {len(train_df)} samples, "
               f"Test set: {len(test_df)} samples")
    logger.info(f"Train mortality rate: {train_df[target_column].mean():.2%}, "
               f"Test mortality rate: {test_df[target_column].mean():.2%}")
    
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

