"""
MIMIC-IV Demo Dataset Loader

Loads the freely available MIMIC-IV demo dataset for testing.
No credentialing required!

Dataset: https://physionet.org/content/mimic-iv-demo/2.2/
- 100 patients
- De-identified subset of MIMIC-IV
"""

import os
import gzip
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from loguru import logger


class MIMICDemoLoader:
    """
    Loader for the MIMIC-IV Demo dataset.
    
    This is a freely available subset of MIMIC-IV with 100 patients.
    Perfect for testing code before getting full data access.
    """
    
    BASE_URL = "https://physionet.org/files/mimic-iv-demo/2.2"
    
    # Required files for our analysis
    REQUIRED_FILES = {
        # Core patient information
        "hosp/patients.csv.gz": "patients",
        "hosp/admissions.csv.gz": "admissions",
        
        # ICU stays
        "icu/icustays.csv.gz": "icustays",
        
        # Chart events (vitals) - this is large, we'll use derived tables
        "icu/chartevents.csv.gz": "chartevents",
        
        # Lab events
        "hosp/labevents.csv.gz": "labevents",
        
        # Diagnoses
        "hosp/diagnoses_icd.csv.gz": "diagnoses",
    }
    
    # Key vital sign item IDs from MIMIC
    VITAL_ITEMIDS = {
        "heart_rate": [220045],
        "sbp": [220050, 220179],  # Systolic BP
        "dbp": [220051, 220180],  # Diastolic BP
        "temperature": [223761, 223762],  # Fahrenheit, Celsius
        "respiratory_rate": [220210, 224690],
        "spo2": [220277],
    }
    
    # Key lab test item IDs
    LAB_ITEMIDS = {
        "glucose": [50931, 50809],
        "creatinine": [50912],
        "bun": [51006],
        "sodium": [50983, 50824],
        "potassium": [50971, 50822],
        "wbc": [51301, 51300],
        "hemoglobin": [51222, 50811],
        "platelets": [51265],
        "bilirubin": [50885],
    }
    
    def __init__(
        self,
        data_dir: Union[str, Path] = None,
        auto_download: bool = True,
    ):
        """
        Initialize the MIMIC-IV demo loader.
        
        Args:
            data_dir: Directory to store/load data
            auto_download: Whether to automatically download if not present
        """
        if data_dir is None:
            # Default to project data directory
            data_dir = Path(__file__).parent.parent.parent / "data" / "raw" / "mimic-iv-demo"
        
        self.data_dir = Path(data_dir)
        self.auto_download = auto_download
        self._dataframes: Dict[str, pd.DataFrame] = {}
    
    def download(self, force: bool = False) -> None:
        """
        Download the MIMIC-IV demo dataset.
        
        Args:
            force: Re-download even if files exist
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Downloading MIMIC-IV demo dataset to {self.data_dir}")
        
        for file_path, name in self.REQUIRED_FILES.items():
            local_path = self.data_dir / file_path
            local_path.parent.mkdir(parents=True, exist_ok=True)
            
            if local_path.exists() and not force:
                logger.info(f"  ○ {name} already exists")
                continue
            
            url = f"{self.BASE_URL}/{file_path}"
            logger.info(f"  ↓ Downloading {name}...")
            
            try:
                urlretrieve(url, local_path)
                logger.info(f"  ✓ {name} downloaded")
            except Exception as e:
                logger.error(f"  ✗ Failed to download {name}: {e}")
                raise
        
        logger.info("Download complete!")
    
    def _load_table(self, name: str) -> pd.DataFrame:
        """Load a single table."""
        if name in self._dataframes:
            return self._dataframes[name]
        
        # Find the file
        file_path = None
        for path, table_name in self.REQUIRED_FILES.items():
            if table_name == name:
                file_path = self.data_dir / path
                break
        
        if file_path is None or not file_path.exists():
            if self.auto_download:
                self.download()
            else:
                raise FileNotFoundError(f"Table {name} not found at {file_path}")
        
        logger.info(f"Loading {name}...")
        df = pd.read_csv(file_path, compression="gzip")
        self._dataframes[name] = df
        
        return df
    
    def _extract_vitals(self, stay_ids: List[int]) -> pd.DataFrame:
        """Extract vital sign statistics for ICU stays."""
        try:
            chartevents = self._load_table("chartevents")
        except Exception as e:
            logger.warning(f"Could not load chartevents: {e}")
            return pd.DataFrame({"stay_id": stay_ids})
        
        # Filter to relevant stays and vital signs
        all_vital_ids = []
        for ids in self.VITAL_ITEMIDS.values():
            all_vital_ids.extend(ids)
        
        vitals = chartevents[
            (chartevents["stay_id"].isin(stay_ids)) &
            (chartevents["itemid"].isin(all_vital_ids))
        ].copy()
        
        if vitals.empty:
            return pd.DataFrame({"stay_id": stay_ids})
        
        # Map itemid to vital name
        id_to_vital = {}
        for vital_name, item_ids in self.VITAL_ITEMIDS.items():
            for item_id in item_ids:
                id_to_vital[item_id] = vital_name
        
        vitals["vital_name"] = vitals["itemid"].map(id_to_vital)
        vitals["valuenum"] = pd.to_numeric(vitals["valuenum"], errors="coerce")
        
        # Aggregate by stay and vital
        stats = vitals.groupby(["stay_id", "vital_name"])["valuenum"].agg([
            "mean", "min", "max", "std"
        ]).reset_index()
        
        # Pivot to wide format
        result = stats.pivot(index="stay_id", columns="vital_name")
        result.columns = [f"{vital}_{stat}" for stat, vital in result.columns]
        result = result.reset_index()
        
        return result
    
    def _extract_labs(self, subject_ids: List[int]) -> pd.DataFrame:
        """Extract laboratory value statistics."""
        try:
            labevents = self._load_table("labevents")
        except Exception as e:
            logger.warning(f"Could not load labevents: {e}")
            return pd.DataFrame({"subject_id": subject_ids})
        
        # Filter to relevant subjects and lab tests
        all_lab_ids = []
        for ids in self.LAB_ITEMIDS.values():
            all_lab_ids.extend(ids)
        
        labs = labevents[
            (labevents["subject_id"].isin(subject_ids)) &
            (labevents["itemid"].isin(all_lab_ids))
        ].copy()
        
        if labs.empty:
            return pd.DataFrame({"subject_id": subject_ids})
        
        # Map itemid to lab name
        id_to_lab = {}
        for lab_name, item_ids in self.LAB_ITEMIDS.items():
            for item_id in item_ids:
                id_to_lab[item_id] = lab_name
        
        labs["lab_name"] = labs["itemid"].map(id_to_lab)
        labs["valuenum"] = pd.to_numeric(labs["valuenum"], errors="coerce")
        
        # Aggregate by subject and lab
        stats = labs.groupby(["subject_id", "lab_name"])["valuenum"].agg([
            "mean", "min", "max"
        ]).reset_index()
        
        # Pivot to wide format
        result = stats.pivot(index="subject_id", columns="lab_name")
        result.columns = [f"{lab}_{stat}" for stat, lab in result.columns]
        result = result.reset_index()
        
        return result
    
    def load(self) -> pd.DataFrame:
        """
        Load and merge MIMIC-IV demo data into analysis-ready format.
        
        Returns:
            DataFrame with patient features and mortality outcome
        """
        # Load core tables
        patients = self._load_table("patients")
        admissions = self._load_table("admissions")
        icustays = self._load_table("icustays")
        
        logger.info(f"Patients: {len(patients)}, Admissions: {len(admissions)}, ICU Stays: {len(icustays)}")
        
        # Merge patient and ICU stay info
        df = icustays.merge(
            patients[["subject_id", "gender", "anchor_age"]],
            on="subject_id",
            how="left"
        )
        
        # Add admission info (for mortality)
        # Note: MIMIC-IV uses 'race' instead of 'ethnicity'
        admission_cols = ["hadm_id", "subject_id", "hospital_expire_flag", "admission_type"]
        if "race" in admissions.columns:
            admission_cols.append("race")
        elif "ethnicity" in admissions.columns:
            admission_cols.append("ethnicity")
        
        df = df.merge(
            admissions[admission_cols],
            on=["subject_id", "hadm_id"],
            how="left"
        )
        
        # Rename columns to match our schema
        rename_map = {
            "anchor_age": "age",
            "hospital_expire_flag": "actualhospitalmortality",
            "los": "icu_los",
        }
        if "race" in df.columns:
            rename_map["race"] = "ethnicity"
        
        df = df.rename(columns=rename_map)
        
        # Extract vitals (this may be slow)
        logger.info("Extracting vital signs...")
        vitals = self._extract_vitals(df["stay_id"].tolist())
        if not vitals.empty and len(vitals.columns) > 1:
            df = df.merge(vitals, on="stay_id", how="left")
        
        # Extract labs
        logger.info("Extracting lab values...")
        labs = self._extract_labs(df["subject_id"].tolist())
        if not labs.empty and len(labs.columns) > 1:
            df = df.merge(labs, on="subject_id", how="left")
        
        # Select and order columns
        core_cols = [
            "subject_id", "stay_id", "age", "gender", "ethnicity",
            "actualhospitalmortality", "icu_los"
        ]
        
        # Get available columns
        available_cols = [c for c in core_cols if c in df.columns]
        other_cols = [c for c in df.columns if c not in core_cols and c not in ["hadm_id", "admission_type"]]
        
        df = df[available_cols + other_cols]
        
        # Convert mortality to int
        df["actualhospitalmortality"] = df["actualhospitalmortality"].fillna(0).astype(int)
        
        logger.info(f"Loaded {len(df)} ICU stays with {len(df.columns)} features")
        logger.info(f"Mortality rate: {df['actualhospitalmortality'].mean():.2%}")
        
        return df
    
    def get_feature_subset(
        self,
        df: pd.DataFrame,
        n_features: int = 10,
    ) -> pd.DataFrame:
        """
        Get a subset of features similar to the paper's configuration.
        
        Args:
            df: Full DataFrame
            n_features: Number of features (10 or all)
            
        Returns:
            DataFrame with selected features
        """
        # 10-feature subset (matching paper's approach)
        features_10 = [
            "age",
            "gender",
            "heart_rate_mean",
            "sbp_mean",
            "respiratory_rate_mean",
            "glucose_mean",
            "creatinine_mean",
            "wbc_mean",
            "hemoglobin_mean",
            "actualhospitalmortality",
        ]
        
        if n_features == 10:
            available = [f for f in features_10 if f in df.columns]
            # Fill missing features with available ones
            if len(available) < 10:
                remaining = [c for c in df.columns 
                            if c not in available 
                            and c not in ["subject_id", "stay_id", "hadm_id"]]
                available.extend(remaining[:10 - len(available)])
            return df[available]
        else:
            # Return all features except IDs
            exclude = ["subject_id", "stay_id", "hadm_id"]
            return df[[c for c in df.columns if c not in exclude]]


def download_mimic_demo(data_dir: Optional[str] = None) -> Path:
    """
    Convenience function to download MIMIC-IV demo dataset.
    
    Args:
        data_dir: Directory to store data
        
    Returns:
        Path to data directory
    """
    loader = MIMICDemoLoader(data_dir=data_dir)
    loader.download()
    return loader.data_dir


if __name__ == "__main__":
    # Quick test
    loader = MIMICDemoLoader()
    
    print("Downloading MIMIC-IV demo dataset...")
    loader.download()
    
    print("\nLoading data...")
    df = loader.load()
    
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nSample:")
    print(df.head())

