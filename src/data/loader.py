"""
Data Loader Module

Handles loading of eICU and MIMIC datasets from various sources.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import numpy as np
from loguru import logger


class BaseDataLoader:
    """Base class for dataset loaders."""
    
    def __init__(self, data_dir: Union[str, Path]):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Path to the directory containing raw data files
        """
        self.data_dir = Path(data_dir)
        self._validate_data_dir()
    
    def _validate_data_dir(self) -> None:
        """Validate that the data directory exists."""
        if not self.data_dir.exists():
            logger.warning(f"Data directory does not exist: {self.data_dir}")
            logger.info("Creating directory structure...")
            self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load(self) -> pd.DataFrame:
        """Load the dataset. Must be implemented by subclasses."""
        raise NotImplementedError


class EICUDataLoader(BaseDataLoader):
    """
    Loader for the eICU Collaborative Research Database.
    
    The eICU database contains:
        - 88,857 patient samples
        - 83 clinical features
        - 8.67% mortality rate
    
    Key tables:
        - patient: Demographics
        - apachePatientResult: Severity scores
        - lab: Laboratory values
        - vitalPeriodic: Vital signs
    """
    
    # Required tables
    REQUIRED_TABLES = [
        "patient",
        "apachePatientResult",
        "lab",
        "vitalPeriodic",
    ]
    
    # Feature mapping from tables
    FEATURE_MAPPING = {
        "patient": [
            "patientunitstayid",
            "age",
            "gender",
            "ethnicity",
            "admissionheight",
            "admissionweight",
            "unittype",
            "unitadmitsource",
            "unitstaytype",
        ],
        "apachePatientResult": [
            "patientunitstayid",
            "apachescore",
            "actualhospitalmortality",
            "predictedhospitalmortality",
        ],
    }
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        use_cache: bool = True,
        cache_dir: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize the eICU data loader.
        
        Args:
            data_dir: Path to the eICU data directory
            use_cache: Whether to use cached processed data
            cache_dir: Directory to store cached data
        """
        super().__init__(data_dir)
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir else self.data_dir.parent / "processed"
        
    def _check_data_availability(self) -> Dict[str, bool]:
        """Check which data files are available."""
        availability = {}
        for table in self.REQUIRED_TABLES:
            file_path = self.data_dir / f"{table}.csv"
            gz_path = self.data_dir / f"{table}.csv.gz"
            availability[table] = file_path.exists() or gz_path.exists()
        return availability
    
    def _load_table(self, table_name: str) -> pd.DataFrame:
        """Load a single table from the eICU database."""
        csv_path = self.data_dir / f"{table_name}.csv"
        gz_path = self.data_dir / f"{table_name}.csv.gz"
        
        if gz_path.exists():
            logger.info(f"Loading {table_name} from {gz_path}")
            return pd.read_csv(gz_path, compression="gzip")
        elif csv_path.exists():
            logger.info(f"Loading {table_name} from {csv_path}")
            return pd.read_csv(csv_path)
        else:
            raise FileNotFoundError(
                f"Table {table_name} not found. "
                f"Expected at {csv_path} or {gz_path}"
            )
    
    def _extract_vital_statistics(
        self, 
        vitals_df: pd.DataFrame,
        patient_ids: List[int]
    ) -> pd.DataFrame:
        """
        Extract summary statistics for vital signs.
        
        Args:
            vitals_df: Raw vital signs dataframe
            patient_ids: List of patient IDs to include
            
        Returns:
            DataFrame with vital sign statistics per patient
        """
        vital_features = [
            "heartrate",
            "systemicsystolic",
            "systemicdiastolic",
            "temperature",
            "respiratoryrate",
            "sao2",
        ]
        
        # Filter to relevant patients
        vitals_df = vitals_df[
            vitals_df["patientunitstayid"].isin(patient_ids)
        ]
        
        # Calculate statistics
        stats = []
        for feature in vital_features:
            if feature in vitals_df.columns:
                grouped = vitals_df.groupby("patientunitstayid")[feature]
                stat_df = pd.DataFrame({
                    f"{feature}_mean": grouped.mean(),
                    f"{feature}_min": grouped.min(),
                    f"{feature}_max": grouped.max(),
                    f"{feature}_std": grouped.std(),
                })
                stats.append(stat_df)
        
        if stats:
            return pd.concat(stats, axis=1).reset_index()
        return pd.DataFrame()
    
    def _extract_lab_statistics(
        self,
        lab_df: pd.DataFrame,
        patient_ids: List[int]
    ) -> pd.DataFrame:
        """
        Extract summary statistics for laboratory values.
        
        Args:
            lab_df: Raw laboratory values dataframe
            patient_ids: List of patient IDs to include
            
        Returns:
            DataFrame with lab statistics per patient
        """
        # Common lab tests
        lab_tests = [
            "glucose", "BUN", "creatinine", "sodium", "potassium",
            "chloride", "bicarbonate", "WBC", "Hgb", "Hct",
            "platelets", "bilirubin", "albumin", "lactate",
        ]
        
        lab_df = lab_df[lab_df["patientunitstayid"].isin(patient_ids)]
        
        # Pivot lab values
        if "labname" in lab_df.columns and "labresult" in lab_df.columns:
            lab_df = lab_df[lab_df["labname"].isin(lab_tests)]
            
            stats = lab_df.groupby(
                ["patientunitstayid", "labname"]
            )["labresult"].agg(["mean", "min", "max"]).reset_index()
            
            # Pivot to wide format
            pivoted = stats.pivot(
                index="patientunitstayid",
                columns="labname",
                values="mean"
            )
            pivoted.columns = [f"{col}_mean" for col in pivoted.columns]
            return pivoted.reset_index()
        
        return pd.DataFrame()
    
    def load(
        self,
        n_samples: Optional[int] = None,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """
        Load and merge eICU data tables into a single DataFrame.
        
        Args:
            n_samples: Number of samples to load (None for all)
            random_state: Random state for sampling
            
        Returns:
            Merged DataFrame with all features
        """
        # Check cache first
        cache_file = self.cache_dir / "eicu_processed.parquet"
        if self.use_cache and cache_file.exists():
            logger.info(f"Loading cached data from {cache_file}")
            df = pd.read_parquet(cache_file)
            if n_samples:
                df = df.sample(n=min(n_samples, len(df)), random_state=random_state)
            return df
        
        # Check data availability
        availability = self._check_data_availability()
        missing = [t for t, available in availability.items() if not available]
        
        if missing:
            raise FileNotFoundError(
                f"Missing required tables: {missing}. "
                "Please download the eICU dataset from PhysioNet. "
                "See docs/DATA_ACCESS.md for instructions."
            )
        
        # Load tables
        logger.info("Loading eICU tables...")
        patient_df = self._load_table("patient")
        apache_df = self._load_table("apachePatientResult")
        
        # Merge patient and APACHE data
        df = patient_df.merge(
            apache_df,
            on="patientunitstayid",
            how="inner"
        )
        
        # Get patient IDs for filtering other tables
        patient_ids = df["patientunitstayid"].unique().tolist()
        
        # Load and merge vitals
        try:
            vitals_df = self._load_table("vitalPeriodic")
            vital_stats = self._extract_vital_statistics(vitals_df, patient_ids)
            if not vital_stats.empty:
                df = df.merge(vital_stats, on="patientunitstayid", how="left")
        except FileNotFoundError:
            logger.warning("Vital signs table not found, skipping...")
        
        # Load and merge labs
        try:
            lab_df = self._load_table("lab")
            lab_stats = self._extract_lab_statistics(lab_df, patient_ids)
            if not lab_stats.empty:
                df = df.merge(lab_stats, on="patientunitstayid", how="left")
        except FileNotFoundError:
            logger.warning("Laboratory table not found, skipping...")
        
        # Save to cache
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_file)
            logger.info(f"Cached processed data to {cache_file}")
        
        if n_samples:
            df = df.sample(n=min(n_samples, len(df)), random_state=random_state)
        
        logger.info(f"Loaded {len(df)} samples with {len(df.columns)} features")
        return df
    
    def get_demo_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Generate demo data for testing when real data is not available.
        
        Args:
            n_samples: Number of synthetic samples to generate
            
        Returns:
            DataFrame with realistic-looking demo data
        """
        logger.warning("Generating demo data - NOT for final analysis!")
        
        np.random.seed(42)
        
        data = {
            "patientunitstayid": range(1, n_samples + 1),
            "age": np.clip(np.random.normal(62, 15, n_samples), 18, 90).astype(int),
            "gender": np.random.choice(["Male", "Female"], n_samples, p=[0.55, 0.45]),
            "ethnicity": np.random.choice(
                ["Caucasian", "African American", "Hispanic", "Asian", "Other"],
                n_samples,
                p=[0.70, 0.15, 0.08, 0.04, 0.03]
            ),
            "admissionweight": np.clip(np.random.normal(82, 20, n_samples), 40, 200),
            "admissionheight": np.clip(np.random.normal(170, 12, n_samples), 140, 200),
            "heartrate_mean": np.clip(np.random.normal(82, 18, n_samples), 40, 160),
            "systemicsystolic_mean": np.clip(np.random.normal(125, 22, n_samples), 70, 200),
            "systemicdiastolic_mean": np.clip(np.random.normal(70, 12, n_samples), 40, 120),
            "respiratoryrate_mean": np.clip(np.random.normal(18, 4, n_samples), 8, 40),
            "temperature_mean": np.clip(np.random.normal(37.0, 0.8, n_samples), 35, 40),
            "sao2_mean": np.clip(np.random.normal(96, 4, n_samples), 70, 100),
            "glucose_mean": np.clip(np.random.normal(140, 50, n_samples), 50, 400),
            "creatinine_mean": np.clip(np.random.exponential(1.2, n_samples), 0.3, 15),
            "BUN_mean": np.clip(np.random.normal(25, 15, n_samples), 5, 100),
            "WBC_mean": np.clip(np.random.normal(11, 5, n_samples), 1, 40),
            "Hgb_mean": np.clip(np.random.normal(11, 2, n_samples), 5, 18),
            "platelets_mean": np.clip(np.random.normal(220, 80, n_samples), 20, 500),
            "apachescore": np.clip(np.random.normal(55, 25, n_samples), 0, 150).astype(int),
        }
        
        df = pd.DataFrame(data)
        
        # Generate mortality with realistic rate (~8.67%)
        # Higher for elderly and high APACHE scores
        mortality_prob = 0.05 + 0.03 * (df["age"] > 70) + 0.05 * (df["apachescore"] > 80)
        df["actualhospitalmortality"] = (
            np.random.random(n_samples) < mortality_prob
        ).astype(int)
        
        logger.info(f"Generated demo data: {len(df)} samples, "
                   f"mortality rate: {df['actualhospitalmortality'].mean():.2%}")
        
        return df


class MIMICDataLoader(BaseDataLoader):
    """
    Loader for the MIMIC-III/MIMIC-IV database.
    
    Alternative dataset if eICU is not available.
    """
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        version: str = "mimic-iv",
        use_cache: bool = True,
    ):
        """
        Initialize the MIMIC data loader.
        
        Args:
            data_dir: Path to the MIMIC data directory
            version: MIMIC version ("mimic-iii" or "mimic-iv")
            use_cache: Whether to use cached processed data
        """
        super().__init__(data_dir)
        self.version = version
        self.use_cache = use_cache
    
    def load(self, n_samples: Optional[int] = None) -> pd.DataFrame:
        """Load MIMIC data. Implementation similar to eICU."""
        # TODO: Implement MIMIC loading
        raise NotImplementedError(
            "MIMIC loader not yet implemented. "
            "Please use eICU dataset or demo data."
        )


def load_dataset(
    dataset: str = "eicu",
    data_dir: Optional[Union[str, Path]] = None,
    **kwargs
) -> pd.DataFrame:
    """
    Convenience function to load a dataset.
    
    Args:
        dataset: Dataset name ("eicu" or "mimic")
        data_dir: Path to data directory
        **kwargs: Additional arguments passed to the loader
        
    Returns:
        Loaded DataFrame
    """
    from src import RAW_DATA_DIR
    
    if data_dir is None:
        data_dir = RAW_DATA_DIR / dataset
    
    if dataset == "eicu":
        loader = EICUDataLoader(data_dir, **kwargs)
    elif dataset in ["mimic", "mimic-iii", "mimic-iv"]:
        loader = MIMICDataLoader(data_dir, **kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    return loader.load()

