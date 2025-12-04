"""
Base Generator Class

Abstract base class for all synthetic data generators.
"""

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.llm_client import LLMClient, get_llm_client


class BaseGenerator(ABC):
    """
    Abstract base class for synthetic EHR generators.
    
    All generation strategies inherit from this class.
    """
    
    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        provider: str = "openai",
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        prompt_template_path: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize the generator.
        
        Args:
            llm_client: Pre-configured LLM client (optional)
            provider: LLM provider if client not provided
            model: Model name if client not provided
            temperature: Sampling temperature
            max_tokens: Maximum tokens per generation
            prompt_template_path: Path to prompt template file
        """
        if llm_client is not None:
            self.llm_client = llm_client
        else:
            self.llm_client = get_llm_client(provider=provider, model=model)
        
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompt_template = self._load_prompt_template(prompt_template_path)
        
        # Feature metadata (set during generation)
        self._feature_schema: Optional[Dict[str, Dict]] = None
        self._feature_stats: Optional[Dict[str, Dict]] = None
    
    def _load_prompt_template(
        self,
        template_path: Optional[Union[str, Path]],
    ) -> str:
        """Load prompt template from file or return default."""
        if template_path and Path(template_path).exists():
            with open(template_path, "r") as f:
                return f.read()
        return self._get_default_prompt_template()
    
    @abstractmethod
    def _get_default_prompt_template(self) -> str:
        """Return the default prompt template. Override in subclasses."""
        pass
    
    def set_feature_schema(self, schema: Dict[str, Dict]) -> None:
        """
        Set the feature schema for generation.
        
        Args:
            schema: Dictionary mapping feature names to their metadata
        """
        self._feature_schema = schema
    
    def set_feature_stats(self, stats: Dict[str, Dict]) -> None:
        """
        Set feature statistics from real data.
        
        Args:
            stats: Dictionary of feature statistics
        """
        self._feature_stats = stats
    
    @abstractmethod
    def generate(
        self,
        n_samples: int,
        features: List[str],
        **kwargs,
    ) -> pd.DataFrame:
        """
        Generate synthetic data.
        
        Args:
            n_samples: Number of samples to generate
            features: List of feature names to generate
            **kwargs: Additional generation parameters
            
        Returns:
            DataFrame with synthetic data
        """
        pass
    
    def _parse_llm_response(
        self,
        response: str,
        features: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Parse LLM response into structured records.
        
        Args:
            response: Raw LLM response text
            features: Expected feature names
            
        Returns:
            List of record dictionaries
        """
        try:
            # Try direct JSON parsing
            data = json.loads(response)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                # Handle {"records": [...]} format
                for key in ["records", "data", "patients", "samples"]:
                    if key in data:
                        return data[key]
                return [data]
        except json.JSONDecodeError:
            pass
        
        # Try to extract JSON from text
        import re
        
        # Look for JSON array
        json_match = re.search(r'\[[\s\S]*\]', response)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        # Look for JSON objects
        json_objects = re.findall(r'\{[^{}]*\}', response)
        if json_objects:
            records = []
            for obj_str in json_objects:
                try:
                    records.append(json.loads(obj_str))
                except json.JSONDecodeError:
                    continue
            if records:
                return records
        
        logger.warning(f"Could not parse response: {response[:200]}...")
        return []
    
    def _validate_records(
        self,
        records: List[Dict[str, Any]],
        features: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Validate and clean generated records.
        
        Args:
            records: List of generated records
            features: Expected feature names
            
        Returns:
            List of validated records
        """
        validated = []
        
        for record in records:
            # Check if record has required features
            if not isinstance(record, dict):
                continue
            
            # Clean and validate each feature
            clean_record = {}
            for feature in features:
                if feature in record:
                    value = record[feature]
                    
                    # Type validation based on schema
                    if self._feature_schema and feature in self._feature_schema:
                        schema = self._feature_schema[feature]
                        
                        if schema.get("type") == "float":
                            try:
                                value = float(value)
                                # Clip to range
                                if "min" in schema:
                                    value = max(value, schema["min"])
                                if "max" in schema:
                                    value = min(value, schema["max"])
                            except (ValueError, TypeError):
                                value = schema.get("mean", 0.0)
                        
                        elif schema.get("type") == "integer":
                            try:
                                value = int(float(value))
                                if "min" in schema:
                                    value = max(value, schema["min"])
                                if "max" in schema:
                                    value = min(value, schema["max"])
                            except (ValueError, TypeError):
                                value = int(schema.get("mean", 0))
                        
                        elif schema.get("type") == "categorical":
                            if value not in schema.get("categories", []):
                                # Use most common category
                                dist = schema.get("distribution", {})
                                if dist:
                                    value = max(dist, key=dist.get)
                    
                    clean_record[feature] = value
                else:
                    # Use default value
                    if self._feature_schema and feature in self._feature_schema:
                        schema = self._feature_schema[feature]
                        if schema.get("type") == "float":
                            clean_record[feature] = schema.get("mean", 0.0)
                        elif schema.get("type") == "integer":
                            clean_record[feature] = int(schema.get("mean", 0))
                        else:
                            dist = schema.get("distribution", {})
                            clean_record[feature] = max(dist, key=dist.get) if dist else None
                    else:
                        clean_record[feature] = None
            
            validated.append(clean_record)
        
        return validated
    
    def _records_to_dataframe(
        self,
        records: List[Dict[str, Any]],
        features: List[str],
    ) -> pd.DataFrame:
        """
        Convert records to DataFrame with proper types.
        
        Args:
            records: List of record dictionaries
            features: Feature names
            
        Returns:
            DataFrame with proper types
        """
        df = pd.DataFrame(records)
        
        # Ensure all features are present
        for feature in features:
            if feature not in df.columns:
                df[feature] = None
        
        # Reorder columns
        df = df[features]
        
        # Set proper dtypes based on schema
        if self._feature_schema:
            for feature, schema in self._feature_schema.items():
                if feature in df.columns:
                    if schema.get("type") == "float":
                        df[feature] = pd.to_numeric(df[feature], errors="coerce")
                    elif schema.get("type") == "integer":
                        df[feature] = pd.to_numeric(df[feature], errors="coerce").astype("Int64")
        
        return df
    
    def save_synthetic_data(
        self,
        df: pd.DataFrame,
        output_path: Union[str, Path],
        format: str = "csv",
    ) -> None:
        """
        Save generated synthetic data.
        
        Args:
            df: Synthetic DataFrame
            output_path: Path to save file
            format: Output format ("csv" or "parquet")
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "csv":
            df.to_csv(output_path, index=False)
        elif format == "parquet":
            df.to_parquet(output_path, index=False)
        else:
            raise ValueError(f"Unknown format: {format}")
        
        logger.info(f"Saved {len(df)} synthetic records to {output_path}")

