"""
Conditional Generator

Sequential generation conditioning each feature on previously generated values.
"""

from typing import Dict, List, Optional, Union
from pathlib import Path

import pandas as pd
import numpy as np
from loguru import logger
from tqdm import tqdm

from .base_generator import BaseGenerator


class ConditionalGenerator(BaseGenerator):
    """
    Conditional synthetic data generator.
    
    Strategy: Generate features sequentially, conditioning each feature
    on all previously generated values:
    
    P(x) = Π P(xᵢ | x₁, x₂, ..., xᵢ₋₁)
    
    This captures inter-feature dependencies but is slow (N API calls
    per record) and prone to error propagation.
    """
    
    def _get_default_prompt_template(self) -> str:
        """Return the default conditional prompt template."""
        return """You are a medical data generator creating ICU patient records through sequential generation.

## Task
Generate the next feature value for a patient, conditioning on all previously generated values.

## Previously Generated Values
{previous_values}

## Feature to Generate
Feature: {current_feature}
Type: {feature_type}
Valid Range: {feature_range}
Description: {feature_description}

## Clinical Context
Consider these clinical relationships when generating the value:
{clinical_context}

## Instructions
Based on the previously generated values and clinical knowledge, generate a realistic value for {current_feature}.

Requirements:
1. The value must be within the valid range
2. It must be clinically consistent with previous values
3. Consider age, gender, and other demographics when applicable
4. Account for typical ICU patient presentations

Respond with ONLY the value (no explanation):"""
    
    def _get_feature_info(self, feature: str) -> Dict:
        """Get type, range, and description for a feature."""
        if self._feature_schema and feature in self._feature_schema:
            schema = self._feature_schema[feature]
            return {
                "type": schema.get("type", "unknown"),
                "range": f"[{schema.get('min', 'N/A')}, {schema.get('max', 'N/A')}]",
                "description": self._get_feature_description(feature),
            }
        return {
            "type": "unknown",
            "range": "use realistic values",
            "description": feature,
        }
    
    def _get_feature_description(self, feature: str) -> str:
        """Get clinical description for a feature."""
        descriptions = {
            "age": "Patient age in years",
            "gender": "Patient gender (Male/Female)",
            "heart_rate_mean": "Mean heart rate during ICU stay (bpm)",
            "sbp_mean": "Mean systolic blood pressure (mmHg)",
            "dbp_mean": "Mean diastolic blood pressure (mmHg)",
            "respiratory_rate_mean": "Mean respiratory rate (breaths/min)",
            "temperature_mean": "Mean body temperature",
            "spo2_mean": "Mean oxygen saturation (%)",
            "glucose_mean": "Mean blood glucose (mg/dL)",
            "creatinine_mean": "Mean serum creatinine (mg/dL)",
            "bun_mean": "Mean blood urea nitrogen (mg/dL)",
            "wbc_mean": "Mean white blood cell count (K/uL)",
            "hemoglobin_mean": "Mean hemoglobin (g/dL)",
            "platelets_mean": "Mean platelet count (K/uL)",
            "actualhospitalmortality": "Hospital mortality outcome (0=survived, 1=died)",
        }
        return descriptions.get(feature, feature)
    
    def _get_clinical_context(self, previous: Dict, current_feature: str) -> str:
        """Get relevant clinical context based on previous values."""
        context_lines = []
        
        if "age" in previous:
            age = previous["age"]
            if age > 75:
                context_lines.append("- Elderly patient: higher baseline mortality risk")
            elif age < 40:
                context_lines.append("- Younger patient: typically more physiological reserve")
        
        if "heart_rate_mean" in previous and previous["heart_rate_mean"] > 100:
            context_lines.append("- Tachycardia present: may indicate stress, infection, or compensation")
        
        if "sbp_mean" in previous and previous["sbp_mean"] < 90:
            context_lines.append("- Hypotension present: suggests hemodynamic instability")
        
        if "creatinine_mean" in previous and previous["creatinine_mean"] > 2.0:
            context_lines.append("- Elevated creatinine: indicates renal dysfunction")
        
        if not context_lines:
            context_lines.append("- Consider typical ICU patient values")
        
        return "\n".join(context_lines)
    
    def _generate_single_value(
        self,
        previous_values: Dict,
        current_feature: str,
    ) -> Union[str, float, int]:
        """Generate a single feature value."""
        feature_info = self._get_feature_info(current_feature)
        
        prev_str = "\n".join([f"- {k}: {v}" for k, v in previous_values.items()])
        if not prev_str:
            prev_str = "(This is the first feature)"
        
        prompt = self.prompt_template.format(
            previous_values=prev_str,
            current_feature=current_feature,
            feature_type=feature_info["type"],
            feature_range=feature_info["range"],
            feature_description=feature_info["description"],
            clinical_context=self._get_clinical_context(previous_values, current_feature),
        )
        
        response = self.llm_client.generate(
            prompt,
            max_tokens=50,
            temperature=self.temperature,
        )
        
        # Parse the single value
        value = response.strip()
        
        # Try to convert to appropriate type
        if feature_info["type"] == "float":
            try:
                return float(value)
            except ValueError:
                return 0.0
        elif feature_info["type"] == "integer":
            try:
                return int(float(value))
            except ValueError:
                return 0
        else:
            return value
    
    def generate(
        self,
        n_samples: int,
        features: List[str],
        feature_order: Optional[List[str]] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Generate synthetic data using conditional sequential generation.
        
        Args:
            n_samples: Number of samples to generate
            features: List of feature names
            feature_order: Order to generate features (default: as provided)
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with synthetic data
        """
        logger.info(f"Generating {n_samples} samples using Conditional strategy")
        logger.warning("This strategy requires N×M API calls (N samples × M features)")
        
        if feature_order is None:
            # Default order: demographics first, then vitals, labs, outcome last
            feature_order = features.copy()
            # Move mortality to end if present
            if "actualhospitalmortality" in feature_order:
                feature_order.remove("actualhospitalmortality")
                feature_order.append("actualhospitalmortality")
        
        all_records = []
        
        for sample_idx in tqdm(range(n_samples), desc="Generating samples"):
            record = {}
            
            for feature in feature_order:
                try:
                    value = self._generate_single_value(record, feature)
                    record[feature] = value
                except Exception as e:
                    logger.warning(f"Failed to generate {feature}: {e}")
                    record[feature] = None
            
            all_records.append(record)
        
        df = self._records_to_dataframe(all_records, features)
        logger.info(f"Total generated: {len(df)} records")
        
        return df

