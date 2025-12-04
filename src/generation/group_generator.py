"""
Group-Based Generator

Generation conditioned on demographic groups for better distribution matching.
This is the PRIMARY strategy from the paper and our proposal.
"""

from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import pandas as pd
import numpy as np
from loguru import logger

from .base_generator import BaseGenerator


class GroupBasedGenerator(BaseGenerator):
    """
    Group-based synthetic data generator.
    
    Strategy: Condition generation on demographic groups:
    
    P(x | G = g)
    
    where G is a demographic grouping (e.g., gender × age_group).
    
    This is the PRIMARY strategy that showed best results in the paper,
    particularly for maintaining fairness across demographic groups.
    """
    
    def _get_default_prompt_template(self) -> str:
        """Return the default group-based prompt template."""
        return """You are a medical data generator specializing in ICU patient records. Generate synthetic patient records for a specific demographic group.

## Demographic Group
{group_description}

## Group Statistics (from real data)
{group_statistics}

## Feature Definitions
{feature_definitions}

## Clinical Considerations for This Group

{clinical_considerations}

## Requirements

1. **Distribution Matching**: Generated values should match the provided group statistics
2. **Clinical Plausibility**: All records must represent realistic ICU patients
3. **Inter-feature Correlations**: Maintain realistic relationships between features
4. **Mortality Rate**: Target mortality rate for this group is {mortality_rate}%

## Output Format

Generate {n_samples} patient records as a JSON array.

Each record must include these features:
{required_features}

Example format:
```json
[
  {example_record}
]
```

## Important Notes
- Do NOT include patients from other demographic groups
- Ensure variety in the generated records (avoid duplicates)
- All values must be within realistic clinical ranges
- Preserve the correlation structure typical of this demographic

Generate {n_samples} patient records for the {group_name} group now:"""
    
    def _calculate_group_stats(
        self,
        df: pd.DataFrame,
        group_cols: List[str],
    ) -> Dict[str, pd.DataFrame]:
        """Calculate statistics for each demographic group."""
        stats = {}
        
        for name, group_df in df.groupby(group_cols):
            if isinstance(name, tuple):
                group_name = "_".join(str(x) for x in name)
            else:
                group_name = str(name)
            
            numerical_cols = group_df.select_dtypes(include=[np.number]).columns
            stats[group_name] = {
                "count": len(group_df),
                "statistics": group_df[numerical_cols].describe().to_dict(),
                "mortality_rate": group_df["actualhospitalmortality"].mean() * 100
                    if "actualhospitalmortality" in group_df.columns else 0,
            }
        
        return stats
    
    def _format_group_description(
        self,
        group_name: str,
        group_values: Dict,
    ) -> str:
        """Format the group description for the prompt."""
        parts = group_name.split("_")
        
        descriptions = []
        for part in parts:
            if part in ["Male", "Female"]:
                descriptions.append(f"Gender: {part}")
            elif "-" in part:  # Age range like "60-75"
                descriptions.append(f"Age Group: {part} years")
            else:
                descriptions.append(part)
        
        return "\n".join([f"- {d}" for d in descriptions])
    
    def _format_group_statistics(self, stats: Dict) -> str:
        """Format group statistics for the prompt."""
        lines = [f"Sample Size: {stats['count']} patients"]
        lines.append(f"Mortality Rate: {stats['mortality_rate']:.1f}%")
        
        if "statistics" in stats:
            lines.append("\nFeature Statistics:")
            for feature, feature_stats in stats["statistics"].items():
                if isinstance(feature_stats, dict) and "mean" in feature_stats:
                    lines.append(
                        f"  - {feature}: mean={feature_stats['mean']:.2f}, "
                        f"std={feature_stats.get('std', 0):.2f}, "
                        f"range=[{feature_stats.get('min', 'N/A'):.2f}, "
                        f"{feature_stats.get('max', 'N/A'):.2f}]"
                    )
        
        return "\n".join(lines)
    
    def _get_clinical_considerations(self, group_name: str) -> str:
        """Get clinical considerations for a demographic group."""
        considerations = []
        
        group_lower = group_name.lower()
        
        if "male" in group_lower:
            considerations.append("- Males typically have higher creatinine levels")
            considerations.append("- Higher rates of cardiovascular disease")
        elif "female" in group_lower:
            considerations.append("- Females may have lower hemoglobin baselines")
            considerations.append("- Different normal ranges for some lab values")
        
        if "75" in group_name or "80" in group_name or "85" in group_name:
            considerations.append("- Elderly patients: higher baseline mortality")
            considerations.append("- More comorbidities expected")
            considerations.append("- Lower physiological reserve")
        elif "18-40" in group_name or "young" in group_lower:
            considerations.append("- Younger patients: typically better outcomes")
            considerations.append("- Fewer comorbidities")
            considerations.append("- Higher physiological reserve")
        
        if not considerations:
            considerations.append("- Consider typical ICU patient characteristics")
        
        return "\n".join(considerations)
    
    def _create_example_record(self, features: List[str], stats: Dict) -> str:
        """Create an example record based on group statistics."""
        example = {}
        
        if "statistics" in stats:
            for feature in features:
                if feature in stats["statistics"]:
                    feat_stats = stats["statistics"][feature]
                    if isinstance(feat_stats, dict) and "mean" in feat_stats:
                        example[feature] = round(feat_stats["mean"], 2)
                    else:
                        example[feature] = "value"
                else:
                    example[feature] = "value"
        else:
            example = {f: "value" for f in features}
        
        import json
        return json.dumps(example, indent=2)
    
    def generate(
        self,
        n_samples: int,
        features: List[str],
        real_data: pd.DataFrame,
        grouping_cols: List[str] = None,
        samples_per_group: Optional[Dict[str, int]] = None,
        batch_size: int = 50,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Generate synthetic data using group-based conditioning.
        
        Args:
            n_samples: Total number of samples to generate
            features: List of feature names
            real_data: Real data for computing group statistics
            grouping_cols: Columns to group by (default: ["gender"])
            samples_per_group: Dict mapping group names to sample counts
            batch_size: Number of samples per API call
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with synthetic data
        """
        logger.info(f"Generating {n_samples} samples using Group-Based strategy")
        
        if grouping_cols is None:
            grouping_cols = ["gender"]
        
        # Filter to available grouping columns
        grouping_cols = [c for c in grouping_cols if c in real_data.columns]
        
        if not grouping_cols:
            logger.warning("No valid grouping columns found, using ungrouped generation")
            grouping_cols = []
        
        # Calculate group statistics
        if grouping_cols:
            group_stats = self._calculate_group_stats(real_data, grouping_cols)
        else:
            group_stats = {"all": {
                "count": len(real_data),
                "statistics": real_data.select_dtypes(include=[np.number]).describe().to_dict(),
                "mortality_rate": real_data["actualhospitalmortality"].mean() * 100
                    if "actualhospitalmortality" in real_data.columns else 0,
            }}
        
        # Determine samples per group
        if samples_per_group is None:
            # Proportional to group sizes
            total_real = sum(s["count"] for s in group_stats.values())
            samples_per_group = {
                group: max(1, int(n_samples * stats["count"] / total_real))
                for group, stats in group_stats.items()
            }
        
        logger.info(f"Groups: {list(samples_per_group.keys())}")
        logger.info(f"Samples per group: {samples_per_group}")
        
        all_records = []
        
        for group_name, n_group_samples in samples_per_group.items():
            if n_group_samples == 0:
                continue
            
            stats = group_stats.get(group_name, {})
            
            logger.info(f"Generating {n_group_samples} samples for group: {group_name}")
            
            # Generate in batches
            n_batches = (n_group_samples + batch_size - 1) // batch_size
            group_records = []
            
            for batch_idx in range(n_batches):
                current_batch_size = min(batch_size, n_group_samples - len(group_records))
                
                prompt = self.prompt_template.format(
                    group_description=self._format_group_description(group_name, {}),
                    group_statistics=self._format_group_statistics(stats),
                    feature_definitions=self._format_feature_definitions(features),
                    clinical_considerations=self._get_clinical_considerations(group_name),
                    mortality_rate=stats.get("mortality_rate", 10),
                    n_samples=current_batch_size,
                    required_features=", ".join(features),
                    example_record=self._create_example_record(features, stats),
                    group_name=group_name,
                )
                
                try:
                    response = self.llm_client.generate(
                        prompt,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                    )
                    
                    records = self._parse_llm_response(response, features)
                    validated = self._validate_records(records, features)
                    
                    # Add group identifier
                    for record in validated:
                        record["_group"] = group_name
                    
                    group_records.extend(validated)
                    
                    logger.info(f"  Batch {batch_idx + 1}/{n_batches}: {len(validated)} records")
                    
                except Exception as e:
                    logger.error(f"  Batch {batch_idx + 1} failed: {e}")
                    continue
            
            all_records.extend(group_records)
        
        df = self._records_to_dataframe(all_records, features + ["_group"])
        logger.info(f"Total generated: {len(df)} records across {len(samples_per_group)} groups")
        
        return df
    
    def _format_feature_definitions(self, features: List[str]) -> str:
        """Format feature definitions for the prompt."""
        definitions = {
            "age": "Patient age in years (integer, 18-100)",
            "gender": "Patient gender (Male/Female)",
            "ethnicity": "Patient ethnicity/race",
            "heart_rate_mean": "Mean heart rate in bpm (40-180)",
            "sbp_mean": "Mean systolic blood pressure in mmHg (70-200)",
            "dbp_mean": "Mean diastolic blood pressure in mmHg (40-120)",
            "respiratory_rate_mean": "Mean respiratory rate (8-40 breaths/min)",
            "temperature_mean": "Mean body temperature in Celsius (35-40)",
            "spo2_mean": "Mean oxygen saturation (70-100%)",
            "glucose_mean": "Mean blood glucose in mg/dL (50-500)",
            "creatinine_mean": "Mean serum creatinine in mg/dL (0.3-15)",
            "bun_mean": "Mean blood urea nitrogen in mg/dL (5-100)",
            "wbc_mean": "Mean white blood cell count in K/uL (1-40)",
            "hemoglobin_mean": "Mean hemoglobin in g/dL (5-18)",
            "platelets_mean": "Mean platelet count in K/uL (20-500)",
            "actualhospitalmortality": "Hospital mortality (0=survived, 1=died)",
        }
        
        lines = []
        for feature in features:
            desc = definitions.get(feature, f"{feature} (use realistic values)")
            lines.append(f"- {feature}: {desc}")
        
        return "\n".join(lines)

