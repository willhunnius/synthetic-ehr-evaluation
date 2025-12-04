"""
Schema-Constrained Generator

Generation with explicit rules and constraints for each feature.
"""

from typing import Dict, List, Optional, Union
from pathlib import Path

import pandas as pd
import numpy as np
from loguru import logger

from .base_generator import BaseGenerator


class SchemaConstrainedGenerator(BaseGenerator):
    """
    Schema-constrained synthetic data generator.
    
    Strategy: Provide explicit rules, ranges, and constraints for each
    feature. This helps maintain realistic value ranges but may still
    miss complex inter-feature correlations.
    """
    
    def _get_default_prompt_template(self) -> str:
        """Return the default schema-constrained prompt template."""
        return """You are a medical data generator specializing in ICU patient records. Generate synthetic patient records following these exact specifications:

## Feature Definitions and Constraints

{feature_schema}

## Clinical Relationships (Must Follow)

1. Age-Mortality Relationship:
   - Patients age > 75 have ~15% higher mortality risk
   - Pediatric patients (if any) have different vital sign ranges

2. Vital Sign Correlations:
   - Elevated heart rate (>100) often correlates with elevated respiratory rate (>20)
   - Low blood pressure (<90 systolic) correlates with higher mortality

3. Laboratory Value Patterns:
   - Elevated creatinine and BUN indicate renal dysfunction (typically correlated)
   - Elevated bilirubin and abnormal liver enzymes occur together
   - Low hemoglobin correlates with elevated heart rate (compensation)

4. Severity Score Correlations:
   - APACHE scores correlate with laboratory abnormalities
   - Higher APACHE scores correlate with higher mortality

## Output Format

Generate {n_samples} patient records as a JSON array. Each record must:
- Contain all specified features
- Follow the value ranges exactly
- Maintain clinical plausibility
- Respect inter-feature correlations

Example output format:
```json
[
  {{"age": 65, "gender": "Male", "heartrate_mean": 82, ...}},
  {{"age": 45, "gender": "Female", "heartrate_mean": 76, ...}}
]
```

Generate the records now:"""
    
    def _format_feature_schema(self, features: List[str]) -> str:
        """Format feature schema for the prompt."""
        if not self._feature_schema:
            return "No schema provided - use realistic medical values."
        
        lines = []
        for feature in features:
            if feature in self._feature_schema:
                schema = self._feature_schema[feature]
                
                if schema.get("type") == "float":
                    lines.append(
                        f"- {feature}: float, range [{schema.get('min', 'N/A')}, "
                        f"{schema.get('max', 'N/A')}], mean ~{schema.get('mean', 'N/A'):.1f}"
                    )
                elif schema.get("type") == "integer":
                    lines.append(
                        f"- {feature}: integer, range [{schema.get('min', 'N/A')}, "
                        f"{schema.get('max', 'N/A')}], mean ~{schema.get('mean', 'N/A'):.0f}"
                    )
                elif schema.get("type") == "categorical":
                    cats = schema.get("categories", [])
                    lines.append(f"- {feature}: categorical, values {cats}")
            else:
                lines.append(f"- {feature}: (use realistic medical values)")
        
        return "\n".join(lines)
    
    def generate(
        self,
        n_samples: int,
        features: List[str],
        batch_size: int = 50,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Generate synthetic data using schema-constrained prompting.
        
        Args:
            n_samples: Number of samples to generate
            features: List of feature names
            batch_size: Number of samples per API call
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with synthetic data
        """
        logger.info(f"Generating {n_samples} samples using Schema-Constrained strategy")
        
        feature_schema_str = self._format_feature_schema(features)
        
        all_records = []
        n_batches = (n_samples + batch_size - 1) // batch_size
        
        for batch_idx in range(n_batches):
            current_batch_size = min(batch_size, n_samples - len(all_records))
            
            # Format prompt
            prompt = self.prompt_template.format(
                feature_schema=feature_schema_str,
                n_samples=current_batch_size,
            )
            
            # Generate
            try:
                response = self.llm_client.generate(
                    prompt,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
                
                records = self._parse_llm_response(response, features)
                validated = self._validate_records(records, features)
                all_records.extend(validated)
                
                logger.info(f"Batch {batch_idx + 1}/{n_batches}: Generated {len(validated)} records")
                
            except Exception as e:
                logger.error(f"Batch {batch_idx + 1} failed: {e}")
                continue
        
        df = self._records_to_dataframe(all_records, features)
        logger.info(f"Total generated: {len(df)} records")
        
        return df

