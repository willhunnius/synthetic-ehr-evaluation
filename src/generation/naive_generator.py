"""
Naive Generator

Simple prompting strategy with a single example.
"""

from typing import Dict, List, Optional, Union
from pathlib import Path

import pandas as pd
from loguru import logger

from .base_generator import BaseGenerator


class NaiveGenerator(BaseGenerator):
    """
    Naive synthetic data generator.
    
    Strategy: Provide a single example record and ask LLM to generate
    similar records. This is the simplest approach but often produces
    poor distribution matching.
    """
    
    def _get_default_prompt_template(self) -> str:
        """Return the default naive prompt template."""
        return """You are a medical data generator specializing in ICU patient records.

Below is an example of a real ICU patient record:

{example_record}

Generate {n_samples} new synthetic patient records in the same format. Each record should be realistic and clinically plausible.

Requirements:
- Maintain realistic value ranges for all features
- Each record should represent a unique, plausible patient
- Output format: JSON array of records

Generate the records now:"""
    
    def generate(
        self,
        n_samples: int,
        features: List[str],
        example_df: Optional[pd.DataFrame] = None,
        batch_size: int = 50,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Generate synthetic data using naive prompting.
        
        Args:
            n_samples: Number of samples to generate
            features: List of feature names
            example_df: DataFrame to sample examples from
            batch_size: Number of samples per API call
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with synthetic data
        """
        if example_df is None:
            raise ValueError("example_df required for naive generation")
        
        logger.info(f"Generating {n_samples} samples using Naive strategy")
        
        all_records = []
        n_batches = (n_samples + batch_size - 1) // batch_size
        
        for batch_idx in range(n_batches):
            current_batch_size = min(batch_size, n_samples - len(all_records))
            
            # Get a random example
            example = example_df.sample(n=1).iloc[0].to_dict()
            example_str = "\n".join([f"{k}: {v}" for k, v in example.items()])
            
            # Format prompt
            prompt = self.prompt_template.format(
                example_record=example_str,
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

