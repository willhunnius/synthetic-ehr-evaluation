"""
LLM Client Module

Wrapper for various LLM APIs with retry logic and rate limiting.
"""

import json
import os
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

from dotenv import load_dotenv
from loguru import logger
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

# Load environment variables
load_dotenv()


class LLMClient(ABC):
    """Abstract base class for LLM clients."""
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs,
    ) -> str:
        """Generate text from a prompt."""
        pass
    
    @abstractmethod
    def generate_batch(
        self,
        prompts: List[str],
        **kwargs,
    ) -> List[str]:
        """Generate text for multiple prompts."""
        pass


class OpenAIClient(LLMClient):
    """
    OpenAI API client with retry logic.
    
    Supports:
        - GPT-4 Turbo
        - GPT-4
        - GPT-3.5 Turbo
    """
    
    def __init__(
        self,
        model: str = "gpt-4-turbo-preview",
        api_key: Optional[str] = None,
        requests_per_minute: int = 60,
    ):
        """
        Initialize the OpenAI client.
        
        Args:
            model: Model name to use
            api_key: OpenAI API key (or from env)
            requests_per_minute: Rate limit
        """
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.requests_per_minute = requests_per_minute
        self._last_request_time = 0
        
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. "
                "Set OPENAI_API_KEY environment variable or pass api_key."
            )
        
        # Initialize OpenAI client
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError(
                "openai package not installed. "
                "Run: pip install openai"
            )
    
    def _rate_limit(self) -> None:
        """Apply rate limiting between requests."""
        min_interval = 60.0 / self.requests_per_minute
        elapsed = time.time() - self._last_request_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self._last_request_time = time.time()
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        retry=retry_if_exception_type(Exception),
        before_sleep=lambda retry_state: logger.warning(
            f"Retry {retry_state.attempt_number} after error: "
            f"{retry_state.outcome.exception()}"
        ),
    )
    def generate(
        self,
        prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
        **kwargs,
    ) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: User prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            system_prompt: Optional system message
            json_mode: Whether to request JSON output
            **kwargs: Additional parameters
            
        Returns:
            Generated text
        """
        self._rate_limit()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        request_params = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        
        if json_mode:
            request_params["response_format"] = {"type": "json_object"}
        
        response = self.client.chat.completions.create(**request_params)
        
        return response.choices[0].message.content
    
    def generate_batch(
        self,
        prompts: List[str],
        show_progress: bool = True,
        **kwargs,
    ) -> List[str]:
        """
        Generate text for multiple prompts.
        
        Args:
            prompts: List of prompts
            show_progress: Whether to show progress bar
            **kwargs: Additional parameters passed to generate()
            
        Returns:
            List of generated texts
        """
        from tqdm import tqdm
        
        results = []
        iterator = tqdm(prompts, desc="Generating") if show_progress else prompts
        
        for prompt in iterator:
            try:
                result = self.generate(prompt, **kwargs)
                results.append(result)
            except Exception as e:
                logger.error(f"Error generating: {e}")
                results.append("")
        
        return results
    
    def generate_json(
        self,
        prompt: str,
        **kwargs,
    ) -> Union[Dict, List]:
        """
        Generate and parse JSON output.
        
        Args:
            prompt: Prompt requesting JSON output
            **kwargs: Additional parameters
            
        Returns:
            Parsed JSON as dict or list
        """
        response = self.generate(prompt, json_mode=True, **kwargs)
        
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON from response
            import re
            json_match = re.search(r'\[[\s\S]*\]|\{[\s\S]*\}', response)
            if json_match:
                return json.loads(json_match.group())
            raise ValueError(f"Could not parse JSON from response: {response[:200]}...")


class AnthropicClient(LLMClient):
    """Claude API client."""
    
    def __init__(
        self,
        model: str = "claude-3-sonnet-20240229",
        api_key: Optional[str] = None,
    ):
        """Initialize Claude client."""
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        
        if not self.api_key:
            raise ValueError("Anthropic API key not found.")
        
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=self.api_key)
        except ImportError:
            raise ImportError("anthropic package not installed.")
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Generate text using Claude."""
        message = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_prompt or "",
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text
    
    def generate_batch(
        self,
        prompts: List[str],
        **kwargs,
    ) -> List[str]:
        """Generate text for multiple prompts."""
        from tqdm import tqdm
        return [self.generate(p, **kwargs) for p in tqdm(prompts)]


class GeminiClient(LLMClient):
    """Google Gemini API client."""
    
    def __init__(
        self,
        model: str = "gemini-pro",
        api_key: Optional[str] = None,
    ):
        """Initialize Gemini client."""
        self.model = model
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        
        if not self.api_key:
            raise ValueError("Google API key not found.")
        
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self.model_instance = genai.GenerativeModel(model)
        except ImportError:
            raise ImportError("google-generativeai package not installed.")
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs,
    ) -> str:
        """Generate text using Gemini."""
        response = self.model_instance.generate_content(
            prompt,
            generation_config={
                "max_output_tokens": max_tokens,
                "temperature": temperature,
            },
        )
        return response.text
    
    def generate_batch(
        self,
        prompts: List[str],
        **kwargs,
    ) -> List[str]:
        """Generate text for multiple prompts."""
        from tqdm import tqdm
        return [self.generate(p, **kwargs) for p in tqdm(prompts)]


def get_llm_client(
    provider: str = "openai",
    model: Optional[str] = None,
    **kwargs,
) -> LLMClient:
    """
    Factory function to get an LLM client.
    
    Args:
        provider: Provider name ("openai", "anthropic", "google")
        model: Optional model name override
        **kwargs: Additional arguments for the client
        
    Returns:
        LLMClient instance
    """
    if provider == "openai":
        model = model or "gpt-4-turbo-preview"
        return OpenAIClient(model=model, **kwargs)
    elif provider == "anthropic":
        model = model or "claude-3-sonnet-20240229"
        return AnthropicClient(model=model, **kwargs)
    elif provider == "google":
        model = model or "gemini-pro"
        return GeminiClient(model=model, **kwargs)
    else:
        raise ValueError(f"Unknown provider: {provider}")

