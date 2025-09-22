# FILE: src/services/real/llm_service.py

import asyncio
import logging
from typing import Dict, Any, Optional

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from src.core.config import settings

# Use proper logging
logger = logging.getLogger(__name__)

class LLMService:
    """
    A production-grade service for generating text responses using Google Gemini,
    with robust error handling, timeouts, and retries.
    """
    # ✅ FIX: Add a request timeout to prevent hanging
    REQUEST_TIMEOUT = 30.0  # seconds

    def __init__(self, provider: str = "gemini"):
        logger.info(f"Initializing LLMService with provider: {provider}")
        self._provider = provider
        self._model = None

        if self._provider == "gemini":
            self._configure_gemini(api_key=settings.GEMINI_API_KEY)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

    def _configure_gemini(self, api_key: str):
        """Configures the client for the Google Gemini API."""
        try:
            if not api_key:
                raise ValueError("Gemini API key is not configured.")
            genai.configure(api_key=api_key)
            self._model = genai.GenerativeModel("gemini-1.5-flash-latest")
            logger.info("Gemini client configured successfully.")
        except Exception as e:
            logger.critical(f"FATAL: Error configuring Gemini client: {e}", exc_info=True)
            raise

    async def generate_response(self, prompt: str, context_chunks: list[str] = None) -> Dict[str, Any]:
        """
        Generates a response from Gemini with timeouts, retries, and specific error handling.
        """
        if not self._model:
            logger.error("LLM service is not properly initialized.")
            raise RuntimeError("LLM service is not properly initialized.")
        
        full_prompt = f"{prompt}\n\nContext:\n{' '.join(context_chunks or [])}"
        
        # ✅ FIX: Implement a retry and timeout mechanism
        for attempt in range(2): # Try up to 2 times
            try:
                # Wrap the API call in asyncio.wait_for to enforce a timeout
                response = await asyncio.wait_for(
                    self._model.generate_content_async(full_prompt),
                    timeout=self.REQUEST_TIMEOUT
                )
                return {"text": response.text}

            except asyncio.TimeoutError:
                logger.warning(f"Gemini API call timed out after {self.REQUEST_TIMEOUT}s on attempt {attempt + 1}.")
                if attempt == 1: # Last attempt failed
                    return {"text": "I'm sorry, the request timed out. Please try again."}
            
            except google_exceptions.PermissionDenied as e:
                logger.error(f"Gemini API permission denied. Check your API key. Details: {e}", exc_info=True)
                return {"text": "I'm sorry, there's an authentication issue with the AI service."}

            except google_exceptions.ResourceExhausted as e:
                logger.error(f"Gemini API quota exceeded. Details: {e}", exc_info=True)
                return {"text": "I'm sorry, the AI service is currently at capacity. Please try again later."}
                
            except google_exceptions.GoogleAPICallError as e:
                logger.error(f"A generic Google API error occurred: {e}", exc_info=True)
                # Don't retry on generic API errors, they are less likely to be transient
                return {"text": "I'm sorry, an unexpected API error occurred."}

            except Exception as e:
                logger.critical(f"An unexpected error occurred during the Gemini API call: {e}", exc_info=True)
                return {"text": "I'm sorry, I encountered an unexpected error."}

        # This line should not be reached, but as a fallback:
        return {"text": "I'm sorry, I was unable to generate a response after multiple attempts."}


# Singleton instance logic
llm_service_instance: Optional[LLMService] = None

def get_llm_service() -> LLMService:
    """
    Returns a singleton instance of the LLMService,
    initializing it only on the first call.
    """
    global llm_service_instance
    if llm_service_instance is None:
        llm_service_instance = LLMService(provider="gemini")
    return llm_service_instance# FILE: src/services/real/llm_service.py

import asyncio
import logging
from typing import Dict, Any, Optional

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from src.core.config import settings

# Use proper logging
logger = logging.getLogger(__name__)

class LLMService:
    """
    A production-grade service for generating text responses using Google Gemini,
    with robust error handling, timeouts, and retries.
    """
    # ✅ FIX: Add a request timeout to prevent hanging
    REQUEST_TIMEOUT = 30.0  # seconds

    def __init__(self, provider: str = "gemini"):
        logger.info(f"Initializing LLMService with provider: {provider}")
        self._provider = provider
        self._model = None

        if self._provider == "gemini":
            self._configure_gemini(api_key=settings.GEMINI_API_KEY)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

    def _configure_gemini(self, api_key: str):
        """Configures the client for the Google Gemini API."""
        try:
            if not api_key:
                raise ValueError("Gemini API key is not configured.")
            genai.configure(api_key=api_key)
            self._model = genai.GenerativeModel("gemini-1.5-flash-latest")
            logger.info("Gemini client configured successfully.")
        except Exception as e:
            logger.critical(f"FATAL: Error configuring Gemini client: {e}", exc_info=True)
            raise

    async def generate_response(self, prompt: str, context_chunks: list[str] = None) -> Dict[str, Any]:
        """
        Generates a response from Gemini with timeouts, retries, and specific error handling.
        """
        if not self._model:
            logger.error("LLM service is not properly initialized.")
            raise RuntimeError("LLM service is not properly initialized.")
        
        full_prompt = f"{prompt}\n\nContext:\n{' '.join(context_chunks or [])}"
        
        # ✅ FIX: Implement a retry and timeout mechanism
        for attempt in range(2): # Try up to 2 times
            try:
                # Wrap the API call in asyncio.wait_for to enforce a timeout
                response = await asyncio.wait_for(
                    self._model.generate_content_async(full_prompt),
                    timeout=self.REQUEST_TIMEOUT
                )
                return {"text": response.text}

            except asyncio.TimeoutError:
                logger.warning(f"Gemini API call timed out after {self.REQUEST_TIMEOUT}s on attempt {attempt + 1}.")
                if attempt == 1: # Last attempt failed
                    return {"text": "I'm sorry, the request timed out. Please try again."}
            
            except google_exceptions.PermissionDenied as e:
                logger.error(f"Gemini API permission denied. Check your API key. Details: {e}", exc_info=True)
                return {"text": "I'm sorry, there's an authentication issue with the AI service."}

            except google_exceptions.ResourceExhausted as e:
                logger.error(f"Gemini API quota exceeded. Details: {e}", exc_info=True)
                return {"text": "I'm sorry, the AI service is currently at capacity. Please try again later."}
                
            except google_exceptions.GoogleAPICallError as e:
                logger.error(f"A generic Google API error occurred: {e}", exc_info=True)
                # Don't retry on generic API errors, they are less likely to be transient
                return {"text": "I'm sorry, an unexpected API error occurred."}

            except Exception as e:
                logger.critical(f"An unexpected error occurred during the Gemini API call: {e}", exc_info=True)
                return {"text": "I'm sorry, I encountered an unexpected error."}

        # This line should not be reached, but as a fallback:
        return {"text": "I'm sorry, I was unable to generate a response after multiple attempts."}


# Singleton instance logic
llm_service_instance: Optional[LLMService] = None

def get_llm_service() -> LLMService:
    """
    Returns a singleton instance of the LLMService,
    initializing it only on the first call.
    """
    global llm_service_instance
    if llm_service_instance is None:
        llm_service_instance = LLMService(provider="gemini")
    return llm_service_instance