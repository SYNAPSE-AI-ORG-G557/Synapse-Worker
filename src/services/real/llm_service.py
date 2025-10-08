import asyncio
import logging
from typing import Dict, Any, Optional, List

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from src.core.config import settings

logger = logging.getLogger(__name__)

class LLMService:
    REQUEST_TIMEOUT = 30.0  # seconds

    def __init__(self, provider: str = "gemini"):
        logger.info(f"Initializing LLMService with provider: {provider}")
        if provider != "gemini":
            raise ValueError(f"Unsupported LLM provider: {provider}")

        self._provider = provider
        self._model = None
        self._configure_gemini(
            api_key=getattr(settings, "GEMINI_API_KEY", None),
            model=getattr(settings, "GEMINI_MODEL", None),
        )

    @staticmethod
    def _normalize_model_name(name: Optional[str]) -> str:
        # Prefer 2.5 by default; map common aliases and "latest" safely
        default = "gemini-2.5-flash"
        if not name:
            return default
        key = name.strip().lower()
        aliases = {
            # short forms
            "flash": "gemini-2.5-flash",
            "pro":   "gemini-2.5-pro",

            # explicit “latest” -> stable names you know you have
            "gemini-2.5-flash-latest": "gemini-2.5-flash",
            "gemini-2.5-pro-latest":   "gemini-2.5-pro",

            # collapse minor versions if someone pins them
            "gemini-2.5-flash-001": "gemini-2.5-flash",
            "gemini-2.5-pro-001":   "gemini-2.5-pro",

            # legacy fallbacks
            "gemini-1.5-flash-latest": "gemini-1.5-flash-001",
            "gemini-1.5-pro-latest":   "gemini-1.5-pro-001",
            "gemini-pro":              "gemini-1.0-pro",
        }
        return aliases.get(key, name)

    def _configure_gemini(self, api_key: Optional[str], model: Optional[str] = None):
        if not api_key:
            raise ValueError("Gemini API key is not configured. Set GEMINI_API_KEY.")
        genai.configure(api_key=api_key)
        model_name = self._normalize_model_name(model)
        self._model = genai.GenerativeModel(model_name)
        logger.info(f"Gemini client configured (model={model_name}).")

    async def generate_response(self, prompt: str, context_chunks: Optional[List[str]] = None) -> Dict[str, Any]:
        if not self._model:
            logger.error("LLM service is not properly initialized.")
            raise RuntimeError("LLM service is not properly initialized.")

        full_prompt = f"{prompt}\n\nContext:\n{' '.join(context_chunks or [])}"
        tried_fallback = False

        for attempt in range(2):
            try:
                resp = await asyncio.wait_for(
                    self._model.generate_content_async(full_prompt),
                    timeout=self.REQUEST_TIMEOUT,
                )
                return {"text": (getattr(resp, "text", "") or "").strip() or "[no text returned]"}

            except asyncio.TimeoutError:
                logger.warning(f"Gemini API call timed out after {self.REQUEST_TIMEOUT}s (attempt {attempt + 1})")
                if attempt == 1:
                    return {"text": "Sorry, the AI request timed out. Please try again."}

            except google_exceptions.NotFound:
                # Model family/version not available for this key — step down once
                logger.error("Configured Gemini model not found/allowed for this key.")
                if not tried_fallback:
                    tried_fallback = True
                    for candidate in ("gemini-2.5-flash", "gemini-1.5-flash-001", "gemini-1.0-pro"):
                        try:
                            self._configure_gemini(
                                api_key=getattr(settings, "GEMINI_API_KEY", None),
                                model=candidate,
                            )
                            logger.info(f"Fell back to {candidate}. Retrying once.")
                            break
                        except Exception:
                            continue
                    continue
                return {"text": "Sorry, the configured AI model is unavailable for this key."}

            except google_exceptions.PermissionDenied:
                logger.error("Gemini API permission denied (wrong key type or key restrictions).", exc_info=True)
                return {"text": "Sorry, authentication failed for the AI service. Make sure you’re using an AI Studio key and it’s allowed to call the Generative Language API."}

            except google_exceptions.ResourceExhausted:
                logger.error("Gemini API quota exceeded.", exc_info=True)
                return {"text": "Sorry, the AI service quota is exhausted right now. Please try again later."}

            except google_exceptions.GoogleAPICallError:
                logger.error("Generic Google API error.", exc_info=True)
                return {"text": "Sorry, an unexpected AI service error occurred."}

            except Exception:
                logger.critical("Unexpected error during Gemini API call.", exc_info=True)
                return {"text": "Sorry, I hit an unexpected error running the AI call."}

        return {"text": "Sorry, I couldn’t generate a response after multiple attempts."}


# Singleton instance
llm_service_instance: Optional[LLMService] = None

def get_llm_service() -> LLMService:
    global llm_service_instance
    if llm_service_instance is None:
        llm_service_instance = LLMService(provider="gemini")
    return llm_service_instance
