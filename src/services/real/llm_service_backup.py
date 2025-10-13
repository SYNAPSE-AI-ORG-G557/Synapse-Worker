import asyncio
import logging
from typing import Dict, Any, Optional, List
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions
# NEW: local HTTP client for Ollama
try:
    import aiohttp  # type: ignore
except Exception:
    aiohttp = None

from src.core.config import settings

logger = logging.getLogger(__name__)

class LLMService:
    """
    LLMService prefers Gemini with a strict 15s SLA.
    If Gemini times out or errors (or returns empty), it falls back to local Ollama.
    """
    REQUEST_TIMEOUT = 15.0  # seconds (SLA for Gemini before falling back)
    OLLAMA_TIMEOUT = 25.0   # seconds (hard cap per Ollama model HTTP request)

    def __init__(self, provider: str = "gemini"):
        logger.info(f"Initializing LLMService with provider: {provider}")
        if provider != "gemini":
            raise ValueError(f"Unsupported LLM provider: {provider}")

        self._provider = provider
        self._model = None

        # --- Ollama config (safe defaults; override via env or settings) ---
        self._ollama_base_url: str = getattr(settings, "OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        pref = getattr(settings, "OLLAMA_MODEL_PREFERENCE", "phi3:mini,phi3:latest,mistral:latest")
        self._ollama_models: List[str] = [m.strip() for m in pref.split(",") if m.strip()]

        # Gemini configuration stays as-is with your placeholders
        self._configure_gemini(
            api_key=getattr(settings, "GEMINI_API_KEY", None),
            model=getattr(settings, "GEMINI_MODEL", None),
        )

    @staticmethod
    def _normalize_model_name(name: Optional[str]) -> str:
        default = "gemini-2.5-flash"
        if not name:
            return default
        key = name.strip().lower()
        aliases = {
            "flash": "gemini-2.5-flash",
            "pro":   "gemini-2.5-pro",
            "gemini-2.5-flash-latest": "gemini-2.5-flash",
            "gemini-2.5-pro-latest":   "gemini-2.5-pro",
            "gemini-2.5-flash-001": "gemini-2.5-flash",
            "gemini-2.5-pro-001":   "gemini-2.5-pro",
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

    async def _generate_with_ollama(self, prompt: str) -> Optional[str]:
        if aiohttp is None:
            logger.error("aiohttp is not installed. Install it to enable Ollama fallback: pip install aiohttp")
            return None
        if not self._ollama_models:
            logger.error("No Ollama models configured in OLLAMA_MODEL_PREFERENCE.")
            return None
        url = f"{self._ollama_base_url}/api/generate"
        timeout = aiohttp.ClientTimeout(total=self.OLLAMA_TIMEOUT)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for model in self._ollama_models:
                payload = {
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                    }
                }
                try:
                    logger.info(f"Trying Ollama model: {model} at {url}")
                    async with session.post(url, json=payload) as resp:
                        if resp.status != 200:
                            txt = (await resp.text())[:500]
                            logger.warning(f"Ollama returned HTTP {resp.status} for model={model}: {txt}")
                            continue
                        data = await resp.json()
                        out = (data.get("response") or "").strip()
                        if out:
                            logger.info(f"Ollama response generated using model={model}")
                            return out
                        logger.warning(f"Ollama returned empty response for model={model}")
                except asyncio.TimeoutError:
                    logger.warning(f"Ollama call timed out for model={model} after {self.OLLAMA_TIMEOUT}s")
                except Exception:
                    logger.exception(f"Ollama call error for model={model}")
        logger.error("All Ollama fallback attempts failed.")
        return None

    async def generate_response(self, prompt: str, context_chunks: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Generate with Gemini (15s SLA). If it times out, errors, or returns empty text,
        fall back to local Ollama models (phi3:mini -> phi3:latest -> mistral:latest by default).
        """
        if not self._model:
            logger.error("LLM service is not properly initialized.")
            raise RuntimeError("LLM service is not properly initialized.")
        full_prompt = f"{prompt}\n\nContext:\n{' '.join(context_chunks or [])}"
        try:
            resp = await asyncio.wait_for(
                self._model.generate_content_async(full_prompt),
                timeout=self.REQUEST_TIMEOUT,
            )
            text = (getattr(resp, "text", "") or "").strip()
            if text:
                return {"text": text}
            logger.warning("Gemini returned empty text; invoking Ollama fallback.")
            ollama_text = await self._generate_with_ollama(full_prompt)
            if ollama_text:
                return {"text": ollama_text}
            return {"text": "Sorry, I couldn't produce a response (Gemini empty; Ollama fallback failed)."}
        except asyncio.TimeoutError:
            logger.warning(f"Gemini API call timed out after {self.REQUEST_TIMEOUT}s; invoking Ollama fallback.")
            ollama_text = await self._generate_with_ollama(full_prompt)
            if ollama_text:
                return {"text": ollama_text}
            return {"text": "Sorry, the AI request timed out and the local fallback was unavailable."}
        except google_exceptions.NotFound:
            logger.error("Gemini model not found/allowed for this key; invoking Ollama fallback.", exc_info=True)
            ollama_text = await self._generate_with_ollama(full_prompt)
            if ollama_text:
                return {"text": ollama_text}
            return {"text": "Sorry, the configured AI model is unavailable and the local fallback failed."}
        except google_exceptions.PermissionDenied:
            logger.error("Gemini permission denied; invoking Ollama fallback.", exc_info=True)
            ollama_text = await self._generate_with_ollama(full_prompt)
            if ollama_text:
                return {"text": ollama_text}
            return {"text": "Sorry, authentication failed for the AI service and the local fallback failed."}
        except google_exceptions.ResourceExhausted:
            logger.error("Gemini quota exceeded; invoking Ollama fallback.", exc_info=True)
            ollama_text = await self._generate_with_ollama(full_prompt)
            if ollama_text:
                return {"text": ollama_text}
            return {"text": "Sorry, the AI service quota is exhausted and the local fallback failed."}
        except google_exceptions.GoogleAPICallError:
            logger.error("Generic Google API error; invoking Ollama fallback.", exc_info=True)
            ollama_text = await self._generate_with_ollama(full_prompt)
            if ollama_text:
                return {"text": ollama_text}
            return {"text": "Sorry, an unexpected AI service error occurred and the local fallback failed."}
        except Exception:
            logger.critical("Unexpected error during Gemini API call; invoking Ollama fallback.", exc_info=True)
            ollama_text = await self._generate_with_ollama(full_prompt)
            if ollama_text:
                return {"text": ollama_text}
            return {"text": "Sorry, I hit an unexpected error and the local fallback failed."}
llm_service_instance: Optional[LLMService] = None
def get_llm_service() -> LLMService:
    global llm_service_instance
    if llm_service_instance is None:
        llm_service_instance = LLMService(provider="gemini")
    return llm_service_instance
