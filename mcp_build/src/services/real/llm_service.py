# backup: See c:/Users/gvkss/Synapse-Worker/src/services/real/llm_service_backup.py
import asyncio
import logging
from typing import Dict, Any, Optional, List
try:
    import aiohttp  # type: ignore
except Exception:
    aiohttp = None

from src.core.config import settings

logger = logging.getLogger(__name__)

class LLMService:
    """
    Single-model LLMService using only Ollama (local LLM models).
    All Google Gemini logic has been removed for reliability.
    """
    OLLAMA_TIMEOUT = 60.0   # seconds (increased timeout for better reliability)

    def __init__(self):
        self._ollama_base_url: str = getattr(settings, "OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        pref = getattr(settings, "OLLAMA_MODEL_PREFERENCE", "phi3:mini")
        self._ollama_models: List[str] = [m.strip() for m in pref.split(",") if m.strip()]
        logger.info(f"Initializing Ollama-only LLMService. ollama_base_url={self._ollama_base_url}; models={self._ollama_models}")

    async def _generate_with_ollama(self, prompt: str) -> Optional[str]:
        if aiohttp is None:
            logger.error("aiohttp is not installed. Install it to enable Ollama: pip install aiohttp")
            return None
        if not self._ollama_models:
            logger.error("No Ollama models configured in OLLAMA_MODEL_PREFERENCE.")
            return None
        url = f"{self._ollama_base_url}/api/generate"
        timeout = aiohttp.ClientTimeout(total=self.OLLAMA_TIMEOUT)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Only try the first model to prevent multiple model loading
            model = self._ollama_models[0] if self._ollama_models else None
            if not model:
                logger.error("No Ollama models configured.")
                return None
                
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                }
            }
            try:
                logger.info(f"Using Ollama model: {model} at {url}")
                async with session.post(url, json=payload) as resp:
                    if resp.status != 200:
                        txt = (await resp.text())[:500]
                        logger.warning(f"Ollama returned HTTP {resp.status} for model={model}: {txt}")
                        return None
                    data = await resp.json()
                    out = (data.get("response") or "").strip()
                    if out:
                        logger.info(f"Ollama response generated using model={model}")
                        return out
                    logger.warning(f"Ollama returned empty response for model={model}")
                    return None
            except asyncio.TimeoutError:
                logger.warning(f"Ollama call timed out for model={model} after {self.OLLAMA_TIMEOUT}s")
                return None
            except Exception:
                logger.exception(f"Ollama call error for model={model}")
                return None

    async def generate_response(self, prompt: str, context_chunks: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Always calls Ollama to generate the response.
        """
        full_prompt = f"{prompt}\n\nContext:\n{' '.join(context_chunks or [])}"
        text = await self._generate_with_ollama(full_prompt)
        if text:
            return {"text": text}
        return {"text": "Sorry, all Ollama models failed to generate a response."}

llm_service_instance: Optional[LLMService] = None

def get_llm_service() -> LLMService:
    global llm_service_instance
    if llm_service_instance is None:
        llm_service_instance = LLMService()
    return llm_service_instance