import asyncio
import time
import re
import os
import logging
import hashlib
from functools import wraps
from typing import List, Dict, Any, Optional, Callable, Awaitable

# --- Third-party Imports ---
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- Caching Module ---
class ResponseCache:
    """A dedicated, in-memory cache with a time-to-live (TTL)."""

    def __init__(self, ttl_seconds: int = 600):
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._ttl = ttl_seconds
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[Any]:
        async with self._lock:
            item = self._cache.get(key)
            if item and (time.monotonic() - item["timestamp"]) < self._ttl:
                logger.info(f"Cache HIT for key: {key[:10]}...")
                return item["value"]
            if item:
                logger.info(f"Cache EXPIRED for key: {key[:10]}...")
                del self._cache[key]
        logger.info(f"Cache MISS for key: {key[:10]}...")
        return None

    async def set(self, key: str, value: Any):
        async with self._lock:
            self._cache[key] = {"value": value, "timestamp": time.monotonic()}
            logger.info(f"Cached new response for key: {key[:10]}...")

    @staticmethod
    def generate_key(components: List[str]) -> str:
        hasher = hashlib.sha256()
        for component in components:
            hasher.update(component.encode("utf-8"))
        return hasher.hexdigest()


# --- Resilience Decorator ---
def async_retry(max_attempts: int = 3, delay_seconds: float = 2.0):
    """A decorator for retrying an async function with exponential backoff."""

    def decorator(func: Callable[..., Awaitable[Any]]):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            for attempt in range(max_attempts):
                try:
                    return await func(*args, **kwargs)
                except (google_exceptions.ResourceExhausted, google_exceptions.ServiceUnavailable) as e:
                    if attempt == max_attempts - 1:
                        logger.error(
                            f"Function {func.__name__} failed after {max_attempts} attempts: {e}"
                        )
                        raise
                    backoff_delay = delay_seconds * (2**attempt)
                    logger.warning(
                        f"Attempt {attempt + 1}/{max_attempts} for {func.__name__} failed. "
                        f"Retrying in {backoff_delay:.2f}s. Error: {e}"
                    )
                    await asyncio.sleep(backoff_delay)

        return wrapper

    return decorator


# --- Main LLM Service Class ---
class LLMService:
    """
    A dedicated service for Module 5: Synthesis & Generation.
    Handles caching, resilience, prompt engineering, and LLM calls.
    """

    def __init__(self, use_api: bool = True, api_key: Optional[str] = None, device: str = "cpu"):
        self.use_api = use_api
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.device = device
        self.cache = ResponseCache(ttl_seconds=600)
        self.concurrency_limiter = asyncio.Semaphore(10)
        self.model = None

        if self.use_api:
            self._initialize_api_client()
        else:
            self._initialize_local_model()

    def _initialize_api_client(self):
        if not self.api_key:
            raise ValueError("An API key is required for API-based service.")
        logger.info("--- Initializing LLMService with Gemini API ---")
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel("gemini-1.5-flash")
        logger.info("--- Gemini API Client Ready ---")

    def _initialize_local_model(self):
        logger.info("--- Initializing Self-Hosted Model (Not Implemented) ---")
        pass

    async def generate_response(self, original_query: str, context_chunks: List[Dict[str, Any]]) -> str:
        if not original_query or not original_query.strip():
            return "Query cannot be empty."

        context_str = self._prepare_context(context_chunks)
        cache_key = self.cache.generate_key([original_query, context_str])

        if (cached_response := await self.cache.get(cache_key)) is not None:
            return cached_response

        prompt = self._create_prompt(original_query, context_str)

        try:
            async with self.concurrency_limiter:
                if self.use_api:
                    response_text = await self._generate_api_response(prompt, original_query)
                else:
                    raise NotImplementedError("Self-hosted model generation is not yet implemented.")

            await self.cache.set(cache_key, response_text)
            return response_text
        except google_exceptions.PermissionDenied as e:
            logger.error(f"API Permission Denied. Check your API key. Error: {e}", exc_info=True)
            return "I encountered a permission error. Please check the API key configuration."
        except Exception as e:
            logger.error(f"An unexpected error occurred during synthesis: {e}", exc_info=True)
            return "I encountered a critical error and could not generate a response."

    @async_retry()
    async def _generate_api_response(self, prompt: str, query: str) -> str:
        is_factual = any(kw in query.lower() for kw in ["what is", "who is", "when was", "explain"])
        config = {"temperature": 0.2 if is_factual else 0.7, "max_output_tokens": 1024}
        response = await self.model.generate_content_async(prompt, generation_config=config)
        return response.text.strip()

    def _prepare_context(self, chunks: List[Dict[str, Any]], max_tokens: int = 30000) -> str:
        context_parts, token_count = [], 0
        for chunk in chunks:
            content = self._sanitize_text(str(chunk.get("content", "")))
            token_estimate = len(content) // 4
            if token_count + token_estimate > max_tokens:
                logger.warning(f"Context truncated at approximately {max_tokens} tokens.")
                break
            context_parts.append(content)
            token_count += token_estimate
        return "\n---\n".join(context_parts)

    @staticmethod
    def _create_prompt(query: str, context: str) -> str:
        return (
            "You are a helpful and precise AI assistant. "
            "Analyze the provided context to answer the user's question accurately. "
            "Your answer must be comprehensive and include all relevant details. "
            "When possible, use the exact terminology found in the context.\n\n"
            f"## User Question:\n{query}\n\n"
            f"## Context:\n{context}\n\n"
            "## Answer:"
        )

    @staticmethod
    def _sanitize_text(text: str) -> str:
        sanitized = re.sub(r"AIza[0-9A-Za-z_-]{35}", "", text)
        return sanitized.encode("utf-8", "ignore").decode("utf-8")
