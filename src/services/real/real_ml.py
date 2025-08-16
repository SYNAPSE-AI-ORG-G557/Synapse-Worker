import asyncio
import time
import re
import os
import logging
import hashlib
from functools import wraps
from typing import List, Dict, Any, Optional, Callable, Awaitable

# --- Third-party Imports ---
# Google Generative AI SDK for API-based inference
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

# PyTorch and Transformers for self-hosted models (OPTIONAL - COMMENTED OUT)
# try:
#     import torch
#     from transformers import AutoTokenizer, AutoModelForCausalLM
#     TRANSFORMERS_AVAILABLE = True
# except ImportError:
#     TRANSFORMERS_AVAILABLE = False

# Local application imports (assuming this structure)
from services.interfaces.ml import IMLService

# --- Logging Configuration ---
# Set up a structured logger for better monitoring and debugging.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- Caching Module ---
class ResponseCache:
    """
    A dedicated, thread-safe, in-memory cache with a time-to-live (TTL).
    This separates caching logic from the main service for cleaner code.
    """
    def __init__(self, ttl_seconds: int = 600):  # Default TTL is 10 minutes
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._ttl = ttl_seconds
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[Any]:
        """Asynchronously retrieves an item from the cache if it's valid."""
        async with self._lock:
            item = self._cache.get(key)
            if item and (time.monotonic() - item['timestamp']) < self._ttl:
                logger.info(f"Cache HIT for key: {key[:10]}...")
                return item['value']
            if item:
                logger.info(f"Cache EXPIRED for key: {key[:10]}...")
                del self._cache[key]
        logger.info(f"Cache MISS for key: {key[:10]}...")
        return None

    async def set(self, key: str, value: Any):
        """Asynchronously adds an item to the cache."""
        async with self._lock:
            self._cache[key] = {'value': value, 'timestamp': time.monotonic()}
            logger.info(f"Cached new response for key: {key[:10]}...")

    @staticmethod
    def generate_key(components: List[str]) -> str:
        """Generates a consistent SHA256 hash key from a list of strings."""
        hasher = hashlib.sha256()
        for component in components:
            hasher.update(component.encode('utf-8'))
        return hasher.hexdigest()

# --- Resilience Decorator ---
def async_retry(max_attempts: int = 3, delay_seconds: float = 2.0):
    """
    A decorator for retrying an async function with exponential backoff.
    Crucially, it only retries on specific, transient errors, not all exceptions.
    """
    def decorator(func: Callable[..., Awaitable[Any]]):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            for attempt in range(max_attempts):
                try:
                    return await func(*args, **kwargs)
                # Only catch exceptions that are likely to be resolved by a retry.
                except (google_exceptions.ResourceExhausted, google_exceptions.ServiceUnavailable) as e:
                    if attempt == max_attempts - 1:
                        logger.error(f"Function {func.__name__} failed after {max_attempts} attempts: {e}")
                        raise
                    backoff_delay = delay_seconds * (2 ** attempt)
                    logger.warning(
                        f"Attempt {attempt + 1}/{max_attempts} failed for {func.__name__}. "
                        f"Retrying in {backoff_delay:.2f} seconds. Error: {e}"
                    )
                    await asyncio.sleep(backoff_delay)
        return wrapper
    return decorator

# --- Main Service Class ---
class RealMLService(IMLService):
    """
    API-FOCUSED ML Service optimized for performance and resilience
    (Self-hosted/GPU functionality commented out per request)
    """
    def __init__(self, api_key: Optional[str] = None):
        self.use_api = True  # Force API usage
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.cache = ResponseCache(ttl_seconds=600)
        self.concurrency_limiter = asyncio.Semaphore(10)  # Manage concurrency
        self.model = None

        self._initialize_api_client()  # Only initialize API client

    def _initialize_api_client(self):
        """Configures and prepares the Google Generative AI client."""
        if not self.api_key:
            raise ValueError("An API key is required for API-based service.")
        logger.info("--- Initializing RealMLService with Gemini API ---")
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel("gemini-1.5-flash")
        logger.info("--- Gemini API Client Ready ---")

    # SELF-HOSTED MODEL INITIALIZATION COMMENTED OUT
    # def _initialize_local_model(self):
    #     """Loads and optimizes a self-hosted language model."""
    #     if not TRANSFORMERS_AVAILABLE:
    #         raise ImportError("Please install 'torch' and 'transformers' to use self-hosted models.")
    #
    #     logger.info("--- Initializing Self-Hosted Model ---")
    #     if self.device == "cuda" and not torch.cuda.is_available():
    #         logger.warning("CUDA is not available. Falling back to CPU.")
    #         self.device = "cpu"
    #
    #     model_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    #     attn_implementation = "sdpa"
    #     if self.device == "cuda":
    #         try:
    #             import flash_attn
    #             attn_implementation = "flash_attention_2"
    #             logger.info("Flash Attention 2 enabled for faster inference.")
    #         except ImportError:
    #             logger.warning("Install 'flash-attn' for optimal performance on NVIDIA GPUs.")
    #
    #     self.tokenizer = AutoTokenizer.from_pretrained(model_id)
    #     self.model = AutoModelForCausalLM.from_pretrained(
    #         model_id,
    #         torch_dtype=torch.bfloat16,
    #         device_map=self.device,
    #         attn_implementation=attn_implementation,
    #     )
    #     logger.info(f"--- Self-hosted model '{model_id}' ready on {self.device.upper()} ---")

    async def synthesize_response_from_context(
        self, original_query: str, context_chunks: List[Dict[str, str]]
    ) -> str:
        """
        Main entry point for generating a response. Orchestrates caching, context
        preparation, and model invocation.
        """
        if not original_query or not original_query.strip():
            return "Query cannot be empty."

        context_str = self._prepare_context(context_chunks)
        cache_key = self.cache.generate_key([original_query, context_str])

        if (cached_response := await self.cache.get(cache_key)) is not None:
            return cached_response

        prompt = self._create_prompt(original_query, context_str)

        try:
            async with self.concurrency_limiter:
                # Only use API-based generation
                response_text = await self._generate_api_response(prompt, original_query)

            await self.cache.set(cache_key, response_text)
            return response_text
        # ENHANCED LOGIC: Catch specific permission errors for better feedback.
        except google_exceptions.PermissionDenied as e:
            logger.error(f"API Permission Denied. Check your API key. Error: {e}", exc_info=True)
            return "I encountered a permission error. Please check the API key configuration."
        except Exception as e:
            logger.error(f"An unexpected error occurred during synthesis: {e}", exc_info=True)
            return "I encountered a critical error and could not generate a response."

    @async_retry()
    async def _generate_api_response(self, prompt: str, query: str) -> str:
        """Executes the request to the Gemini API with dynamic temperature."""
        is_factual = any(kw in query.lower() for kw in ["what is", "who is", "when was", "explain"])
        config = {"temperature": 0.2 if is_factual else 0.7, "max_output_tokens": 1024}
        response = await self.model.generate_content_async(prompt, generation_config=config)
        return response.text.strip()

    # SELF-HOSTED GENERATION COMMENTED OUT
    # async def _generate_local_response(self, prompt: str) -> str:
    #     """Runs the self-hosted model inference in a separate thread to avoid blocking."""
    #     loop = asyncio.get_running_loop()
    #     # Offload the synchronous, CPU/GPU-bound task to the default thread pool executor.
    #     return await loop.run_in_executor(None, self._run_local_inference, prompt)
    #
    # def _run_local_inference(self, prompt: str) -> str:
    #     """The synchronous, blocking function for local model inference."""
    #     if not self.model or not self.tokenizer:
    #         raise RuntimeError("Local model is not initialized.")
    #         
    #     messages = [{"role": "user", "content": prompt}]
    #     formatted_prompt = self.tokenizer.apply_chat_template(
    #         messages, tokenize=False, add_generation_prompt=True
    #     )
    #     inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)
    #
    #     with torch.no_grad():
    #         outputs = self.model.generate(
    #             **inputs, max_new_tokens=512, do_sample=True, temperature=0.6, top_p=0.9
    #         )
    #     
    #     # Decode only the newly generated tokens
    #     response_tokens = outputs[0, inputs.input_ids.shape[-1]:]
    #     return self.tokenizer.decode(response_tokens, skip_special_tokens=True).strip()

    def _prepare_context(self, chunks: List[Dict[str, str]], max_tokens: int = 30000) -> str:
        """Cleans, combines, and truncates context to fit within a token limit."""
        context_parts, token_count = [], 0
        for chunk in chunks:
            # ENHANCED LOGIC: Ensure content is a string before processing.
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
        """Constructs a clear and effective prompt for the language model."""
        # ENHANCED LOGIC: More specific instructions to guide the AI for better test results.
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
        """Removes potentially sensitive information and invalid characters."""
        sanitized = re.sub(r'AIza[0-9A-Za-z_-]{35}', '[REDACTED_API_KEY]', text)
        return sanitized.encode('utf-8', 'ignore').decode('utf-8')

    # --- Placeholder Methods ---
    async def extract_text_from_image(self, image_data: str) -> str:
        raise NotImplementedError

    async def transcribe_audio(self, audio_data: str) -> str:
        raise NotImplementedError

    async def compress_input_text(self, text: str) -> str:
        raise NotImplementedError

    async def determine_intent_and_entities(self, text: str) -> Dict[str, Any]:
        raise NotImplementedError

    async def generate_embedding(self, text: str) -> List[float]:
        raise NotImplementedError
