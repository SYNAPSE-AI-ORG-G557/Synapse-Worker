import asyncio
from typing import Dict, Any
import google.generativeai as genai
from src.core.config import settings
from typing import Dict, Any, Optional
class LLMService:
    """
    A production-grade service for generating text responses using Google Gemini.
    """
    def __init__(self, provider: str = "gemini"):
        print(f"Initializing LLMService with provider: {provider}")
        self._provider = provider
        self._model = None

        if self._provider == "gemini":
            # 🔹 FIX: Use the correct variable name from your settings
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
            print("Gemini client configured successfully.")
        except Exception as e:
            print(f"FATAL: Error configuring Gemini client: {e}")
            raise

    async def generate_response(self, prompt: str, context_chunks: list[str] = None) -> Dict[str, Any]:
        """Generates a response from the configured provider."""
        if not self._model:
            raise RuntimeError("LLM service is not properly initialized.")
        
        # This is a simplified prompt builder. You can make this more complex.
        full_prompt = f"{prompt}\n\nContext:\n{' '.join(context_chunks or [])}"

        try:
            response = await self._model.generate_content_async(full_prompt)
            return {"text": response.text}
        except Exception as e:
            print(f"Error during Gemini API call: {e}")
            return {"text": "I'm sorry, I encountered an error while generating a response."}

# 🔹 1. The service is now declared but not initialized.
llm_service_instance: Optional[LLMService] = None

# 🔹 2. This function will create the service on first use.
def get_llm_service() -> LLMService:
    """
    Returns a singleton instance of the LLMService,
    initializing it only on the first call.
    """
    global llm_service_instance
    if llm_service_instance is None:
        llm_service_instance = LLMService(provider="gemini")
    return llm_service_instance