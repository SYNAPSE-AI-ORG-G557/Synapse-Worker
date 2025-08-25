# Synapse-Worker/test_integration_step2.py
import asyncio
import os
import sys
from dotenv import load_dotenv

# Load .env if present (handy for local runs)
load_dotenv()

# Allow this script to find the 'src' directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from services.real.real_ml import RealMLService

async def main():
    print("🚀 Starting Integration Test: Step 2 (LLM Service)\n")

    # --- Test Configuration ---
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: Please set the GEMINI_API_KEY environment variable to run this test.")
        return

    # Instantiate orchestrator in API mode
    service = RealMLService(device="cpu", use_api=True, api_key=api_key)

    print("\n--- Testing LLM Service Integration ---")
    
    mock_query = "Summarize the key design decisions for the AI assistant in bullet points."
    # Provide context as list of strings (RealMLService expects List[str])
    mock_context = [
        "Architecture: FastAPI backend with REST + WebSocket endpoints, modular monolith design.",
        "Storage: PostgreSQL for relational data and pgvector for vector search.",
        "Security: JWT authentication, OAuth2, AES-256 at rest, role-based access control.",
        "Workers: Celery background workers, Redis for STM and Pub/Sub."
    ]

    print(f"🔹 Query: {mock_query}")
    print("⏳ Calling synthesize_response_from_context...")

    try:
        final_response = await service.synthesize_response_from_context(mock_query, mock_context)
    except Exception as e:
        print(f"Test failed with exception: {e}")
        raise

    print("\n✅ --- FINAL GENERATED RESPONSE ---")
    print(final_response)
    print("--------------------------------\n")

    # Smoke-check assertions (case-insensitive)
    lr = final_response.lower()
    assert "fastapi" in lr or "fast api" in lr
    assert "postgres" in lr or "pgvector" in lr
    assert "security" in lr

    print("✅ Step 2 Integration Test Passed Successfully!")

if __name__ == "__main__":
    asyncio.run(main())
