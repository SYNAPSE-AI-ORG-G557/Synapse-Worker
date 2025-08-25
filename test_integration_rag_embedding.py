# Create this file at: Synapse-Worker/test_integration_rag_embedding.py

import asyncio
import os
import sys

# Allow this script to find the 'src' directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from services.real.real_ml import RealMLService

async def main():
    print("🚀 Starting Integration Test: RAG Part 1 (Embedding Service)\n")

    # Instantiate the main orchestrator service.
    # This will now also load the BGE embedding model. This may be slow on the first run
    # as it downloads the model from the Hugging Face Hub.
    service = RealMLService(device="cpu", use_api=True)

    print("\n--- Testing Embedding Service Integration ---")
    
    test_text = "What is the project deadline?"
    print(f"🔹 Text to Embed: '{test_text}'")
    print("⏳ Calling generate_embedding...")

    # Call the main embedding method on the orchestrator
    embedding_vector = await service.generate_embedding(test_text)

    print("\n✅ --- EMBEDDING GENERATION RESULT ---")
    
    # 1. Check if the output is a list
    print(f"Type of result: {type(embedding_vector)}")
    assert isinstance(embedding_vector, list)

    # 2. Check the vector's dimension (should be 768 for bge-base-en-v1.5)
    vector_dimension = len(embedding_vector)
    print(f"Vector Dimension: {vector_dimension}")
    assert vector_dimension == 768

    # 3. Check if all elements are floats
    all_floats = all(isinstance(x, float) for x in embedding_vector)
    print(f"All elements are floats: {all_floats}")
    assert all_floats

    # 4. Print a small sample of the vector to confirm it's not empty
    print(f"Vector sample: {embedding_vector[:5]}...")
    
    print("\n✅ RAG Embedding Integration Test Passed Successfully!")

if __name__ == "__main__":
    # Ensure you have set your GEMINI_API_KEY environment variable
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: Please set the GEMINI_API_KEY environment variable to run this test.")
    else:
        asyncio.run(main())