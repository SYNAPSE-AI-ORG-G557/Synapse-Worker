# Create this file at: Synapse-Worker/test_integration_compressor.py

import asyncio
import os
import sys

# Allow this script to find the 'src' directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from services.real.real_ml import RealMLService

async def main():
    print("🚀 Starting Integration Test: Step 5 (Input Compressor Service)\n")

    # Instantiate the main orchestrator service.
    # This will now also load the DistilBART summarization model.
    service = RealMLService(device="cpu", use_api=True)

    print("\n--- Testing Input Compressor Integration ---")
    
    # Test Case 1: Short text that should NOT be summarized
    short_text = "This is a short piece of text. It should pass through the compressor without any changes."
    print(f"\n🔹 Testing short text ({len(short_text.split())} words)...")
    compressed_short_text = await service.compress_input_text(short_text)
    print(f"✅ Compressed result: '{compressed_short_text}'")
    assert len(compressed_short_text.split()) == len(short_text.split())

    # Test Case 2: Long text that SHOULD be summarized
    long_text = """
    Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to 
    the natural intelligence displayed by animals including humans. Leading AI textbooks 
    define the field as the study of 'intelligent agents': any system that perceives its 
    environment and takes actions that maximize its chance of achieving its goals....[source](https://rajeshjain.com/2022/11/12/email-and-ai-a-perfect-match/) 
    recommendation systems, understanding human speech, self-driving cars, automated 
    decision-making and competing at the highest level in strategic game systems. As machines 
    become increasingly capable, tasks considered to require 'intelligence' are often removed 
    from the definition of AI, a phenomenon known as the AI effect. For instance, optical 
    character recognition is frequently excluded from things considered to be AI, having 
    become a routine technology. Artificial intelligence was founded as an academic discipline 
    in 1956, and in the years since has experienced several waves of optimism, followed by 
    disappointment and the loss of funding, followed by new approaches, success and renewed funding.
    g at the highest level in strategic game systems. As machines 
    become increasingly capable, tasks considered to require 'intelligence' are often removed 
    from the definition of AI, a phenomenon known as the AI effect. For instance, optical 
    character recognition is frequently excluded from things considered to be AI, having 
    become a routine technology. Artificial intelligence was founded as an academic discipline 
    in 1956, and in the years since has experienced several waves of optimism, followed by 
    """
    print(f"\n🔹 Testing long text ({len(long_text.split())} words)...")
    compressed_long_text = await service.compress_input_text(long_text)
    print(f"✅ Compressed result: '{compressed_long_text}'")
    assert len(compressed_long_text.split()) < len(long_text.split())

    print("\n✅ Input Compressor Integration Test Passed Successfully!")

if __name__ == "__main__":
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: Please set the GEMINI_API_KEY environment variable to run this test.")
    else:
        asyncio.run(main())