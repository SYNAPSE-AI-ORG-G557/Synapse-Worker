# Create this file at: Synapse-Worker/test_integration_nlu_mock.py

import asyncio
import os
import sys

# Allow this script to find the 'src' directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from services.real.real_ml import RealMLService

async def main():
    print("🚀 Starting Integration Test: Step 6 (Mock NLU Service)\n")

    # Instantiate the main orchestrator service.
    # We pass use_api=False because we are not testing the LLM in this step.
    service = RealMLService(device="cpu", use_api=False)

    print("\n--- Testing NLU Mock Integration ---")
    
    test_text = "What is the project deadline?"
    print(f"🔹 Input Text: '{test_text}'")
    
    # Call the main NLU method on the orchestrator
    nlu_result = await service.determine_intent_and_entities(test_text)
    
    print(f"✅ NLU Service Returned: {nlu_result}")
    
    # Assert that the mock service returned the correct hardcoded intent
    assert nlu_result.get("intent") == "retrieve information"

    print("\n✅ NLU Mock Integration Test Passed Successfully!")

if __name__ == "__main__":
    asyncio.run(main())