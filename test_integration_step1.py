# Create this file at: Synapse-Worker/test_integration_step1.py

import asyncio
import os
import sys

# Allow this script to find the 'src' directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from services.real.real_ml import RealMLService

async def main():
    print("🚀 Starting Integration Test: Step 1 (Mock Ingestion Services)\n")

    # Instantiate the main orchestrator service.
    # It will automatically load the mock OCR/STT services.
    service = RealMLService(device="cpu", use_api=False)

    print("\n--- Testing OCR Mock Integration ---")
    # We pass fake base64 data; the mock service will ignore it
    fake_image_data = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    ocr_result = await service.extract_text_from_image(fake_image_data)
    
    print(f"✅ OCR Service Returned: '{ocr_result}'")
    assert "mock extracted text" in ocr_result

    print("\n--- Testing STT Mock Integration ---")
    fake_audio_data = "UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA"
    stt_result = await service.transcribe_audio(fake_audio_data)

    print(f"✅ STT Service Returned: '{stt_result}'")
    assert "mock transcribed text" in stt_result
    
    print("\n✅ Step 1 Integration Test Passed Successfully!")

if __name__ == "__main__":
    # Directly run the async main function without requiring GEMINI_API_KEY
    asyncio.run(main())
