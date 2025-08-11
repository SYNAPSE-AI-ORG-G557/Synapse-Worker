import logging

# Set up a logger for this module
logger = logging.getLogger(__name__)

class MockMLService:
    """
    A fake, in-memory simulation of the Machine Learning service.

    This class provides the same methods as the real ML service,
    but returns hardcoded, instantaneous results. This allows us to test
    the application's workflow without making real, slow, or expensive
    API calls to an actual AI model.
    """

    def __init__(self):
        logger.info("🤖 MockMLService initialized.")

    def transcribe_audio(self, audio_data: str) -> str:
        """Simulates transcribing audio data to text."""
        logger.info("MockMLService: Simulating audio transcription...")
        return "This is mocked transcribed text from audio."

    def extract_text_from_image(self, image_data: str) -> str:
        """Simulates performing OCR to extract text from an image."""
        logger.info("MockMLService: Simulating image OCR...")
        return "This is mocked text from an image."

    def synthesize_response_from_context(self, original_query: str, context: list) -> str:
        """
        Simulates an LLM generating a final response based on a query and
        retrieved context.
        """
        logger.info(f"MockMLService: Simulating response synthesis for query: '{original_query}'")
        return "This is a mock synthesized response based on the provided context."