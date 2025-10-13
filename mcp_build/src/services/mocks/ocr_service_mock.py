# Create this new file at: Synapse-Worker/src/services/mocks/ocr_service_mock.py

class OCRServiceMock:
    """
    A mock implementation of the OCR service.
    It does not run a real model and instantly returns a hardcoded string
    to simulate the output of the OCR process for development and testing.
    """
    def __init__(self):
        print("--- OCRServiceMock Initialized ---")

    async def extract_text_from_image(self, image_data: str) -> str:
        """
        Simulates performing OCR on an image.
        
        Args:
            image_data (str): A base64 encoded string (ignored in the mock).

        Returns:
            str: A hardcoded string representing fake extracted text.
        """
        print("MOCK OCR: Returning fake text from image.")
        return "This is the mock extracted text from the whiteboard image. Key points are: Q3 Goals, User Engagement, and Launch by August 30th."