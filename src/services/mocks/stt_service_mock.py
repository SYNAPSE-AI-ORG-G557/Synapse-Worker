# Create this new file at: Synapse-Worker/src/services/mocks/stt_service_mock.py

class STTServiceMock:
    """
    A mock implementation of the Speech-to-Text (STT) service.
    It instantly returns a hardcoded string to simulate audio transcription.
    """
    def __init__(self):
        print("--- STTServiceMock Initialized ---")

    async def transcribe_audio(self, audio_data: str) -> str:
        """
        Simulates performing STT on an audio file.
        
        Args:
            audio_data (str): A base64 encoded string (ignored in the mock).

        Returns:
            str: A hardcoded string representing a fake audio transcription.
        """
        print("MOCK STT: Returning fake transcription from audio.")
        return "This is the mock transcribed text from the audio file. The client confirmed the project deadline."