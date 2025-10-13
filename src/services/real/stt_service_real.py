import base64
import io
import whisper
import torch
import numpy as np
import soundfile as sf
import logging

log = logging.getLogger(__name__)

class RealSTTService:
    """
    A real implementation of the Speech-to-Text (STT) service.
    """
    def __init__(self):
        """
        Loads the Whisper model into memory, explicitly setting the device.
        """
        log.info("--- [RealSTTService] Initializing Whisper STT Model ---")
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            log.info(f"Loading Whisper model onto device: {device}")
            self.model = whisper.load_model("small", device=device)
            log.info("--- [RealSTTService] Whisper STT Model Loaded ---")
        except Exception as e:
            log.error(f"Failed to load Whisper model: {e}", exc_info=True)
            self.model = None

    async def transcribe_audio(self, audio_data: str) -> str:
        """
        Transcribes audio from a base64 encoded string using Whisper.
        """
        if not self.model:
            return "Error: STT model is not available."
        try:
            if "," in audio_data:
                _, encoded = audio_data.split(",", 1)
            else:
                encoded = audio_data
            audio_bytes = base64.b64decode(encoded)
            audio_io = io.BytesIO(audio_bytes)
            data, samplerate = sf.read(audio_io)
            if data.ndim > 1:
                data = np.mean(data, axis=1) # Average channels to mono
            if data.dtype != np.float32:
                data = data.astype(np.float32)
            log.info("Transcribing audio with Whisper...")
            result = self.model.transcribe(data)
            transcribed_text = result.get("text", "")
            log.info("Transcription successful.")
            return transcribed_text
        except Exception as e:
            log.error(f"Error during STT processing: {e}", exc_info=True)
            return "Error: Could not process the audio."