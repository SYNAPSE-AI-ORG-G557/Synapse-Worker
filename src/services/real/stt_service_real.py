# import base64
# import io
# import whisper
# import torch  # ✨ ADD THIS IMPORT
# import numpy as np
# import soundfile as sf
# import logging

# log = logging.getLogger(__name__)

# class RealSTTService:
#     """
#     A real implementation of the Speech-to-Text (STT) service.
#     """
#     def __init__(self):
#         """
#         Loads the Whisper model into memory, explicitly setting the device.
#         """
#         log.info("--- [RealSTTService] Initializing Whisper STT Model ---")
#         try:
#             # ✨ FIX: Determine the correct device and pass it to Whisper
#             device = "cuda" if torch.cuda.is_available() else "cpu"
#             log.info(f"Loading Whisper model onto device: {device}")
#             self.model = whisper.load_model("small", device=device)
#             log.info("--- [RealSTTService] Whisper STT Model Loaded ---")
#         except Exception as e:
#             log.error(f"Failed to load Whisper model: {e}", exc_info=True)
#             self.model = None

#     async def transcribe_audio(self, audio_data: str) -> str:
#         """
#         Transcribes audio from a base64 encoded string using Whisper.
#         """
#         if not self.model:
#             return "Error: STT model is not available."
            
#         try:
#             if "," in audio_data:
#                 _, encoded = audio_data.split(",", 1)
#             else:
#                 encoded = audio_data
#             audio_bytes = base64.b64decode(encoded)
            
#             audio_io = io.BytesIO(audio_bytes)
#             data, samplerate = sf.read(audio_io)
            
#             # This is a common and safe way to handle audio data for Whisper
#             # It converts any audio format to a single-channel (mono) float32 array
#             if data.ndim > 1:
#                 data = np.mean(data, axis=1) # Average channels to mono
#             if data.dtype != np.float32:
#                 data = data.astype(np.float32)

#             log.info("Transcribing audio with Whisper...")
#             # Using transcribe directly is fine; no need for the "translate" task for general STT
#             result = self.model.transcribe(data)
#             transcribed_text = result.get("text", "")
            
#             log.info("Transcription successful.")
#             return transcribed_text

#         except Exception as e:
#             log.error(f"Error during STT processing: {e}", exc_info=True)
#             return "Error: Could not process the audio."

# 1. Install necessary libraries quietly
pip install -q git+https://github.com/openai/whisper.git
pip install -q soundfile ffmpeg-python

# 2. Import all required modules
import whisper
import zipfile
import os
import re
from google.colab import files

# 3. Load the Whisper model
# Model options: tiny, base, small, medium, large. "small" is a good balance.
try:
    model = whisper.load_model("small")
    print("Whisper model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")

# 4. Upload and process the audio file
audio_path = None
try:
    uploaded = files.upload()
    file_name = list(uploaded.keys())[0]

    # Check if the uploaded file is a zip archive
    if file_name.endswith('.zip'):
        print(f"Extracting '{file_name}'...")
        with zipfile.ZipFile(file_name, 'r') as zip_ref:
            zip_ref.extractall("extracted_audio")
        
        # Find the first audio file in the extracted contents
        for root, dirs, extracted_files in os.walk("extracted_audio"):
            for file in extracted_files:
                if file.endswith(('.wav', '.mp3', '.m4a', '.ogg', '.flac')):
                    audio_path = os.path.join(root, file)
                    print(f"Found audio file: {audio_path}")
                    break
            if audio_path:
                break
        
        if not audio_path:
            print("Error: No audio file found within the zip archive.")

    else:
        # Assume the uploaded file is an audio file
        audio_path = file_name
        print(f"Uploaded audio file: {audio_path}")

except Exception as e:
    print(f"An error occurred during file upload: {e}")


# 5. Transcribe the audio if a path was found
if audio_path:
    try:
        print("Starting transcription... (This may take a moment)")
        
        # Perform transcription, explicitly setting the language to English
        # Remove language="en" to enable automatic language detection
        result = model.transcribe(audio_path, language="en", fp16=False)

        # Get the raw text
        raw_text = result["text"]

        # Use regular expressions to format text into paragraphs
        # This adds two newlines after sentences ending in '.', '?', or '!'
        formatted_text = re.sub(r'([.?!])\s+', r'\1\n\n', raw_text.strip())

        print("\n=== TRANSCRIPTION START ===")
        print(formatted_text)
        print("=== TRANSCRIPTION END ===")

    except Exception as e:
        print(f"An error occurred during transcription: {e}")