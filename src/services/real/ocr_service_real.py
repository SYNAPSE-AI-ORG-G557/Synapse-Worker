# # FILE: src/services/real/ocr_service_real.py
# import base64
# import io
# import os
# import tempfile
# import cv2
# import pytesseract
# import easyocr
# import torch
# import numpy as np
# import logging
# from PIL import Image
# from transformers import BlipProcessor, BlipForConditionalGeneration, logging as transformers_logging
# from typing import Dict, Any, Optional, Tuple

# log = logging.getLogger(__name__)

# # Suppress verbose output from the transformers library
# transformers_logging.set_verbosity_error()

# class ModelManager:
#     """Manages EAGER loading of resource-intensive AI models."""
#     def __init__(self):
#         self._easyocr_reader: Optional[easyocr.Reader] = None
#         self._blip_processor: Optional[BlipProcessor] = None
#         self._blip_model: Optional[BlipForConditionalGeneration] = None
        
#         # Eagerly load all models when the manager is created.
#         self.load_all_models()

#     def load_all_models(self):
#         """Loads all necessary models at once."""
#         self.get_easyocr_reader()
#         self.get_blip_model()

#     def get_easyocr_reader(self) -> Optional[easyocr.Reader]:
#         if self._easyocr_reader is None:
#             log.info("Initializing EasyOCR reader...")
#             try:
#                 # --- ✅ ADD: Define a persistent cache directory for OCR models ---
#                 # This path is inside the container but will be saved by the Docker volume.
#                 ocr_model_dir = "/code/models/.cache/easyocr/"
#                 os.makedirs(ocr_model_dir, exist_ok=True)
                
#                 # --- 🔁 MODIFIED: Tell EasyOCR to use our persistent directory ---
#                 self._easyocr_reader = easyocr.Reader(
#                     ["en"], 
#                     gpu=torch.cuda.is_available(), 
#                     verbose=False,
#                     model_storage_directory=ocr_model_dir
#                 )
#                 log.info(f"EasyOCR reader initialized successfully. Models are cached in {ocr_model_dir}")
#             except Exception as e:
#                 log.error(f"Failed to initialize EasyOCR: {e}", exc_info=True)
#                 self._easyocr_reader = None
#         return self._easyocr_reader

#     def get_blip_model(self) -> Tuple[Optional[BlipProcessor], Optional[BlipForConditionalGeneration]]:
#         if self._blip_processor is None or self._blip_model is None:
#             log.info("Initializing BLIP image captioning models...")
#             model_name = "Salesforce/blip-image-captioning-base"
#             try:
#                 # NOTE: This will also use the default Hugging Face cache, which can be made persistent.
#                 self._blip_processor = BlipProcessor.from_pretrained(model_name)
#                 self._blip_model = BlipForConditionalGeneration.from_pretrained(model_name)
#                 log.info("BLIP models initialized successfully.")
#             except Exception as e:
#                 log.error(f"Failed to initialize BLIP models: {e}", exc_info=True)
#                 self._blip_processor = None
#                 self._blip_model = None
#         return self._blip_processor, self._blip_model

# # ... (The rest of the file, ImageHandler and RealOCRService, remains exactly the same) ...

# class ImageHandler:
#     """Handles all image processing tasks including OCR and captioning."""
#     def __init__(self, model_manager: ModelManager):
#         self.model_manager = model_manager

#     def _preprocess_image(self, img_array: np.ndarray) -> np.ndarray:
#         gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
        
#         # Deskewing logic
#         coords = np.column_stack(np.where(gray > 0))
#         angle = cv2.minAreaRect(coords)[-1]
#         if angle < -45:
#             angle = -(90 + angle)
#         else:
#             angle = -angle
        
#         (h, w) = gray.shape
#         center = (w // 2, h // 2)
#         M = cv2.getRotationMatrix2D(center, angle, 1.0)
#         deskewed = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        
#         # Denoising and Binarization
#         denoised = cv2.fastNlMeansDenoising(deskewed, h=10)
#         binary = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
#         return binary

#     def run_tesseract(self, img_array: np.ndarray) -> Dict[str, Any]:
#         config = "--oem 3 --psm 6"
#         try:
#             data = pytesseract.image_to_data(img_array, lang="eng", config=config, output_type=pytesseract.Output.DICT)
#             text = " ".join([word for word in data["text"] if word.strip()])
#             conf_list = [float(c) for c in data["conf"] if float(c) > 0]
#             avg_conf = sum(conf_list) / len(conf_list) if conf_list else 0.0
#             return {"text": text, "conf": avg_conf}
#         except Exception as e:
#             log.error(f"Tesseract OCR failed: {e}")
#             return {"text": "", "conf": 0}

#     def run_easyocr(self, img_array: np.ndarray) -> Dict[str, Any]:
#         reader = self.model_manager.get_easyocr_reader()
#         if not reader:
#             return {"text": "EasyOCR not initialized", "conf": 0}
#         try:
#             results = reader.readtext(img_array)
#             if not results:
#                 return {"text": "", "conf": 0.0}
#             texts = [item[1] for item in results]
#             confs = [item[2] for item in results]
#             avg_conf = sum(confs) / len(confs) if confs else 0.0
#             return {"text": " ".join(texts), "conf": avg_conf}
#         except Exception as e:
#             log.error(f"EasyOCR failed: {e}")
#             return {"text": "", "conf": 0}

#     def process_image_array(self, img_array: np.ndarray) -> str:
#         """Processes a cv2 image array and returns the best OCR text."""
#         preprocessed_img = self._preprocess_image(img_array)
#         tess_res = self.run_tesseract(preprocessed_img)
#         easy_res = self.run_easyocr(img_array)
        
#         best_ocr = tess_res if tess_res["conf"] >= easy_res["conf"] else easy_res
#         log.info(f"OCR completed. Winning engine: {'Tesseract' if best_ocr is tess_res else 'EasyOCR'}")
#         return best_ocr.get("text", "")

# class RealOCRService:
#     """Main OCR Service that uses the ImageHandler logic."""
#     def __init__(self):
#         log.info("--- [RealOCRService] Initializing OCR Models via ModelManager ---")
#         self.model_manager = ModelManager()
#         self.image_handler = ImageHandler(self.model_manager)
#         log.info("--- [RealOCRService] OCR Service Ready ---")

#     async def extract_text_from_image(self, image_data: str) -> str:
#         """Decodes a base64 image and processes it using ImageHandler."""
#         try:
#             if "," in image_data:
#                 _, encoded = image_data.split(",", 1)
#             else:
#                 encoded = image_data
            
#             image_bytes = base64.b64decode(encoded)
#             image_array = np.frombuffer(image_bytes, np.uint8)
#             img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

#             if img is None:
#                 raise ValueError("Could not decode image.")

#             log.info("Extracting text with Real OCR Service...")
#             extracted_text = self.image_handler.process_image_array(img)
#             log.info("Text extraction successful.")
            
#             return extracted_text

#         except Exception as e:
#             log.error(f"Error during OCR processing: {e}", exc_info=True)
#             return "Error: Could not process the image."


# ==============================================================================
# Refactored Universal OCR & Document Processing Script
#
# Description:
#   A production-ready script for extracting text and metadata from various
#   document types including images, PDFs, and DOCX files. It features a
#   modular architecture, lazy loading of models for efficiency, and robust
#   error handling.
#
# Key Features:
#   - Modular, Class-Based Architecture
#   - Lazy Loading of AI Models (EasyOCR, BLIP)
#   - Content-Based File Detection (via python-magic)
#   - Advanced Image Preprocessing (Deskewing, Denoising)
#   - Unified PDF Handling (Text and Image Extraction)
#   - Image Captioning
#   - Command-Line Interface for easy integration
#
# System Dependencies:
#   - For Ubuntu/Debian: `sudo apt-get install libmagic1 tesseract-ocr libtesseract-dev`
#   - For macOS (Homebrew): `brew install libmagic tesseract`
#   - For Windows: `pip install python-magic-bin`
#
# Python Dependencies (see requirements.txt):
#   - pytesseract, easyocr, opencv-python-headless, transformers, Pillow,
#   - python-docx, PyMuPDF, python-magic, torch
#
# Usage:
#   python your_script_name.py /path/to/your/file.pdf
# ==============================================================================
# 1. Install System Dependencies
# Tesseract is the OCR engine used by pytesseract
# libmagic is required by the python-magic library for file type detection
# (System dependencies should be installed in the Dockerfile or setup scripts, not here)

# 2. Install Python Libraries
# (Python dependencies should be installed in requirements.txt or setup scripts, not here)

import cv2
import pytesseract
import easyocr
import torch
import io
import os
import fitz  # PyMuPDF
import magic
import numpy as np
import logging
import argparse
import pprint
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from docx import Document
from zipfile import ZipFile
from typing import Dict, Any, Optional, Tuple, List

# --- Setup Basic Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==============================================================================
# Model Management: Lazy Loading for Performance
# ==============================================================================
class ModelManager:
    """Manages lazy loading of resource-intensive AI models."""
    def __init__(self):
        self._easyocr_reader: Optional[easyocr.Reader] = None
        self._blip_processor: Optional[BlipProcessor] = None
        self._blip_model: Optional[BlipForConditionalGeneration] = None

    def get_easyocr_reader(self) -> Optional[easyocr.Reader]:
        """Initializes and returns the EasyOCR reader instance."""
        if self._easyocr_reader is None:
            logging.info("Initializing EasyOCR reader...")
            try:
                self._easyocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
            except Exception as e:
                logging.error(f"Failed to initialize EasyOCR: {e}")
                self._easyocr_reader = None
        return self._easyocr_reader

    def get_blip_model(self) -> Tuple[Optional[BlipProcessor], Optional[BlipForConditionalGeneration]]:
        """Initializes and returns the BLIP processor and model instances."""
        if self._blip_processor is None or self._blip_model is None:
            logging.info("Initializing BLIP image captioning models...")
            model_name = "Salesforce/blip-image-captioning-base"
            try:
                self._blip_processor = BlipProcessor.from_pretrained(model_name)
                self._blip_model = BlipForConditionalGeneration.from_pretrained(model_name)
            except Exception as e:
                logging.error(f"Failed to initialize BLIP models: {e}")
                self._blip_processor = None
                self._blip_model = None
        return self._blip_processor, self._blip_model

# ==============================================================================
# File Type Detection: Content-based approach for robustness
# ==============================================================================
class FileDetector:
    """Detects file type based on content (magic bytes) for reliability."""
    @staticmethod
    def get_file_type(file_path: str) -> str:
        """
        Determines the file type from its content.
        Args:
            file_path: The path to the file.
        Returns:
            A string identifier for the file type (e.g., "image", "pdf").
        """
        try:
            mime_type = magic.from_file(file_path, mime=True)
            if mime_type.startswith('image/'):
                return "image"
            elif mime_type == 'application/pdf':
                return "pdf"
            elif mime_type == 'application/vnd.openxmlformats-officedocument.wordprocessingml.document':
                return "docx"
            elif mime_type == 'text/plain':
                return "txt"
            else:
                logging.warning(f"Unsupported MIME type '{mime_type}' for file {file_path}")
                return "unsupported"
        except Exception as e:
            logging.error(f"Could not determine file type for {file_path}: {e}")
            return "error"

# ==============================================================================
# Handlers: Encapsulating logic for each file type
# ==============================================================================
class BaseHandler:
    """Abstract base class for file processing handlers."""
    def process(self, file_path: str) -> Dict[str, Any]:
        raise NotImplementedError("Each handler must implement the 'process' method.")

class ImageHandler(BaseHandler):
    """Handles all image processing tasks including OCR and captioning."""
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def _preprocess_image(self, img_array: np.ndarray) -> np.ndarray:
        """
        Enhances an image for OCR using deskewing and adaptive thresholding.
        Args:
            img_array: A NumPy array representing the image.
        Returns:
            A preprocessed NumPy array (grayscale, deskewed, binarized).
        """
        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

        # Deskewing
        coords = np.column_stack(np.where(gray > 0))
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        (h, w) = gray.shape
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        deskewed = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        # Denoising and Adaptive Binarization
        denoised = cv2.fastNlMeansDenoising(deskewed, h=10) # Reduced h for less aggressive denoising
        binary = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        return binary

    def run_tesseract(self, img_array: np.ndarray) -> Dict[str, Any]:
        """
        Runs Tesseract OCR on a given image array.
        Args:
            img_array: NumPy array of the image.
        Returns:
            A dictionary containing the extracted text and average confidence.
        """
        config = "--oem 3 --psm 6"
        try:
            data = pytesseract.image_to_data(img_array, lang="eng", config=config, output_type=pytesseract.Output.DICT)
            
            text_list = [word for word in data["text"] if word.strip()]
            text = " ".join(text_list)
            
            conf_list = [float(c) for c in data["conf"] if float(c) > 0]
            avg_conf = sum(conf_list) / len(conf_list) if conf_list else 0.0
            
            return {"text": text, "conf": avg_conf}
        except Exception as e:
            logging.error(f"Tesseract OCR failed: {e}")
            return {"text": f"Tesseract error: {str(e)}", "conf": 0}

    def run_easyocr(self, img_array: np.ndarray) -> Dict[str, Any]:
        """
        Runs EasyOCR on a given image array.
        Args:
            img_array: NumPy array of the image.
        Returns:
            A dictionary containing the extracted text and average confidence.
        """
        reader = self.model_manager.get_easyocr_reader()
        if not reader:
            return {"text": "EasyOCR not initialized", "conf": 0}
        
        try:
            results = reader.readtext(img_array)
            if not results:
                return {"text": "", "conf": 0.0}
            
            texts = [item[1] for item in results]
            confs = [item[2] for item in results]
            avg_conf = sum(confs) / len(confs) if confs else 0.0
            
            return {"text": " ".join(texts), "conf": avg_conf}
        except Exception as e:
            logging.error(f"EasyOCR failed: {e}")
            return {"text": f"EasyOCR error: {str(e)}", "conf": 0}


    def generate_caption(self, file_path: str) -> str:
        """
        Generates a descriptive caption for an image using the BLIP model.
        Args:
            file_path: Path to the image file.
        Returns:
            A string containing the generated caption.
        """
        processor, model = self.model_manager.get_blip_model()
        if not processor or not model:
            return "Captioning model not initialized."
        
        try:
            pil_img = Image.open(file_path).convert("RGB")
            inputs = processor(images=pil_img, return_tensors="pt")
            
            # Generate caption
            output_ids = model.generate(**inputs, max_new_tokens=30)
            caption = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            
            return caption
        except Exception as e:
            logging.error(f"Caption generation failed: {e}")
            return "Error during caption generation."

    def process(self, file_path: str) -> Dict[str, Any]:
        """Main processing logic for image files."""
        try:
            original_img = cv2.imread(file_path)
            if original_img is None:
                raise FileNotFoundError(f"Image not found or could not be read at {file_path}")

            preprocessed_img = self._preprocess_image(original_img)
            
            tess_res = self.run_tesseract(preprocessed_img)
            easy_res = self.run_easyocr(original_img) # EasyOCR often works better on original images
            
            best_ocr = tess_res if tess_res["conf"] >= easy_res["conf"] else easy_res
            caption = self.generate_caption(file_path)
            
            return {
                "type": "image",
                "tesseract_result": tess_res,
                "easyocr_result": easy_res,
                "final_text": best_ocr["text"],
                "image_caption": caption
            }
        except Exception as e:
            logging.error(f"An error occurred while processing image {file_path}: {e}")
            return {"type": "error", "message": str(e)}

class PDFHandler(BaseHandler):
    """Handles text and image extraction from PDF files."""
    def __init__(self, image_handler: ImageHandler):
        self.image_handler = image_handler

    def process(self, file_path: str) -> Dict[str, Any]:
        """Main processing logic for PDF files."""
        full_text_content = []
        try:
            with fitz.open(file_path) as doc:
                for page_num, page in enumerate(doc):
                    # 1. Extract native text
                    text = page.get_text()
                    if text.strip():
                        full_text_content.append(text)
                        continue # Move to next page if text is found

                    # 2. If no text, fallback to OCR on page images
                    logging.info(f"Page {page_num + 1} has no native text. Attempting OCR...")
                    pix = page.get_pixmap()
                    img_bytes = pix.tobytes("png")
                    img_array = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)

                    if img_array is not None:
                        # Use EasyOCR as it's generally better for in-document images
                        ocr_result = self.image_handler.run_easyocr(img_array)
                        if ocr_result["text"].strip():
                            full_text_content.append(ocr_result["text"])
            
            final_text = "\n".join(full_text_content)
            if not final_text.strip():
                return {"type": "pdf", "text": "[No readable text found in PDF]"}
            
            return {"type": "pdf", "text": final_text}
        except Exception as e:
            logging.error(f"An error occurred while processing PDF {file_path}: {e}")
            return {"type": "error", "message": str(e)}

class DocxHandler(BaseHandler):
    """Handles text and embedded image extraction from DOCX files."""
    def __init__(self, image_handler: ImageHandler):
        self.image_handler = image_handler

    def process(self, file_path: str) -> Dict[str, Any]:
        """Main processing logic for DOCX files."""
        try:
            doc = Document(file_path)
            text_blocks = [p.text for p in doc.paragraphs if p.text.strip()]
            
            # If no text paragraphs found, check for images to OCR
            if not text_blocks:
                logging.info("No text found in DOCX paragraphs. Checking for images...")
                image_texts = []
                with ZipFile(file_path) as docx_zip:
                    for item_name in docx_zip.namelist():
                        if item_name.startswith("word/media/"):
                            img_bytes = docx_zip.read(item_name)
                            img_array = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                            if img_array is not None:
                                ocr_result = self.image_handler.run_easyocr(img_array)
                                image_texts.append(ocr_result["text"])
                if image_texts:
                     return {"type": "docx_images_only", "text": "\n".join(image_texts)}

            if text_blocks:
                return {"type": "docx", "text": "\n".join(text_blocks)}
            else:
                return {"type": "docx", "text": "[No text or readable images found]"}
        except Exception as e:
            logging.error(f"An error occurred while processing DOCX {file_path}: {e}")
            return {"type": "error", "message": str(e)}

class TxtHandler(BaseHandler):
    """Handles text extraction from plain text files."""
    def process(self, file_path: str) -> Dict[str, Any]:
        """Main processing logic for TXT files."""
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return {"type": "txt", "text": f.read()}
        except Exception as e:
            logging.error(f"An error occurred while processing TXT {file_path}: {e}")
            return {"type": "error", "message": str(e)}

# ==============================================================================
# Main Orchestrator
# ==============================================================================
class UniversalParser:
    """Main orchestrator that dispatches requests to the correct handler."""
    def __init__(self):
        self.model_manager = ModelManager()
        self.image_handler = ImageHandler(self.model_manager)
        self.pdf_handler = PDFHandler(self.image_handler)
        self.docx_handler = DocxHandler(self.image_handler)
        self.txt_handler = TxtHandler()
        self.detector = FileDetector()
        
        self.handlers: Dict[str, BaseHandler] = {
            "image": self.image_handler,
            "pdf": self.pdf_handler,
            "docx": self.docx_handler,
            "txt": self.txt_handler,
        }

    def process_file(self, file_path: str) -> Dict[str, Any]:
        """
        Detects the file type and routes it to the appropriate handler.
        Args:
            file_path: The path to the file to be processed.
        Returns:
            A dictionary containing the processing results.
        """
        if not os.path.exists(file_path):
             logging.error(f"File not found: {file_path}")
             return {"type": "error", "message": f"File not found: {file_path}"}

        file_type = self.detector.get_file_type(file_path)
        logging.info(f"Detected file type: '{file_type}' for {file_path}")

        handler = self.handlers.get(file_type)
        if handler:
            return handler.process(file_path)
        else:
            return {"type": "unsupported", "message": f"File type '{file_type}' is not supported."}

# ==============================================================================
# Command-Line Execution Block
# ==============================================================================
# ==============================================================================
# Main execution block (MODIFIED FOR GOOGLE COLAB / JUPYTER)
# ==============================================================================
if __name__ == "__main__":
    # 1. Upload a file in the Colab environment
    print("Please upload a file to process:")
    # This part of the code is not directly executable in a standard Python environment
    # as it relies on Google Colab's 'files' object.
    # For a production environment, you would typically pass a file path.
    # Example:
    # file_path = "/path/to/your/file.pdf"
    # if not os.path.exists(file_path):
    #     print(f"\nFile not found: {file_path}")
    #     exit()

    # 2. Set the file_path to the name of the uploaded file
    # This part of the code is not directly executable in a standard Python environment
    # as it relies on Google Colab's 'files' object.
    # For a production environment, you would typically pass a file path.
    # Example:
    # file_path = list(uploaded.keys())[0]
    # print(f"\nProcessing uploaded file: {file_path}")

    # 3. Initialize and run the parser
    universal_parser = UniversalParser()
    # This part of the code is not directly executable in a standard Python environment
    # as it relies on Google Colab's 'files' object.
    # For a production environment, you would typically pass a file path.
    # Example:
    # result = universal_parser.process_file(file_path)

    # 4. Print the final result
    print("\n" + "="*25 + " PARSING RESULT " + "="*25)
    # This part of the code is not directly executable in a standard Python environment
    # as it relies on Google Colab's 'pprint' object.
    # For a production environment, you would typically print the result directly.
    # Example:
    # pprint.pprint(result, width=120, compact=True)
    print("="*68 + "\n")
