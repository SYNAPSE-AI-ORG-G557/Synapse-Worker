import base64
import io
import os
import tempfile
import cv2
import pytesseract
import easyocr
import torch
import fitz  # PyMuPDF
import magic
import numpy as np
import logging
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from docx import Document
from zipfile import ZipFile
from typing import Dict, Any, Optional, Tuple, List

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ModelManager:
    """Manages lazy loading of resource-intensive AI models."""
    def __init__(self):
        self._easyocr_reader: Optional[easyocr.Reader] = None
        self._blip_processor: Optional[BlipProcessor] = None
        self._blip_model: Optional[BlipForConditionalGeneration] = None

    def get_easyocr_reader(self) -> Optional[easyocr.Reader]:
        if self._easyocr_reader is None:
            logging.info("Initializing EasyOCR reader...")
            try:
                self._easyocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
            except Exception as e:
                logging.error(f"Failed to initialize EasyOCR: {e}")
                self._easyocr_reader = None
        return self._easyocr_reader

    def get_blip_model(self) -> Tuple[Optional[BlipProcessor], Optional[BlipForConditionalGeneration]]:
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

class FileDetector:
    @staticmethod
    def get_file_type(file_path: str) -> str:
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

class BaseHandler:
    def process(self, file_path: str) -> Dict[str, Any]:
        raise NotImplementedError("Each handler must implement the 'process' method.")

class ImageHandler(BaseHandler):
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def _preprocess_image(self, img_array: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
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
        denoised = cv2.fastNlMeansDenoising(deskewed, h=10)
        binary = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        return binary

    def run_tesseract(self, img_array: np.ndarray) -> Dict[str, Any]:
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
        processor, model = self.model_manager.get_blip_model()
        if not processor or not model:
            return "Captioning model not initialized."
        try:
            pil_img = Image.open(file_path).convert("RGB")
            inputs = processor(images=pil_img, return_tensors="pt")
            output_ids = model.generate(**inputs, max_new_tokens=30)
            caption = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            return caption
        except Exception as e:
            logging.error(f"Caption generation failed: {e}")
            return "Error during caption generation."

    def process(self, file_path: str) -> Dict[str, Any]:
        try:
            original_img = cv2.imread(file_path)
            if original_img is None:
                raise FileNotFoundError(f"Image not found or could not be read at {file_path}")
            preprocessed_img = self._preprocess_image(original_img)
            tess_res = self.run_tesseract(preprocessed_img)
            easy_res = self.run_easyocr(original_img)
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
    def __init__(self, image_handler: ImageHandler):
        self.image_handler = image_handler
    def process(self, file_path: str) -> Dict[str, Any]:
        full_text_content = []
        try:
            with fitz.open(file_path) as doc:
                for page_num, page in enumerate(doc):
                    text = page.get_text()
                    if text.strip():
                        full_text_content.append(text)
                        continue
                    logging.info(f"Page {page_num + 1} has no native text. Attempting OCR...")
                    pix = page.get_pixmap()
                    img_bytes = pix.tobytes("png")
                    img_array = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                    if img_array is not None:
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
    def __init__(self, image_handler: ImageHandler):
        self.image_handler = image_handler
    def process(self, file_path: str) -> Dict[str, Any]:
        try:
            doc = Document(file_path)
            text_blocks = [p.text for p in doc.paragraphs if p.text.strip()]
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
    def process(self, file_path: str) -> Dict[str, Any]:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return {"type": "txt", "text": f.read()}
        except Exception as e:
            logging.error(f"An error occurred while processing TXT {file_path}: {e}")
            return {"type": "error", "message": str(e)}

class UniversalParser:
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

class RealOCRService:
    def __init__(self):
        self.parser = UniversalParser()

    async def extract_text_from_image(self, image_data: str) -> str:
        # Decode base64 image and save to a temp file
        if "," in image_data:
            _, encoded = image_data.split(",", 1)
        else:
            encoded = image_data
        image_bytes = base64.b64decode(encoded)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name
        try:
            result = self.parser.process_file(tmp_path)
        finally:
            os.remove(tmp_path)
        if result.get("type") == "image":
            return result.get("final_text", "")
        elif result.get("type") == "error":
            return f"Error: {result.get('message', '')}"
        else:
            return str(result)