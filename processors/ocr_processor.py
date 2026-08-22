"""
processors/ocr_processor.py - OCR text extraction from video frames.

Supports multiple OCR backends:
  - EasyOCR  (recommended, best accuracy)
  - Tesseract
  - PaddleOCR

Includes frame preprocessing for dark-themed content (code editors, etc.)
"""

import cv2
import numpy as np
from typing import Dict
from config import OCR_ENGINE


class OCRProcessor:
    """Extract text from video frames using an available OCR engine."""

    def __init__(self, engine: str = None):
        self.engine = engine or OCR_ENGINE
        self.reader = None
        self._initialize_engine()

    @staticmethod
    def _gpu_available() -> bool:
        """Whether a CUDA device is actually usable right now.

        OCR was pinned to the CPU, which is safe but costly: it is the step
        that dominates corpus preparation, measured at roughly 85 minutes
        for one ten minute video. Asking torch instead means the machine
        that has a GPU uses it and the machine that does not is unaffected,
        with no setting to remember either way.

        A CPU-only build of torch answers False here, so installing the
        CUDA build is the only thing needed to switch this on.
        """
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _initialize_engine(self):
        use_gpu = self._gpu_available()
        if self.engine == "easyocr":
            import easyocr
            self.reader = easyocr.Reader(["en"], gpu=use_gpu)
        elif self.engine == "paddleocr":
            from paddleocr import PaddleOCR
            self.reader = PaddleOCR(use_angle_cls=True, lang="en",
                                    use_gpu=use_gpu)

    def extract_text(self, image_path: str) -> Dict:
        """Return dict with keys: text, confidence, word_count, has_text."""
        empty = {"text": "", "confidence": 0, "word_count": 0, "has_text": False}
        if self.engine is None:
            return empty
        try:
            handler = {
                "easyocr": self._extract_with_easyocr,
                "tesseract": self._extract_with_tesseract,
                "paddleocr": self._extract_with_paddleocr,
            }.get(self.engine)
            return handler(image_path) if handler else empty
        except Exception as e:
            print(f"OCR error: {e}")
            return empty

    def extract_text_from_array(self, frame: np.ndarray) -> Dict:
        """In-memory OCR (no disk I/O). Used for periodic text-change checks
        during frame extraction, where speed matters and we don't want to
        write/delete a temp file on every check.

        Currently optimized for EasyOCR (readtext accepts ndarrays directly).
        Falls back to a no-op for other engines so the caller stays simple.
        """
        empty = {"text": "", "confidence": 0, "word_count": 0, "has_text": False}
        if self.engine is None or self.reader is None:
            return empty
        try:
            if self.engine == "easyocr":
                # EasyOCR readtext can accept a numpy array directly
                results = self.reader.readtext(frame)
                return self._parse_easyocr_results(results, confidence_threshold=0.3)
            # For other engines, in-memory path not implemented — return empty
            # so the caller falls back to scene-detection-only behaviour
            return empty
        except Exception as e:
            print(f"In-memory OCR error: {e}")
            return empty

    def _is_dark_frame(self, image_path: str) -> bool:
        """Check if a frame has a dark background (code editors, terminals, etc.)."""
        try:
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return False
            mean_brightness = np.mean(img)
            return mean_brightness < 100  # Dark if average pixel < 100 (out of 255)
        except Exception:
            return False

    def _preprocess_frame(self, image_path: str) -> str:
        """
        Preprocess a dark frame for better OCR:
        1. Convert to grayscale
        2. Invert colors (dark→light, light→dark)
        3. Apply CLAHE contrast enhancement
        4. Apply slight blur to reduce noise

        Returns path to preprocessed image (temp file).
        """
        try:
            img = cv2.imread(image_path)
            if img is None:
                return image_path

            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Invert: dark background → light background
            inverted = cv2.bitwise_not(gray)

            # CLAHE contrast enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(inverted)

            # Light blur to reduce noise
            enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)

            # Save preprocessed frame as temp file
            preprocessed_path = image_path.replace(".png", "_ocr_preprocessed.png")
            cv2.imwrite(preprocessed_path, enhanced)
            return preprocessed_path

        except Exception:
            return image_path

    def _extract_with_easyocr(self, image_path: str) -> Dict:
        """Extract text with EasyOCR. Auto-preprocesses dark frames."""
        # First try on original frame
        results = self.reader.readtext(image_path)
        text_result = self._parse_easyocr_results(results, confidence_threshold=0.3)

        # If no text found and frame is dark, try with preprocessing
        if not text_result["has_text"] and self._is_dark_frame(image_path):
            preprocessed = self._preprocess_frame(image_path)
            if preprocessed != image_path:
                results2 = self.reader.readtext(preprocessed)
                text_result2 = self._parse_easyocr_results(results2, confidence_threshold=0.2)

                # Clean up temp file
                import os
                if os.path.exists(preprocessed):
                    os.remove(preprocessed)

                # Use preprocessed result if it found more text
                if text_result2["word_count"] > text_result["word_count"]:
                    return text_result2

        return text_result

    def _parse_easyocr_results(self, results: list, confidence_threshold: float = 0.3) -> Dict:
        """Parse EasyOCR results with a given confidence threshold."""
        if not results:
            return {"text": "", "confidence": 0, "word_count": 0, "has_text": False}

        texts, confidences = [], []
        for _bbox, text, confidence in results:
            if confidence > confidence_threshold:
                texts.append(text)
                confidences.append(confidence)

        full_text = " ".join(texts)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0
        return {
            "text": full_text,
            "confidence": avg_conf,
            "word_count": len(full_text.split()),
            "has_text": len(full_text.strip()) > 0,
        }

    def _extract_with_tesseract(self, image_path: str) -> Dict:
        import pytesseract
        from PIL import Image as PILImage

        img = PILImage.open(image_path)
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)

        texts, confidences = [], []
        for i, conf in enumerate(data["conf"]):
            if int(conf) > 30:
                text = data["text"][i].strip()
                if text:
                    texts.append(text)
                    confidences.append(int(conf))

        full_text = " ".join(texts)
        avg_conf = sum(confidences) / len(confidences) / 100 if confidences else 0
        return {
            "text": full_text,
            "confidence": avg_conf,
            "word_count": len(full_text.split()),
            "has_text": len(full_text.strip()) > 0,
        }

    def _extract_with_paddleocr(self, image_path: str) -> Dict:
        result = self.reader.ocr(image_path, cls=True)
        if not result or not result[0]:
            return {"text": "", "confidence": 0, "word_count": 0, "has_text": False}

        texts, confidences = [], []
        for line in result[0]:
            text, confidence = line[1][0], line[1][1]
            if confidence > 0.3:
                texts.append(text)
                confidences.append(confidence)

        full_text = " ".join(texts)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0
        return {
            "text": full_text,
            "confidence": avg_conf,
            "word_count": len(full_text.split()),
            "has_text": len(full_text.strip()) > 0,
        }
