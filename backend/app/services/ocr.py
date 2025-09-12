"""OCR service using PaddleOCR, decoding bytes via OpenCV.

`extract_blocks` returns lightweight blocks of text with x/y/w/h useful for
both LayoutLMv3 inputs and simple row grouping.
"""

from typing import List, Dict, Any

import numpy as np  # type: ignore
import cv2  # type: ignore

try:
    from paddleocr import PaddleOCR  # type: ignore
    _OCR_AVAILABLE = True
except Exception as e:
    PaddleOCR = None
    _OCR_AVAILABLE = False

class OCRNotAvailable(Exception):
    pass

class OCRService:
    def __init__(self, lang: str = "en"):
        """Create a PaddleOCR instance for given language.

        Note: When running outside Docker, make sure required native libs are
        present (e.g., `libgomp`, OpenCV runtime).
        """
        if not _OCR_AVAILABLE:
            raise OCRNotAvailable(
                "PaddleOCR not installed or failed to import. Ensure paddlepaddle and paddleocr are installed and libgomp is available."
            )
        self._ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)

    def extract_blocks(self, image_bytes: bytes) -> List[Dict[str, Any]]:
        """Decode bytes and run OCR, returning sorted text blocks.

        Blocks are sorted top-to-bottom, then left-to-right for easier downstream
        line grouping.
        """
        if not image_bytes:
            return []

        # Decode bytes into an OpenCV image (BGR)
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return []

        # Run OCR on ndarray image
        result = self._ocr.ocr(img, cls=True)
        blocks: List[Dict[str, Any]] = []
        for page in result:
            for line in page:
                (box, (text, conf)) = line
                x_coords = [int(pt[0]) for pt in box]; y_coords = [int(pt[1]) for pt in box]
                x, y = min(x_coords), min(y_coords)
                w, h = max(x_coords) - x, max(y_coords) - y
                blocks.append({"text": text, "x": x, "y": y, "w": w, "h": h, "conf": float(conf)})
        blocks.sort(key=lambda b: (b["y"], b["x"]))
        return blocks
