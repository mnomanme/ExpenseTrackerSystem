from typing import List, Dict, Any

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
        if not _OCR_AVAILABLE:
            raise OCRNotAvailable(
                "PaddleOCR not installed or failed to import. Ensure paddlepaddle and paddleocr are installed and libgomp is available."
            )
        self._ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)

    def extract_blocks(self, image_bytes: bytes) -> List[Dict[str, Any]]:
        if not image_bytes: return []
        result = self._ocr.ocr(image_bytes, cls=True)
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