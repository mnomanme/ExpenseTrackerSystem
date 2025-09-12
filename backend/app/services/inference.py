"""Model registry for ONNX sessions and tokenizers.

This module is the single place that knows how to locate model artifacts on
disk, validate them, and expose thin prediction helpers for the routers.
"""

import os, json
from typing import Dict, List, Optional
import onnxruntime as ort
from app.services.infer_utils import ONNXTextClassifier, ONNXTokenClassifier, ONNXLayoutLMv3ReceiptNER
from app.settings import settings

class ModelRegistry:
    """Load and manage ONNX models used by the API.

    The registry reports a structured `status()` payload to help callers
    understand what is loaded and what is missing or failed.
    """
    def __init__(self, models_dir: str = None):
        # Allow overriding via settings; default to container path
        if models_dir is None:
            models_dir = getattr(settings, "models_dir", "/app/models")
        self.models_dir = models_dir
        self._sessions = {}
        self._errors = {}
        self._labels = []
        self._cat = None
        self._ner = None
        self._layout = None
        self._load()

    def _load(self):
        """(Re)load model sessions and collect non-fatal errors.

        Missing models are recorded in `self._errors` so `/models/status` can
        surface actionable messages without hard failing app startup.
        """
        self._sessions.clear()
        self._errors.clear()
        self._labels = []
        self._cat = None
        self._ner = None
        self._layout = None

        labels_path = os.path.join(self.models_dir, "label_map.json")
        if os.path.exists(labels_path):
            with open(labels_path, "r") as f:
                lm = json.load(f)
            self._labels = [k for k,_ in sorted(lm.items(), key=lambda kv: kv[1])] if isinstance(lm, dict) else list(lm)
        else:
            self._errors["label_map"] = "Missing"

        cat_onnx = os.path.join(self.models_dir, "item_categorizer.onnx")
        cat_tok = os.path.join(self.models_dir, "tokenizer_categorizer", "tokenizer.json")
        if os.path.exists(cat_onnx) and os.path.exists(cat_tok):
            try:
                self._cat = ONNXTextClassifier(cat_onnx, os.path.join(self.models_dir, "tokenizer_categorizer"), self._labels)
                self._sessions["item_categorizer"] = self._cat.sess
            except Exception as e:
                self._errors["item_categorizer"] = f"Failed: {e}"
        else:
            self._errors["item_categorizer"] = "Missing model or tokenizer"

        ner_onnx = os.path.join(self.models_dir, "chat_ner.onnx")
        ner_tok = os.path.join(self.models_dir, "tokenizer_ner", "tokenizer.json")
        ner_labels_path = os.path.join(self.models_dir, "tokenizer_ner", "labels.txt")
        ner_labels = ["O","B-AMOUNT","I-AMOUNT","B-CURRENCY","I-CURRENCY","B-DATE","I-DATE","B-MERCHANT","I-MERCHANT","B-ITEM","I-ITEM"]
        if os.path.exists(ner_labels_path):
            with open(ner_labels_path,"r") as f:
                ner_labels = [l.strip() for l in f if l.strip()]
        if os.path.exists(ner_onnx) and os.path.exists(ner_tok):
            try:
                self._ner = ONNXTokenClassifier(ner_onnx, os.path.join(self.models_dir, "tokenizer_ner"), ner_labels)
                self._sessions["chat_ner"] = self._ner.sess
            except Exception as e:
                self._errors["chat_ner"] = f"Failed: {e}"
        else:
            self._errors["chat_ner"] = "Missing model or tokenizer"

        # Try load LayoutLMv3 receipt NER (image + OCR boxes)
        # Look in common roots for the ONNX and tokenizer dir
        lay_onnx = None
        lay_tok_dir = None
        search_roots = [self.models_dir]
        parent = os.path.dirname(self.models_dir.rstrip("/")) or "/"
        if os.path.exists(parent):
            search_roots.append(parent)
        if "/app" not in search_roots and os.path.exists("/app"):
            search_roots.append("/app")
        # Add CWD as a last resort for local dev
        cwd = os.getcwd()
        if cwd not in search_roots and os.path.exists(cwd):
            search_roots.append(cwd)

        # direct candidates under models_dir
        cand_onnx = os.path.join(self.models_dir, "layoutlmv3_token_classification.onnx")
        cand_tok = os.path.join(self.models_dir, "tokenizer_receipt_ner")
        cand_proc = os.path.join(self.models_dir, "layoutlmv3_processor")
        if os.path.exists(cand_onnx):
            lay_onnx = cand_onnx
        if os.path.exists(os.path.join(cand_tok, "tokenizer.json")):
            lay_tok_dir = cand_tok

        # walk across roots if not found
        if lay_onnx is None or lay_tok_dir is None:
            for root0 in search_roots:
                for root, dirs, files in os.walk(root0):
                    if lay_onnx is None and "layoutlmv3_token_classification.onnx" in files:
                        lay_onnx = os.path.join(root, "layoutlmv3_token_classification.onnx")
                        # tokenizer dir likely sibling
                        sibling_tok = os.path.join(root, "tokenizer_receipt_ner")
                        if os.path.exists(os.path.join(sibling_tok, "tokenizer.json")):
                            lay_tok_dir = sibling_tok
                    if lay_onnx and lay_tok_dir:
                        break
                if lay_onnx and lay_tok_dir:
                    break

        if lay_onnx and lay_tok_dir:
            try:
                self._layout = ONNXLayoutLMv3ReceiptNER(
                    lay_onnx,
                    lay_tok_dir,
                    processor_name=("microsoft/layoutlmv3-base")
                )
                self._sessions["layoutlmv3_receipt_ner"] = self._layout.sess
            except Exception as e:
                self._errors["layoutlmv3_receipt_ner"] = f"Failed: {e}"
        else:
            self._errors["layoutlmv3_receipt_ner"] = (
                "Missing ONNX or tokenizer. Expected files under MODELS_DIR: "
                f"{self.models_dir}/layoutlmv3_token_classification.onnx and {self.models_dir}/tokenizer_receipt_ner/tokenizer.json."
            )

    def reload(self):
        """Reload models from disk (used by admin endpoint)."""
        self._load()
        return self.status()

    def status(self):
        """Return a serializable summary of current model state."""
        return {
            "models_dir": self.models_dir,
            "loaded": list(self._sessions.keys()),
            "errors": self._errors,
            "num_labels": len(self._labels),
        }

    def ready(self) -> bool:
        # Full readiness: classifier + chat NER present
        return (self._cat is not None) and (self._ner is not None) and (len(self._labels) > 0)

    def classifier_ready(self) -> bool:
        return (self._cat is not None) and (len(self._labels) > 0)

    def layout_ready(self) -> bool:
        return self._layout is not None

    def labels(self): return self._labels
    def classify_topk(self, text: str, k: int = 3):
        """Predict top-k categories using ONNX + `label_map.json` mapping."""
        if not self._cat or not self._labels:
            return []
        # run ONNX classifier
        topk_raw = self._cat.predict_topk(text, k=k)
        out = []
        for idx, prob in topk_raw:
            # idx is an integer (label ID) - map back to label using _labels list
            try:
                label = self._labels[int(idx)]
            except Exception:
                label = "Other"
            out.append((label, prob))
        return out
    def ner_entities(self, text: str): return self._ner.predict_entities(text)  # type: ignore

    def receipt_entities_from_image(self, image_bytes: bytes, ocr_blocks: List[dict], max_length: int = 512):
        if not self._layout:
            return []
        return self._layout.predict_entities_from_image(image_bytes, ocr_blocks, max_length=max_length)

registry_singleton = ModelRegistry(models_dir=settings.models_dir)
