"""Low-level ONNX wrappers and helper utilities.

Contains minimal, dependency-light wrappers around exported ONNX models
and tokenizers, plus utilities used by the routers to post-process
inference outputs (merging tokens, simple binding, etc.).
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer, LayoutLMv3Processor
import re, dateparser
from PIL import Image
import io


class ONNXTextClassifier:
    """Simple ONNX text classifier wrapper returning top-k label indices.

    The `ModelRegistry` maps returned indices back to human-readable labels
    based on `label_map.json` ordering.
    """
    def __init__(self, onnx_path: str, tokenizer_dir: str, id2label: List[str]):
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
        self.id2label = id2label

        # Validate output size matches labels when possible
        try:
            dummy = self.tok("hello", return_tensors="np")
            outs = self.sess.run(None, {
                "input_ids": dummy["input_ids"],
                "attention_mask": dummy.get("attention_mask", np.ones_like(dummy["input_ids"], dtype=np.int64)),
            })
            logits = None
            # Prefer output named 'logits', else first
            out_names = [o.name for o in self.sess.get_outputs()]
            if "logits" in out_names:
                logits = self.sess.run(["logits"], {
                    "input_ids": dummy["input_ids"],
                    "attention_mask": dummy.get("attention_mask", np.ones_like(dummy["input_ids"], dtype=np.int64)),
                })[0]
            else:
                logits = outs[0]
            num_labels = logits.shape[-1]
            if self.id2label and num_labels != len(self.id2label):
                raise ValueError(f"Classifier head dim {num_labels} != labels length {len(self.id2label)}")
        except Exception:
            # Allow to bubble up via registry error handling
            raise

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(x)
        return e / np.sum(e, axis=-1, keepdims=True)

    def predict_topk(self, text: str, k: int = 3) -> List[Tuple[str, float]]:
        enc = self.tok(
            text,
            return_tensors="np",
            padding="max_length",
            truncation=True,
            max_length=128,
        )
        feeds = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc.get("attention_mask", np.ones_like(enc["input_ids"], dtype=np.int64)),
        }
        out_names = [o.name for o in self.sess.get_outputs()]
        if "logits" in out_names:
            logits = self.sess.run(["logits"], feeds)[0]
        else:
            logits = self.sess.run(None, feeds)[0]
        probs = self._softmax(logits)[0]
        top_idx = np.argsort(-probs)[:k].tolist()
        return [(int(i), float(probs[i])) for i in top_idx]

class ONNXTokenClassifier:
    """Token-level NER wrapper for conversational text inputs."""
    def __init__(self, onnx_path: str, tokenizer_dir: str, id2label: List[str]):
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        # Use the same tokenizer class used in training/export (e.g., DistilBERT)
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
        self.id2label = id2label

        # Validate output dimension
        try:
            # quick dry run to inspect logits dim
            dummy = self.tok("hello", return_tensors="np")
            logits = self.sess.run(["logits"], {
                "input_ids": dummy["input_ids"],
                "attention_mask": dummy.get("attention_mask", np.ones_like(dummy["input_ids"], dtype=np.int64))
            })[0]
            num_labels = logits.shape[-1]
            if num_labels != len(self.id2label):
                raise ValueError(f"NER head dim {num_labels} != labels.txt length {len(self.id2label)}")
        except Exception:
            # Bubble up later via registry error
            raise

    def predict_entities(self, text: str) -> List[Dict[str, Any]]:
        """Run token classification and return merged entity spans.

        Special tokens and artifacts are filtered out; `ITEM` tokens are de-
        wordpieced (`##`) and adjacent `ITEM` tokens merged for downstream
        binding.
        """
        enc = self.tok(
            text,
            return_tensors="np",
            padding="max_length",
            truncation=True,
            max_length=128,
            is_split_into_words=False
        )
        # Token list for visualization (fast tokenizer provides .tokens() via ._tokenizer)
        tokens = self.tok.convert_ids_to_tokens(enc["input_ids"][0].tolist())

        # Prefer mask from tokenizer; fall back to zeros
        st_mask = enc.get("special_tokens_mask", None)
        if st_mask is None:
            # build using special tokens map
            specials = set(self.tok.all_special_ids)
            st_mask = [[1 if tid in specials else 0 for tid in enc["input_ids"][0].tolist()]]
        st_mask = st_mask[0]

        logits = self.sess.run(["logits"], {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"]
        })[0][0]  # [seq, labels]
        pred_ids = logits.argmax(axis=-1).tolist()
        labels = [self.id2label[i] for i in pred_ids[:len(tokens)]]

        def is_special(tok: str, mask_val: int) -> bool:
            if mask_val == 1:
                return True
            if tok in ("[CLS]", "[SEP]", "[PAD]"):
                return True
            return (len(tok) >= 3 and tok[0] == "[" and tok[-1] == "]")
        entities: List[Dict[str, Any]] = []
        cur: Optional[Dict[str, Any]] = None
        for tok, lab, m in zip(tokens, labels, st_mask):
            if is_special(tok, m):
                if cur:
                    entities.append(cur)
                    cur = None
                continue

            if lab.startswith("B-"):
                if cur:
                    entities.append(cur)
                cur = {"label": lab[2:], "text": tok, "tokens": [tok]}
            elif lab.startswith("I-") and cur and cur["label"] == lab[2:]:
                if tok.startswith("##"):
                    cur["text"] += tok[2:]
                else:
                    cur["text"] += " " + tok
                cur["tokens"].append(tok)
            else:
                if cur:
                    entities.append(cur)
                    cur = None

        if cur:
            entities.append(cur)

        entities = _merge_adjacent_items(entities)

        cleaned = []
        for e in entities:
            t = (e.get("text") or "").strip()
            if _is_special_text(t):
                continue
            cleaned.append(e)
        return cleaned

class ONNXLayoutLMv3ReceiptNER:
    """
    ONNX wrapper for LayoutLMv3 token classification on receipts.
    Builds inputs from an image and OCR blocks (text + pixel boxes),
    runs the ONNX session, and returns merged entities similar to text NER.
    """
    def __init__(self, onnx_path: str, tokenizer_dir: str, processor_name: str = "microsoft/layoutlmv3-base"):
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        # Load tokenizer from exported tokenizer dir (contains tokenizer.json and labels.txt)
        tok = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
        # Load image processor from a base checkpoint (image normalization/size)
        base_proc = LayoutLMv3Processor.from_pretrained(processor_name)
        # Ensure OCR is disabled since we provide boxes explicitly
        try:
            base_proc.image_processor.apply_ocr = False
        except Exception:
            pass
        # Recompose processor with our tokenizer to ensure consistency
        self.processor = LayoutLMv3Processor(image_processor=base_proc.image_processor, tokenizer=tok)

        # Load labels
        labels_path = f"{tokenizer_dir.rstrip('/')}/labels.txt"
        with open(labels_path, "r", encoding="utf-8") as f:
            self.id2label = [l.strip() for l in f if l.strip()]

        # Quick dry run to validate output dim
        # Build a tiny fake sample with no words (processor can handle empty lists)
        img = Image.new("RGB", (224, 224), color=(255, 255, 255))
        # Double-disable apply_ocr on the recomposed processor too (some versions copy by reference, others by value)
        try:
            self.processor.image_processor.apply_ocr = False
        except Exception:
            pass
        enc = self.processor(
            images=img,
            text=[""],
            boxes=[[0, 0, 1, 1]],
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="np",
        )
        logits = self.sess.run(["logits"], {
            "input_ids": enc["input_ids"],
            "bbox": enc["bbox"],
            "attention_mask": enc["attention_mask"],
            "pixel_values": enc["pixel_values"],
        })[0]
        num_labels = logits.shape[-1]
        if num_labels != len(self.id2label):
            raise ValueError(f"LayoutLMv3 NER head dim {num_labels} != labels.txt length {len(self.id2label)}")

    @staticmethod
    def _to_1000(box: Dict[str, float] | Dict[str, int] | Any, W: int, H: int) -> List[int]:
        # Expect {x,y,w,h}; clamp to [0,1000]
        x = int(box.get("x", 0)); y = int(box.get("y", 0)); w = int(box.get("w", 0)); h = int(box.get("h", 0))
        x2 = x + w; y2 = y + h
        def clip(v, lo, hi):
            return max(lo, min(hi, v))
        xmin = clip(int(round(1000.0 * x / max(1, W))), 0, 1000)
        ymin = clip(int(round(1000.0 * y / max(1, H))), 0, 1000)
        xmax = clip(int(round(1000.0 * x2 / max(1, W))), 0, 1000)
        ymax = clip(int(round(1000.0 * y2 / max(1, H))), 0, 1000)
        # Ensure proper ordering
        xmin, xmax = (xmin, xmax) if xmin <= xmax else (xmax, xmin)
        ymin, ymax = (ymin, ymax) if ymin <= ymax else (ymax, ymin)
        return [xmin, ymin, xmax, ymax]

    def predict_entities_from_image(self, image_bytes: bytes, ocr_blocks: List[Dict[str, Any]], max_length: int = 512) -> List[Dict[str, Any]]:
        """Run LayoutLMv3 ONNX on an image + OCR blocks and return entity spans."""
        if not image_bytes or not ocr_blocks:
            return []
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        W, H = image.size

        # Use OCR lines as words; if needed, can be improved to word-level later
        words: List[str] = []
        boxes: List[List[int]] = []
        for b in ocr_blocks:
            t = (b.get("text") or "").strip()
            if not t:
                continue
            words.append(t)
            boxes.append(self._to_1000(b, W, H))

        if not words:
            return []

        try:
            self.processor.image_processor.apply_ocr = False
        except Exception:
            pass
        enc = self.processor(
            images=image,
            text=words,
            boxes=boxes,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="np",
        )

        feeds = {
            "input_ids": enc["input_ids"],
            "bbox": enc["bbox"],
            "attention_mask": enc["attention_mask"],
            "pixel_values": enc["pixel_values"],
        }
        (logits,) = self.sess.run(["logits"], feeds)
        pred_ids = logits.argmax(axis=-1)[0].tolist()

        tokens = self.processor.tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
        attn = enc["attention_mask"][0].tolist()

        # Construct special tokens mask if not provided
        specials = set(self.processor.tokenizer.all_special_ids)
        st_mask = [1 if tid in specials else 0 for tid in enc["input_ids"][0].tolist()]

        labels = [self.id2label[i] for i in pred_ids[:len(tokens)]]

        def is_special(tok: str, mask_val: int) -> bool:
            if mask_val == 1:
                return True
            if tok in ("[CLS]", "[SEP]", "[PAD]"):
                return True
            return (len(tok) >= 3 and tok[0] == "[" and tok[-1] == "]")

        entities: List[Dict[str, Any]] = []
        cur: Optional[Dict[str, Any]] = None
        for tok, lab, m in zip(tokens, labels, st_mask):
            # respect attention mask as well
            if m == 1:
                if cur:
                    entities.append(cur)
                    cur = None
                continue
            if tok in self.processor.tokenizer.all_special_tokens:
                if cur:
                    entities.append(cur)
                    cur = None
                continue
            if lab.startswith("B-"):
                if cur:
                    entities.append(cur)
                cur = {"label": lab[2:], "text": tok, "tokens": [tok]}
            elif lab.startswith("I-") and cur and cur["label"] == lab[2:]:
                if tok.startswith("##"):
                    cur["text"] += tok[2:]
                else:
                    cur["text"] += " " + tok
                cur["tokens"].append(tok)
            else:
                if cur:
                    entities.append(cur)
                    cur = None
        if cur:
            entities.append(cur)

        # Merge and clean
        entities = _merge_adjacent_items(entities)
        cleaned = []
        for e in entities:
            t = (e.get("text") or "").strip()
            if _is_special_text(t):
                continue
            cleaned.append(e)
        return cleaned

def _safe_float(x, default=0.0):
    """Best-effort float conversion with default on failure."""
    try:
        if x is None:
            return default
        return float(x)
    except (TypeError, ValueError):
        return default
    
def _is_special_text(t: str) -> bool:
    """Heuristic check for special token text such as [CLS]/[SEP]."""
    t = (t or "").strip()
    if t in {"[CLS]", "[SEP]", "[PAD]"}:
        return True
    return (len(t) >= 2 and t[0] == "[" and t[-1] == "]")

def _merge_adjacent_items(entities):
    """Merge consecutive ITEM entities into a single span."""
    merged = []
    buf = None

    def flush():
        nonlocal buf
        if buf:
            text = buf["text"].replace(" ##", "")  # dewordpiece "wal ##mart" -> "walmart"
            buf["text"] = " ".join(text.split())
            merged.append(buf)
            buf = None

    for e in entities:
        if e.get("label") != "ITEM":
            flush()
            merged.append(e)
            continue
        if buf is None:
            buf = {"label": "ITEM", "text": e.get("text", "")}
        else:
            buf["text"] += " " + e.get("text", "")
    flush()
    return merged


def bind_items(entities):
    """
    Greedy binding: for each ITEM (in order), take the next unused AMOUNT if
    available; else first unused anywhere. Also return first MERCHANT/DATE if
    present. This is intentionally simple and fast; routers add extra guards.
    """
    # De-dup and keep order
    items = [e for e in entities if e["label"] == "ITEM"]
    amts  = [e for e in entities if e["label"] == "AMOUNT"]
    merch = next((e["label"] == "MERCHANT" and e["text"] or None for e in entities if e["label"] == "MERCHANT"), None)
    date_text = next((e["text"] for e in entities if e["label"] == "DATE"), None)
    date_iso = None
    if date_text:
        dt = dateparser.parse(date_text)
        if dt:
            date_iso = dt.date().isoformat()

    used = [False]*len(amts)
    out = []

    def _nearest_amount(after_idx):
        # find first unused amount after index
        for j in range(after_idx+1, len(entities)):
            if entities[j]["label"] == "AMOUNT":
                k = amts.index(entities[j])
                if not used[k]:
                    used[k] = True
                    return amts[k]["text"]
        # otherwise first unused anywhere
        for k in range(len(amts)):
            if not used[k]:
                used[k] = True
                return amts[k]["text"]
        return None

    # map entity → index for proximity
    pos = {id(e): i for i, e in enumerate(entities)}

    for it in items:
        amt_text = _nearest_amount(pos[id(it)]) if amts else None
        amt_val = None
        if amt_text:
            m = re.search(r"\$?\s*([0-9]+(?:\.[0-9]{1,2})?)", amt_text.replace(",", ""))
            if m:
                amt_val = float(m.group(1))
        out.append({
            "raw": it["text"],
            "amount": amt_val,   # can be None → we’ll make it 0.0 at aggregation
            "merchant": merch.lower() if merch else None,
            "date": date_iso
        })
    return out
