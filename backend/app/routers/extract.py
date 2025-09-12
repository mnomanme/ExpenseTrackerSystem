"""Extraction routes.

/v1/extract/receipt accepts a multipart image and returns structured items.
When available, a layout-aware model is used; otherwise OCR+heuristics apply.
"""

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Body, Request
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from app.settings import settings
from app.services.inference import registry_singleton
from app.services.infer_utils import bind_items
from app.services.infer_utils import _safe_float, _is_special_text
from app.services.ocr import OCRService, OCRNotAvailable
from app.services.receipt_parser import group_lines, looks_like_metadata, parse_rows_to_items
import re
import dateparser

router = APIRouter(tags=["extract"])

def _merge_adjacent_items(entities):
    """Merge successive ITEM tokens (for text NER)."""
    merged = []
    buf = None
    def flush():
        nonlocal buf
        if buf:
            buf["text"] = buf["text"].replace(" ##", "").strip()
            merged.append(buf)
            buf = None
    for e in entities:
        if e["label"] != "ITEM":
            flush()
            merged.append(e)
            continue
        if buf is None:
            buf = {"label": "ITEM", "text": e["text"]}
        else:
            buf["text"] += " " + e["text"]
    flush()
    return merged

def _bind_items_to_amounts(entities):
    """Greedily bind item tokens to the next amount token.

    This is only used for the chat/text endpoint; receipt images use a
    separate binder via LayoutLM or OCR-based parsing.
    """
    items = [e for e in entities if e["label"] == "ITEM"]
    amounts = [e for e in entities if e["label"] == "AMOUNT"]
    merchant = next((e["text"] for e in entities if e["label"] == "MERCHANT"), None)
    date_val = next((e["text"] for e in entities if e["label"] == "DATE"), None)
    date_iso = None
    if date_val:
        dt = dateparser.parse(date_val)
        if dt:
            date_iso = dt.date().isoformat()

    used = [False]*len(amounts)
    def _next_amt():
        for i,a in enumerate(amounts):
            if not used[i]:
                used[i] = True
                return a["text"]
        return None

    out = []
    for it in items:
        amt_raw = _next_amt()
        if amt_raw:
            m = re.search(r"\$?\s*([0-9]+(?:\.[0-9]{1,2})?)", amt_raw)
            val = float(m.group(1)) if m else 0.0
        else:
            val = 0.0
        out.append({"raw": it["text"], "amount": val, "merchant": merchant, "date": date_iso})
    return out

def _map_layout_labels_to_generic(entities: List[dict]) -> List[dict]:
    """
    Map dataset-specific LayoutLMv3 labels (e.g., CORD categories) to generic
    labels expected by the binder (ITEM/AMOUNT). Best-effort mapping.
    """
    item_hints = {
        "menu.nm", "menu.name", "menu.desc", "name", "desc", "item", "product",
        "void_menu.nm"
    }
    amount_hints = {
        "menu.price", "menu.sum", "menu.subtotal", "menu.amount", "menu.amt",
        "menu.total", "price", "amount", "total", "subtotal", "void_menu.price",
        "sub_total.subtotal_price", "sub_total.tax_price", "total.total_price"
    }
    out: List[dict] = []
    for e in entities:
        lab = (e.get("label") or "").strip()
        low = lab.lower()
        mapped = lab
        if low in item_hints:
            mapped = "ITEM"
        elif low in amount_hints:
            mapped = "AMOUNT"
        ne = dict(e)
        ne["label"] = mapped
        out.append(ne)
    return out

def _clean_token_text(t: str) -> str:
    """Normalize tokenized text artifacts (e.g., RoBERTa 'Ġ' markers) and spacing."""
    if not t:
        return ""
    # Replace byte-BPE leading-space marker with a real space
    t = t.replace("Ġ", " ")
    # Collapse multiple spaces and trim
    t = " ".join(t.split())
    return t


class CategorySuggestion(BaseModel):
    category: str
    confidence: float = Field(ge=0.0, le=1.0)

class LineItem(BaseModel):
    raw: str
    quantity: Optional[float] = Field(default=None, ge=0)
    unit_price: Optional[float] = Field(default=None, ge=0)
    amount: float = Field(ge=0)
    category_suggestions: List[CategorySuggestion] = []

class AggregatedItem(BaseModel):
    category: str
    amount: float = Field(ge=0)

class ReceiptResponse(BaseModel):
    request_id: str
    source_type: Literal["receipt_image"]
    merchant: Optional[str] = None
    date_detected: Optional[str] = None
    line_items: List[LineItem]
    aggregated: Optional[List[AggregatedItem]] = None
    image_discarded: bool = True

class TextExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    assume_missing_date: Optional[str] = Field(default="today")
    aggregate: Optional[Literal["per_item","per_category"]] = "per_category"

class TextResponse(BaseModel):
    request_id: str
    source_type: Literal["free_text"]
    line_items: List[LineItem]
    aggregated: Optional[List[AggregatedItem]] = None

def _aggregate(items: List[LineItem]) -> List[AggregatedItem]:
    buckets = {}
    for it in items:
        cat = it.category_suggestions[0].category if it.category_suggestions else "Miscellaneous"
        buckets[cat] = buckets.get(cat, 0.0) + it.amount
    return [AggregatedItem(category=k, amount=round(v,2)) for k,v in buckets.items()]

def _weak_items_from_blocks(blocks: List[dict]) -> List[dict]:
    """Permissive fallback: treat any OCR row with a price-like numeric tail as an item (must have decimals)."""
    rows = group_lines(blocks)
    out: List[dict] = []
    # Require decimals (avoid times/integers) and skip metadata-like rows
    amt_rx = re.compile(r"([€£¥₹$]?\s*[0-9]{1,3}(?:[,\s][0-9]{3})*\.[0-9]{2}|[€£¥₹$]?\s*[0-9]+\.[0-9]{2})")
    for r in rows:
        r_sorted = sorted(r, key=lambda x: x["x"])
        full_text = " ".join((x.get("text") or "").strip() for x in r_sorted if (x.get("text") or "").strip())
        if len(full_text) < 2:
            continue
        low_all = full_text.lower()
        if any(k in low_all for k in ("subtotal","total","tax","vat","change","cash","card","check","date","tel","pax","cashier","only","authentic","recipe","pkgs")):
            continue
        matches = list(amt_rx.finditer(full_text))
        if not matches:
            continue
        m = matches[-1]
        amt_raw = m.group(0)
        amt_norm = re.sub(r"[^0-9.,]", "", amt_raw).replace(",", "")
        try:
            val = float(amt_norm)
        except Exception:
            continue
        desc = (full_text[:m.start()] + full_text[m.end():]).strip(" -:•|")
        low = desc.lower()
        if any(k in low for k in ("subtotal","total","tax","vat","change","cash","card")):
            continue
        if not desc:
            desc = full_text.strip()
        out.append({"raw": desc, "amount": val, "quantity": None})
    return out

@router.post("/extract/receipt", response_model=ReceiptResponse)
async def extract_receipt(
    request: Request,
    image: UploadFile = File(...),
    aggregate: Literal["per_item","per_category"] = Form("per_category"),
    currency: str = Form("USD")
):
    contents = await image.read(); await image.close()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")

    # Enforce max upload size
    try:
        max_bytes = int(settings.max_image_mb) * 1024 * 1024
    except Exception:
        max_bytes = 10 * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File too large (>{settings.max_image_mb} MB)")

    # We only strictly require the classifier; the receipt NER uses LayoutLM if available
    if not registry_singleton.classifier_ready():
        raise HTTPException(status_code=501, detail="Item categorizer model not loaded yet; upload ONNX models and tokenizers.")

    # OCR first (we need blocks for LayoutLM inputs)
    try:
        ocr = OCRService(lang=settings.ocr_lang)
    except OCRNotAvailable as e:
        raise HTTPException(status_code=501, detail=str(e))

    blocks = ocr.extract_blocks(contents)
    if not blocks:
        return ReceiptResponse(request_id="inference-receipt-001", source_type="receipt_image",
                               merchant=None, date_detected=None, line_items=[], aggregated=[], image_discarded=True)

    line_items: List[LineItem] = []
    merchant: Optional[str] = None
    date_iso: Optional[str] = None

    used_layout = False
    if registry_singleton.layout_ready():
        # Use LayoutLMv3 ONNX to get entities directly from image + OCR boxes
        entities = registry_singleton.receipt_entities_from_image(contents, blocks)
        entities = _map_layout_labels_to_generic(entities)
        bound = bind_items(entities)
        # derive merchant/date once
        merchant = next((b.get("merchant") for b in bound if b.get("merchant")), None)
        date_iso = next((b.get("date") for b in bound if b.get("date")), None)
        for b in bound:
            raw_clean = _clean_token_text(b.get("raw", ""))
            if looks_like_metadata(raw_clean):
                continue
            top3 = registry_singleton.classify_topk(b["raw"], k=3)
            sugg = [CategorySuggestion(category=c, confidence=round(prob,4)) for c, prob in top3]
            amt = _safe_float(b.get("amount"), 0.0)
            # Skip zero-amount rows that also look like metadata/noise
            if amt <= 0.0 and len(raw_clean) < 3:
                continue
            line_items.append(LineItem(raw=raw_clean or b.get("raw",""), quantity=None, unit_price=None,
                                       amount=round(amt,2), category_suggestions=sugg))
        used_layout = True
    else:
        # Fallback: legacy parser without manual header/footer filtering
        rows = group_lines(blocks)
        parsed = parse_rows_to_items(rows)
        for p in parsed:
            top3 = registry_singleton.classify_topk(p["raw"], k=3)
            sugg = [CategorySuggestion(category=c, confidence=round(prob,4)) for c, prob in top3]
            line_items.append(LineItem(raw=p["raw"], quantity=p.get("quantity"), unit_price=None,
                                       amount=round(float(p["amount"]),2), category_suggestions=sugg))

    # Always compute OCR-parse as an alternative and pick the more plausible set.
    rows = group_lines(blocks)
    parsed_ocr = parse_rows_to_items(rows)
    if not parsed_ocr and used_layout and not line_items:
        parsed_ocr = _weak_items_from_blocks(blocks)

    def to_line_items(parsed_list: List[dict]) -> List[LineItem]:
        out: List[LineItem] = []
        for p in parsed_list:
            top3 = registry_singleton.classify_topk(p.get("raw", ""), k=3)
            sugg = [CategorySuggestion(category=c, confidence=round(prob,4)) for c, prob in top3]
            amt_val = _safe_float(p.get("amount"), 0.0)
            out.append(LineItem(raw=p.get("raw", ""), quantity=p.get("quantity"), unit_price=None,
                                amount=round(float(amt_val),2), category_suggestions=sugg))
        return out

    ocr_items = to_line_items(parsed_ocr) if parsed_ocr else []

    # Heuristic choice: if OCR found 2+ items or more than layout did, prefer OCR.
    if ocr_items and (len(ocr_items) >= 2 or len(ocr_items) > len(line_items)):
        line_items = ocr_items

    aggregated = _aggregate(line_items) if aggregate == "per_category" else None
    return ReceiptResponse(
        request_id="inference-receipt-001",
        source_type="receipt_image",
        merchant=merchant,
        date_detected=date_iso,
        line_items=line_items,
        aggregated=aggregated,
        image_discarded=True,
    )

@router.post("/extract/text", response_model=TextResponse)
async def extract_text(req: TextExtractRequest = Body(...)):
    if not registry_singleton.ready():
        raise HTTPException(status_code=501, detail="Models not loaded yet; upload ONNX models and tokenizers.")

    entities = registry_singleton.ner_entities(req.text)
    entities = _merge_adjacent_items(entities)
    bound = _bind_items_to_amounts(entities)
    line_items: List[LineItem] = []
    for b in bound:
        top3 = registry_singleton.classify_topk(b["raw"], k=3)
        sugg = [CategorySuggestion(category=c, confidence=round(p,4)) for c,p in top3]
        amt = _safe_float(b.get("amount"), 0.0)
        line_items.append(LineItem(raw=b["raw"], quantity=None, unit_price=None, amount=round(amt,2), category_suggestions=sugg))

    aggregated = _aggregate(line_items) if req.aggregate == "per_category" else None
    return TextResponse(request_id="inference-text-001", source_type="free_text", line_items=line_items, aggregated=aggregated)
