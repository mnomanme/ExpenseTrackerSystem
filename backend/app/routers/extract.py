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

    if registry_singleton.layout_ready():
        # Use LayoutLMv3 ONNX to get entities directly from image + OCR boxes
        entities = registry_singleton.receipt_entities_from_image(contents, blocks)
        bound = bind_items(entities)
        # derive merchant/date once
        merchant = next((b.get("merchant") for b in bound if b.get("merchant")), None)
        date_iso = next((b.get("date") for b in bound if b.get("date")), None)
        for b in bound:
            top3 = registry_singleton.classify_topk(b["raw"], k=3)
            sugg = [CategorySuggestion(category=c, confidence=round(prob,4)) for c, prob in top3]
            amt = _safe_float(b.get("amount"), 0.0)
            line_items.append(LineItem(raw=b["raw"], quantity=None, unit_price=None, amount=round(amt,2), category_suggestions=sugg))
    else:
        # Fallback: legacy parser without manual header/footer filtering
        rows = group_lines(blocks)
        parsed = parse_rows_to_items(rows)
        for p in parsed:
            top3 = registry_singleton.classify_topk(p["raw"], k=3)
            sugg = [CategorySuggestion(category=c, confidence=round(prob,4)) for c, prob in top3]
            line_items.append(LineItem(raw=p["raw"], quantity=p.get("quantity"), unit_price=None,
                                       amount=round(float(p["amount"]),2), category_suggestions=sugg))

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

    print("[DEBUG] text:", req.text)
    entities = registry_singleton.ner_entities(req.text)
    entities = _merge_adjacent_items(entities)
    print("[DEBUG] NER entities:", entities)
    bound = _bind_items_to_amounts(entities)
    print("[DEBUG] Bound items:", bound)
    line_items: List[LineItem] = []
    for b in bound:
        top3 = registry_singleton.classify_topk(b["raw"], k=3)
        sugg = [CategorySuggestion(category=c, confidence=round(p,4)) for c,p in top3]
        amt = _safe_float(b.get("amount"), 0.0)
        line_items.append(LineItem(raw=b["raw"], quantity=None, unit_price=None, amount=round(amt,2), category_suggestions=sugg))

    aggregated = _aggregate(line_items) if req.aggregate == "per_category" else None
    return TextResponse(request_id="inference-text-001", source_type="free_text", line_items=line_items, aggregated=aggregated)