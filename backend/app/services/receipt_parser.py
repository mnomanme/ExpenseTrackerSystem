import re
from typing import List, Dict, Any
import re

# ---------- simple pre-filter for obvious non-item lines ----------
NON_ITEM_REGEXES = [
    r"(?i)^table",
    r"(?i)^check",
    r"(?i)^date",
    r"(?i)^cashier",
    r"(?i)^tel",
    r"(?i)subtotal",
    r"(?i)tax",
    r"(?i)total",
    r"(?i)take home",
]

def looks_like_metadata(text: str) -> bool:
    """Return True if this OCR line is likely *not* a line item."""
    text = (text or "").strip()
    # skip empty lines
    if not text:
        return True
    # skip if it matches any known metadata pattern
    for rx in NON_ITEM_REGEXES:
        if re.search(rx, text):
            return True
    # if no alphabetic character, skip
    if not any(ch.isalpha() for ch in text):
        return True
    # if no numeric character, skip (price / qty usually has digits)
    if not any(ch.isdigit() for ch in text):
        return True
    return False


AMOUNT_RE = re.compile(r"(?:(?:USD)?\$\s*)?([0-9]+(?:\.[0-9]{1,2})?)\b")
QTY_RE = re.compile(r"\b([0-9]+(?:\.[0-9]+)?)\s?(?:x|pcs|pc|kg|g|lbs|units?)\b", re.IGNORECASE)

def group_lines(blocks: List[Dict[str, Any]], y_thresh: int = 12) -> List[List[Dict[str, Any]]]:
    rows: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    last_y = None
    for b in blocks:
        if last_y is None or abs(b["y"] - last_y) <= y_thresh:
            cur.append(b); last_y = b["y"]
        else:
            if cur: rows.append(cur)
            cur = [b]; last_y = b["y"]
    if cur: rows.append(cur)
    return rows

def parse_rows_to_items(rows: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for r in rows:
        r_sorted = sorted(r, key=lambda x: x["x"])
        full_text = " ".join(x["text"] for x in r_sorted)
        if len(full_text) < 3: continue
        amount = None
        for b in reversed(r_sorted):
            m = AMOUNT_RE.search(b["text"].replace(",", ""))
            if m:
                try:
                    amount = float(m.group(1)); break
                except: pass
        desc = full_text
        if amount is not None:
            desc = AMOUNT_RE.sub("", desc, count=1).strip(" -:")
        low = desc.lower()
        if any(kw in low for kw in ["subtotal","total","tax","vat","change","cash","card"]):
            continue
        if amount is None: continue
        qty = None
        mqty = QTY_RE.search(desc)
        if mqty:
            try: qty = float(mqty.group(1))
            except: qty = None
        items.append({"raw": desc.strip(), "amount": amount, "quantity": qty})
    return items