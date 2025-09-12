"""Prepare synthetic/ingested datasets for chat NER training.

Reads (optional) CORD/SROIE resources when present, otherwise generates
synthetic rows. Produces CONLL files under data/processed/.
"""

import os, json, re, random, glob, pathlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Resolve dataset roots robustly to match actual on-disk structure
def _first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return paths[0]

# Your tree shows data/raw/cord/CORD/ and data/raw/sroie/SROIE2019/
# Prefer those if present, otherwise fall back to the parent folder.
CORD_DIR = _first_existing([
    ROOT / "data" / "raw" / "cord" / "CORD",
    ROOT / "data" / "raw" / "cord",
])
SROIE_DIR = _first_existing([
    ROOT / "data" / "raw" / "sroie" / "SROIE2019",
    ROOT / "data" / "raw" / "sroie",
])
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

LABELS = ["O","B-AMOUNT","I-AMOUNT","B-DATE","I-DATE","B-MERCHANT","I-MERCHANT","B-ITEM","I-ITEM"]
(LABELS_PATH := PROC / "labels.txt").write_text("\n".join(LABELS))

AMT_RE = re.compile(r"\$?\s?([0-9]+(?:\.[0-9]{1,2})?)")
MERCHANT_VOCAB = ["Walmart","Target","Costco","7-Eleven","Local Mart","Uber","DoorDash","Aldi","Tesco","Carrefour"]
DATE_WORDS = ["today","yesterday","last night","last week","on 2025-07-10","on 7/10","this morning"]

def conll_write(path, samples):
    """Write token/label pairs to a simple two-column CONLL format."""
    with open(path, "w", encoding="utf-8") as f:
        for toks, labs in samples:
            for t,l in zip(toks, labs):
                f.write(f"{t} {l}\n")
            f.write("\n")

def simple_tokenize(text):
    """Crude tokenizer matching amounts, words, and punctuation as separate tokens."""
    # Split $ and numbers separately; keep words & punctuation distinct
    return re.findall(
        r"\$|[0-9]+(?:\.[0-9]{1,2})|[A-Za-z][A-Za-z0-9\-]*|##[A-Za-z]+|[^\sA-Za-z0-9]",
        text
    )

def tag_span(tokens, start_idx, end_idx, prefix):
    """Apply BIO tags to a token span in place (helper for data gen)."""
    # apply B-/I- tags for range [start_idx, end_idx)
    tags = ["O"] * len(tokens)
    for i in range(start_idx, end_idx):
        tags[i] = ("B-" if i == start_idx else "I-") + prefix
    return tags

def merge_tags(base, new):
    """Merge two BIO tag sequences, preferring non-O tags from `new`."""
    # prefer non-O from new
    return [n if n != "O" else b for b,n in zip(base,new)]

def try_ingest_cord():
    """
    Ingest CORD v1 JSONs from .../CORD/{train,dev,test}/json/*.json.
    Reconstruct line-items by grouping 'valid_line' entries via group_id and mapping categories:
    - item name from: menu.nm (or menu.name/menu.desc fallback)
    - amount from: menu.price (or menu.sum/menu.subtotal/menu.amount fallback)
    Returns: [{"item": str, "amount": str, "merchant": Optional[str], "date": Optional[str}], ...]
    """
    import json, re
    from collections import defaultdict

    # locate split json dirs
    json_roots = []
    for split in ("train", "dev", "test"):
        jdir = CORD_DIR / split / "json"
        if jdir.exists():
            json_roots.append(jdir)

    items = []
    if not json_roots:
        return items

    # helpers
    PRICE_FIELDS = ("menu.price", "menu.sum", "menu.subtotal", "menu.amount", "menu.amt", "menu.total", "price")
    NAME_FIELDS  = ("menu.nm", "menu.name", "menu.desc", "name", "desc")
    AMT_RE = re.compile(r"\$?\s?([0-9]+(?:\.[0-9]{1,2})?)")

    def words_to_text(words):
        # join tokens in reading order; in your sample each element has a single 'text'
        # keep it simple: just " ".join([w["text"] for w in words if w.get("text")])
        return " ".join([str(w.get("text","")).strip() for w in (words or []) if str(w.get("text","")).strip()])

    def first_present(d, keys):
        for k in keys:
            if k in d and d[k]:
                return d[k]
        return None

    for root in json_roots:
        for jp in root.glob("*.json"):
            try:
                data = json.loads(jp.read_text())
            except Exception:
                continue

            vlines = data.get("valid_line") or []
            if not isinstance(vlines, list) or not vlines:
                continue

            # Optional header hints (very dataset-dependent; keep best-effort)
            merchant = first_present(data, ("store_name", "store", "merchant", "company", "branch_name"))
            date     = first_present(data, ("date", "purchase_date", "datetime", "issue_date"))

            # group by group_id -> {category: "joined text"}
            groups = defaultdict(dict)
            for row in vlines:
                gid = row.get("group_id")
                cat = row.get("category")
                wtxt = words_to_text(row.get("words", []))
                if gid is None or not cat:
                    continue
                if not wtxt:
                    continue
                # keep the longest text per category (some rows duplicate/overlap)
                prev = groups[gid].get(cat, "")
                groups[gid][cat] = wtxt if len(wtxt) >= len(prev) else prev

            # build items from groups
            for gid, cols in groups.items():
                name = first_present(cols, NAME_FIELDS)
                amt  = first_present(cols, PRICE_FIELDS)
                # sometimes price fields contain junk; extract a number if present
                if amt:
                    m = AMT_RE.search(str(amt).replace(",", ""))
                    amt_str = m.group(1) if m else None
                else:
                    amt_str = None

                if name and amt_str:
                    items.append({
                        "item": str(name),
                        "amount": str(amt_str),
                        "merchant": merchant,
                        "date": date
                    })

    return items

def try_ingest_sroie():
    # Expect simple key-value .txt files or JSON lines with fields
    items = []
    # JSON lines variant
    for jp in SROIE_DIR.glob("**/*.json"):
        try:
            data = json.loads(jp.read_text())
        except Exception:
            continue
        merchant = data.get("company") or data.get("merchant")
        date = data.get("date")
        total = data.get("total")
        if total:
            items.append({"item": "purchase", "amount": str(total), "merchant": merchant, "date": date})
    # Key-Value text variant: lines like "company: Walmart"
    for tp in SROIE_DIR.glob("**/*.txt"):
        try:
            lines = [ln.strip() for ln in tp.read_text(errors="ignore").splitlines() if ln.strip()]
        except Exception:
            continue
        merchant, date, total = None, None, None
        for ln in lines:
            low = ln.lower()
            if low.startswith("company") or "company" in low or "merchant" in low or "name" in low:
                parts = ln.split(":",1)
                if len(parts)==2: merchant = parts[1].strip()
            if "date" in low:
                parts = ln.split(":",1)
                if len(parts)==2: date = parts[1].strip()
            if "total" in low or "amount" in low:
                m = AMT_RE.search(ln)
                if m: total = m.group(1)
        if total:
            items.append({"item": "purchase", "amount": str(total), "merchant": merchant, "date": date})
    return items

def to_chat_samples(rows, limit=None):
    """Create simple chat-style sentences and tags from item rows."""
    # rows: dicts with keys item, amount, merchant?, date?
    OUT = []
    cnt = 0
    for r in rows:
        if limit and cnt >= limit: break
        item = str(r.get("item","")).strip()
        amount = str(r.get("amount","")).strip()
        merchant = (r.get("merchant") or "").strip()
        date = (r.get("date") or random.choice(DATE_WORDS))
        if not item or not amount:
            continue
        # normalize amount to $X.YY if possible
        m = AMT_RE.search(amount.replace(",",""))
        if not m: 
            continue
        if not merchant and random.random() < 0.6:
            merchant = random.choice(MERCHANT_VOCAB)

        date = (r.get("date") or random.choice(DATE_WORDS))
        amount_norm = f"${float(m.group(1)):.2f}"
        merchant_part = f" at {merchant}" if merchant else ""
        sent = f"Bought {item} for {amount_norm}{merchant_part} {date}".strip()
        toks = simple_tokenize(sent)
        tags = ["O"] * len(toks)

        # --- tag AMOUNT robustly ---
        amt_idxs = []
        for i, t in enumerate(toks):
            # $ then number
            if t == "$" and i+1 < len(toks) and re.fullmatch(r"[0-9]+(?:\.[0-9]{1,2})?", toks[i+1]):
                amt_idxs.append((i, i+2))  # [i, i+2) covers "$" and number
                break
            # or a single token like "$6" or "$6.00"
            if re.fullmatch(r"\$[0-9]+(?:\.[0-9]{1,2})?", t):
                amt_idxs.append((i, i+1))
                break
        # apply tags if found
        for s, e in amt_idxs:
            for j in range(s, e):
                tags[j] = "B-AMOUNT" if j == s else "I-AMOUNT"

        # --- MERCHANT: only if it appears right after "at" ---
        if merchant:
            m_toks = simple_tokenize(merchant)
            try:
                at_idx = toks.index("at")
            except ValueError:
                at_idx = -1
            if at_idx != -1 and at_idx + len(m_toks) <= len(toks):
                ok = True
                for k, mt in enumerate(m_toks):
                    lhs = re.sub(r'^\W+|\W+$','', toks[at_idx+1+k]).lower()
                    rhs = re.sub(r'^\W+|\W+$','', mt).lower()
                    if lhs != rhs:
                        ok = False; break
                if ok:
                    for k in range(len(m_toks)):
                        j = at_idx + 1 + k
                        if re.sub(r'^\W+|\W+$','', toks[j]):
                            tags[j] = "B-MERCHANT" if k == 0 else "I-MERCHANT"

        # tag DATE (naive: if 'yesterday'/'today'/'on' segments exist)
        for i,t in enumerate(toks):
            low = t.lower()
            if low in {"today","yesterday"}:
                tags[i] = "B-DATE"
            if low == "on":
                if i+1 < len(toks):
                    tags[i] = "B-DATE"; tags[i+1] = "I-DATE"
        STOP = {"a","an","the"}
        # tag ITEM (after 'Bought' up to 'for')
        try:
            b_idx = toks.index("Bought")
        except ValueError:
            b_idx = 0
        try:
            f_idx = toks.index("for")
        except ValueError:
            f_idx = max(1, len(toks)-1)
        first_item = True
        for i in range(b_idx+1, max(b_idx+2, f_idx)):
            core = re.sub(r'^\W+|\W+$','', toks[i]).lower()
            if not core or core in STOP:
                continue
            if tags[i] == "O":
                tags[i] = "B-ITEM" if first_item else "I-ITEM"
        first_item = False

        # Convert orphan I-* to B-* at span starts (BIO repair)
        for i in range(len(tags)):
            if tags[i].startswith("I-") and (i == 0 or tags[i-1] == "O" or tags[i-1][2:] != tags[i][2:]):
                tags[i] = "B-" + tags[i][2:]

        OUT.append((toks, tags))
        cnt += 1
    return OUT

def synth(seed=777, n=4000):
    """Generate synthetic item rows for bootstrapping when datasets are absent."""
    random.seed(seed)
    items = ["eggs","toilet cleaner","rice 3kg","detergent","bread","apples","coffee beans","shampoo","toothpaste","burger meal"]
    merchants = ["Walmart","Target","Costco","7-Eleven","Local Mart","Uber","DoorDash"]
    OUT = []
    for _ in range(n):
        item = random.choice(items)
        amount = f"${random.randint(1,30)}.{random.randint(0,99):02d}"
        merch = random.choice(merchants)
        date = random.choice(DATE_WORDS)
        row = {"item": item, "amount": amount, "merchant": merch, "date": date}
        OUT.append(row)
    return OUT

def main():
    """Entry point: prepare data, split train/val/test, and write CONLL files."""
    rows = []
    cord_rows = try_ingest_cord()
    sroie_rows = try_ingest_sroie()

    if cord_rows:
        print(f"[prep] Ingested CORD rows: {len(cord_rows)}")
        rows.extend(cord_rows)
    else:
        print("[prep] No CORD detected; skipping.")

    if sroie_rows:
        print(f"[prep] Ingested SROIE rows: {len(sroie_rows)}")
        rows.extend(sroie_rows)
    else:
        print("[prep] No SROIE detected; skipping.")

    if not rows:
        print("[prep] Using synthetic rows (no public datasets present).")
        rows = synth(n=1000)

    # Build chat-style labeled sentences
    samples = to_chat_samples(rows, limit=2000)
    random.shuffle(samples)
    n = len(samples)
    train = samples[: int(n*0.8)]
    val   = samples[int(n*0.8): int(n*0.9)]
    test  = samples[int(n*0.9):]

    conll_write(PROC / "chat_ner_train.conll", train)
    conll_write(PROC / "chat_ner_val.conll", val)
    conll_write(PROC / "chat_ner_test.conll", test)
    print(f"[prep] wrote {len(train)} train, {len(val)} val, {len(test)} test")

if __name__ == "__main__":
    main()
