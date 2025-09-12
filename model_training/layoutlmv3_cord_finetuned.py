#!/usr/bin/env python3
"""Fine-tune LayoutLMv3 on CORD for receipt token classification.

Assumes CORD dataset structure at ./data/raw/cord/CORD/{train,dev,test}/{json,image}.
Saves both the model and processor for downstream ONNX export.
"""

import os
import json
from pathlib import Path
from typing import List, Dict
from PIL import Image


import torch
from torch.utils.data import Dataset
from transformers import (
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification,
    TrainingArguments,
    Trainer,
)


ROOT = Path(__file__).resolve().parent
CORD_ROOT = ROOT / "data" / "raw" / "cord" / "CORD"

# LABEL_LIST = [
#     "O",
#     "B-QUESTION", "I-QUESTION",
#     "B-ANSWER", "I-ANSWER",
#     "B-HEADER", "I-HEADER",
#     "B-OTHER", "I-OTHER"
# ]

def load_cord_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf8") as f:
        return json.load(f)

def collect_cord_labels() -> List[str]:
    labels = set()
    for split in ("train", "dev", "test"):
        for jf in (CORD_ROOT / split / "json").glob("*.json"):
            data = load_cord_json(jf)
            for line in data["valid_line"]:
                cat = line.get("category")
                if cat:
                    labels.add(cat.upper())
    # add 'O' and convert to B/I form
    all_tags = ["O"]
    for c in sorted(labels):
        all_tags.append(f"B-{c}")
        all_tags.append(f"I-{c}")
    return all_tags

LABEL_LIST = collect_cord_labels()

class CordDataset(Dataset):
    def __init__(self, split: str, processor: LayoutLMv3Processor):
        assert split in ("train", "dev", "test")
        self.processor = processor

        self.json_dir = CORD_ROOT / split / "json"
        self.image_dir = CORD_ROOT / split / "image"

        self.entries = []
        for jf in sorted(self.json_dir.glob("*.json")):
            data = load_cord_json(jf)
            # Prefer .png, fallback to .jpg; skip if neither exists
            png_path = self.image_dir / (jf.stem + ".png")
            jpg_path = self.image_dir / (jf.stem + ".jpg")
            if png_path.exists():
                self.entries.append((data, str(png_path)))
            elif jpg_path.exists():
                self.entries.append((data, str(jpg_path)))
            else:
                # silently skip entries without images
                continue

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        """Return one encoded example (image + words + boxes + labels)."""
        data, img_path = self.entries[idx]
        words: List[str] = []
        bboxes: List[List[int]] = []
        word_label_tags: List[str] = []

        for field in data["valid_line"]:
            line_words = [w["text"] for w in field["words"]]
            line_boxes = [w["quad"] for w in field["words"]]
            words.extend(line_words)

            # boxes need to be [x0,y0,x1,y1] in range [0, 1000]
            for box in line_boxes:
                x1, y1 = box.get("x1", 0), box.get("y1", 0)
                x3, y3 = box.get("x3", 0), box.get("y3", 0)
                xmin, xmax = (x1, x3) if x1 <= x3 else (x3, x1)
                ymin, ymax = (y1, y3) if y1 <= y3 else (y3, y1)
                # clamp to [0,1000]
                xmin = max(0, min(1000, int(xmin)))
                ymin = max(0, min(1000, int(ymin)))
                xmax = max(0, min(1000, int(xmax)))
                ymax = max(0, min(1000, int(ymax)))
                bboxes.append([xmin, ymin, xmax, ymax])

            # CORD uses "category" field as label; None -> all 'O'
            label = field.get("category")
            if not label:
                word_label_tags.extend(["O"] * len(line_words))
            else:
                label_up = label.upper()
                word_label_tags.append("B-" + label_up)
                if len(line_words) > 1:
                    word_label_tags.extend(["I-" + label_up] * (len(line_words) - 1))

        image = Image.open(img_path).convert("RGB")

        # map tags to ids for word_labels
        label2id = {l: i for i, l in enumerate(LABEL_LIST)}
        word_label_ids = [label2id[tag] for tag in word_label_tags]

        encoding = self.processor(
            images=image,
            text=words,
            boxes=bboxes,
            word_labels=word_label_ids,
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt",
        )

        return {k: v.squeeze(0) for k, v in encoding.items()}


def main():
    """Train and persist a LayoutLMv3 model + processor on CORD."""
    # Prefer Apple Silicon (MPS) when available for speed
    use_mps = torch.backends.mps.is_available()
    if use_mps:
        # Enable CPU fallback for unsupported MPS ops
        try:
            torch.backends.mps.fallback_enabled(True)
        except Exception:
            pass
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        # Slight speed-up for matmul on Apple Silicon
        try:
            torch.set_float32_matmul_precision("medium")
        except Exception:
            pass

    processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")
    processor.image_processor.apply_ocr = False
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        "microsoft/layoutlmv3-base",
        num_labels=len(LABEL_LIST),
        id2label={i: l for i, l in enumerate(LABEL_LIST)},
        label2id={l: i for i, l in enumerate(LABEL_LIST)},
        low_cpu_mem_usage=False,
    )
    if use_mps:
        model.to("mps")
        # MPS warm-up to allocate storages and avoid placeholder errors
        try:
            model.eval()
            with torch.no_grad():
                seq = 16
                dummy_input_ids = torch.zeros((1, seq), dtype=torch.long, device="mps")
                dummy_bbox = torch.zeros((1, seq, 4), dtype=torch.long, device="mps")
                dummy_mask = torch.ones((1, seq), dtype=torch.long, device="mps")
                dummy_pixel = torch.zeros((1, 3, 224, 224), dtype=torch.float32, device="mps")
                model(
                    input_ids=dummy_input_ids,
                    bbox=dummy_bbox,
                    attention_mask=dummy_mask,
                    pixel_values=dummy_pixel,
                )
        except Exception:
            pass

    train_ds = CordDataset("train", processor)
    dev_ds   = CordDataset("dev", processor)

    args = TrainingArguments(
        output_dir="layoutlmv3_cord_outputs",
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        learning_rate=5e-5,
        num_train_epochs=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        report_to="none",
        use_mps_device=use_mps,
        # DataLoader reliability on macOS (avoid forking + tokenizers issue)
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        tokenizer=processor,
    )

    trainer.train()
    trainer.save_model("layoutlmv3_cord_finetuned")
    processor.save_pretrained("layoutlmv3_cord_finetuned")
    print("✅ Training finished. Model saved to layoutlmv3_cord_finetuned/")

if __name__ == "__main__":
    main()
