#!/usr/bin/env python3
"""Export a fine‑tuned LayoutLMv3 token classifier to ONNX.

Bundles the tokenizer and a `labels.txt` file alongside the ONNX graph so the
runtime can build inputs and map label ids back to strings.
"""

import argparse
import os
from pathlib import Path

import torch
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
import torch.nn as nn
from onnxruntime.quantization import quantize_dynamic, QuantType


def export_layoutlmv3_token_cls(ckpt_dir: str, onnx_out: str, opset: int = 17, quantize: bool = False):
    """Export LayoutLMv3 token classification model to ONNX + tokenizer/labels."""
    ckpt_dir = Path(ckpt_dir)
    out_dir = Path(onnx_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load processor and model
    processor = LayoutLMv3Processor.from_pretrained(str(ckpt_dir))
    processor.image_processor.apply_ocr = False
    model = LayoutLMv3ForTokenClassification.from_pretrained(str(ckpt_dir))
    model.eval().to(torch.device("cpu"))

    # Get image size from processor (fallback to 224)
    size = processor.image_processor.size
    if isinstance(size, dict):
        H = int(size.get("height", 224))
        W = int(size.get("width", 224))
    elif isinstance(size, (list, tuple)) and len(size) == 2:
        H, W = int(size[0]), int(size[1])
    else:
        H = W = 224

    # Dummy inputs (batch=1, seq=128)
    batch = 1
    seq_len = 128
    dummy_input_ids = torch.zeros((batch, seq_len), dtype=torch.long)
    dummy_attn = torch.ones((batch, seq_len), dtype=torch.long)
    dummy_bbox = torch.zeros((batch, seq_len, 4), dtype=torch.long)
    # CORD bbox range is 0..1000; zero is fine for dummy
    dummy_pixel = torch.zeros((batch, 3, H, W), dtype=torch.float32)

    onnx_path = out_dir / "layoutlmv3_token_classification.onnx"

    # Wrap the model in a Module so export treats it like a model and we can pass positional inputs
    class Wrapper(nn.Module):
        def __init__(self, base: nn.Module):
            super().__init__()
            self.base = base

        def forward(self, input_ids, bbox, attention_mask, pixel_values):
            out = self.base(
                input_ids=input_ids,
                bbox=bbox,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
            )
            return out.logits

    wrapper = Wrapper(model)

    torch.onnx.export(
        wrapper,
        (dummy_input_ids, dummy_bbox, dummy_attn, dummy_pixel),
        str(onnx_path),
        input_names=["input_ids", "bbox", "attention_mask", "pixel_values"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "bbox": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "pixel_values": {0: "batch"},
            "logits": {0: "batch", 1: "seq"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )

    # Optional: dynamic quantization for linear layers (disabled by default). Note:
    # quantization can introduce ConvInteger ops not supported by some ORT builds.
    if quantize:
        try:
            quantize_dynamic(
                str(onnx_path),
                str(onnx_path),
                weight_type=QuantType.QInt8,
            )
        except Exception:
            pass

    # Save tokenizer alongside for runtime preprocessing
    tok_dir = out_dir / "tokenizer_receipt_ner"
    tok_dir.mkdir(parents=True, exist_ok=True)
    processor.tokenizer.save_pretrained(str(tok_dir))

    # Save labels.txt from id2label
    id2label = model.config.id2label
    labels_path = tok_dir / "labels.txt"
    with open(labels_path, "w", encoding="utf-8") as f:
        # id2label may use int keys or be a list
        if isinstance(id2label, dict):
            for i in range(len(id2label)):
                f.write(str(id2label[str(i)] if str(i) in id2label else id2label[i]) + "\n")
        else:
            for label in id2label:
                f.write(str(label) + "\n")

    print(f"Exported ONNX to {onnx_path}")
    print(f"Saved tokenizer + labels to {tok_dir}")


def main():
    """CLI wrapper for exporting a fine-tuned LayoutLMv3 model to ONNX."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="layoutlmv3_cord_finetuned", help="Path to fine-tuned model dir")
    ap.add_argument("--out", default="layoutlmv3_cord_finetuned_onnx", help="Output folder for ONNX")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--quantize", action="store_true", help="Apply dynamic quantization (may not be supported by ORT CPU)")
    args = ap.parse_args()

    export_layoutlmv3_token_cls(args.ckpt, args.out, args.opset, args.quantize)


if __name__ == "__main__":
    main()
