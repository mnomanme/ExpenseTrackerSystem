"""Export trained chat NER checkpoint to ONNX + tokenizer/labels.

Produces a minimal bundle consumable by the backend.
"""

import argparse, os, sys, torch, shutil
from transformers import AutoTokenizer, AutoModelForTokenClassification
from onnxruntime.quantization import quantize_dynamic, QuantType

def export_ner(ckpt_dir, onnx_out):
    """Export token classification model to ONNX and write tokenizer/labels."""
    tok = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(ckpt_dir)
    dummy = tok("sample text for ner", return_tensors="pt")
    os.makedirs(onnx_out, exist_ok=True)
    torch.onnx.export(
        model, (dummy["input_ids"], dummy["attention_mask"]),
        os.path.join(onnx_out, "chat_ner.onnx"),
        input_names=["input_ids","attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids":{0:"batch",1:"seq"}, "attention_mask":{0:"batch",1:"seq"}, "logits":{0:"batch",1:"seq"}},
        opset_version=17
    )
    quantize_dynamic(os.path.join(onnx_out, "chat_ner.onnx"),
                     os.path.join(onnx_out, "chat_ner.onnx"),
                     weight_type=QuantType.QInt8)
    tok_dir = os.path.join(onnx_out, "tokenizer_ner")
    os.makedirs(tok_dir, exist_ok=True)
    tok.save_pretrained(tok_dir)

    # labels.txt from model.config.id2label to guarantee order
    id2label = model.config.id2label
    with open(os.path.join(tok_dir, "labels.txt"), "w") as f:
        for i in range(len(id2label)):
            f.write(id2label[i] + "\n")

def main():
    """CLI wrapper for exporting chat NER to ONNX."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ner_ckpt", required=True)
    ap.add_argument("--onnx_out", required=True)
    args = ap.parse_args()

    if not os.path.exists(args.ner_ckpt):
        print("ERROR: Missing NER ckpt", file=sys.stderr); sys.exit(2)
    os.makedirs(args.onnx_out, exist_ok=True)

    export_ner(args.ner_ckpt, args.onnx_out)
    print("Exported ONNX models + tokenizer + labels to", args.onnx_out)

if __name__ == "__main__":
    main()
