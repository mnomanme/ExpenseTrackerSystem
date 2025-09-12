"""Lightweight training script for conversational NER (chat extraction).

Trains a token classification model on CONLL-style data produced by
`prep_data.py` and saves a ready-to-export checkpoint.
"""

import argparse, os, sys
from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer, DataCollatorForTokenClassification
import numpy as np
from datasets import Dataset
from seqeval.metrics import f1_score, precision_score, recall_score, accuracy_score

def read_conll(path):
    """Read a simple two-column CONLL file into sentence/tag lists."""
    sentences, tags = [], []
    with open(path, "r", encoding="utf-8") as f:
        sent, tag_seq = [], []
        for line in f:
            line = line.strip()
            if not line:
                if sent:
                    sentences.append(sent); tags.append(tag_seq)
                    sent, tag_seq = [], []
                continue
            parts = line.split()
            if len(parts) < 2: continue
            token, label = parts[0], parts[-1]
            sent.append(token); tag_seq.append(label)
        if sent:
            sentences.append(sent); tags.append(tag_seq)
    return sentences, tags

def align_labels(tokenizer, words, labels, label2id, max_len=128):
    """Tokenize words and align BIO labels to the resulting wordpieces."""
    tokenized_inputs = tokenizer(words, is_split_into_words=True, truncation=True, padding="max_length", max_length=max_len)
    word_ids = tokenized_inputs.word_ids()
    label_ids = []
    previous_word_idx = None
    for word_idx in word_ids:
        if word_idx is None:
            label_ids.append(-100)
        elif word_idx != previous_word_idx:
            label_ids.append(label2id.get(labels[word_idx], 0))
        else:
            lab = labels[word_idx]
            if lab.startswith("B-"): lab = "I-" + lab[2:]
            label_ids.append(label2id.get(lab, 0))
        previous_word_idx = word_idx
    tokenized_inputs["labels"] = label_ids
    return tokenized_inputs

def main():
    """Train and evaluate a token classification model; save the best checkpoint."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--base_model", default="distilbert-base-uncased")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    for p in [args.train, args.val, args.labels]:
        if not os.path.exists(p):
            print(f"ERROR: Missing file: {p}", file=sys.stderr); sys.exit(2)

    with open(args.labels, "r") as f:
        label_list = [l.strip() for l in f if l.strip()]
    label2id = {l:i for i,l in enumerate(label_list)}
    id2label = {i:l for l,i in label2id.items()}

    train_sents, train_tags = read_conll(args.train)
    val_sents, val_tags = read_conll(args.val)
    if not train_sents or not val_sents:
        print("ERROR: Empty NER datasets; aborting.", file=sys.stderr); sys.exit(2)

    tok = AutoTokenizer.from_pretrained(args.base_model)

    train_enc = [align_labels(tok, w, t, label2id) for w,t in zip(train_sents, train_tags)]
    val_enc = [align_labels(tok, w, t, label2id) for w,t in zip(val_sents, val_tags)]

    ds_train = Dataset.from_list(train_enc)
    ds_val = Dataset.from_list(val_enc)

    model = AutoModelForTokenClassification.from_pretrained(args.base_model, num_labels=len(label_list), id2label=id2label, label2id=label2id)
    data_collator = DataCollatorForTokenClassification(tok)

    def compute_metrics(p):
        logits, labels = p
        predictions = np.argmax(logits, axis=-1)
        true_labels = [[id2label[l] for l in label if l != -100] for label in labels]
        true_predictions = [
            [id2label[p] for (p, l) in zip(pred, lab) if l != -100]
            for pred, lab in zip(predictions, labels)
        ]
        return {
            "precision": float(precision_score(true_labels, true_predictions)),
            "recall": float(recall_score(true_labels, true_predictions)),
            "f1": float(f1_score(true_labels, true_predictions)),
            "accuracy": float(accuracy_score(true_labels, true_predictions)),
        }

    args_train = TrainingArguments(
        output_dir=args.out_dir,
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        num_train_epochs=7,
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        no_cuda=True,            # <— disables CUDA
        use_mps_device=False     # <— disables Apple MPS
    )

    trainer = Trainer(
        model=model,
        args=args_train,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        tokenizer=tok,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )
    trainer.train()
    trainer.save_model(args.out_dir)
    tok.save_pretrained(args.out_dir)
    print("Saved model to", args.out_dir)

if __name__ == "__main__":
    main()
