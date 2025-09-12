# Unified Receipt Model Training

One-command pipeline to fetch (optional) datasets, prepare data, train models, and export ONNX bundles.

Models produced:
1. Chat NER (DistilBERT) for conversational expense extraction.
2. (Optional) LayoutLMv3 token classifier on CORD (enable via env var & provide dataset).

## TL;DR
```bash
cd "model_training"
bash pipeline.sh
```
Artifacts land in `dist/` ready to copy into backend `models/`.

## Features
- Synthetic fallback if no real datasets present.
- Idempotent (skips re-downloads).
- No secrets checked in (use env vars / .env).
- Produces a clean `dist/` bundle:
  - `chat_ner.onnx`, `tokenizer_ner/`, `labels.txt`
  - (optional) `layoutlmv3_token_classification.onnx`, `tokenizer_receipt_ner/`, `labels.txt`

## Environment Variables (optional)
Use a `.env` file (see `.env.example`) or export shell vars.
| Variable | Purpose | Example |
|----------|---------|---------|
| KAGGLE_USERNAME / KAGGLE_KEY | Kaggle auth for SROIE | yourname / secret |
| SROIE_KAGGLE_DATASET | Kaggle dataset slug | laurentmih/sroie-2019 |
| CORD_GDRIVE_ID | Google Drive file id for CORD archive | 1Abc... |
| TRAIN_LAYOUTLMV3 | Set `1` to train LayoutLMv3 (needs CORD) | 1 |
| BASE_MODEL_CHAT | HF base model for chat NER | distilbert-base-uncased |

Put them in `.env` or export before running.

## Examples
Train everything (chat + layoutlmv3):
```bash
export TRAIN_LAYOUTLMV3=1
export CORD_GDRIVE_ID=<id>
export SROIE_KAGGLE_DATASET=laurentmih/sroie-2019
bash pipeline.sh
```

Chat model only (synthetic data):
```bash
unset TRAIN_LAYOUTLMV3 CORD_GDRIVE_ID SROIE_KAGGLE_DATASET
bash pipeline.sh
```

Change base chat model:
```bash
BASE_MODEL_CHAT=bert-base-cased bash pipeline.sh
```

Skip chat training & just export from existing checkpoint:
```bash
SKIP_CHAT_TRAIN=1 EXISTING_CHAT_CKPT=outputs/chat_ner bash pipeline.sh
```

## Pipeline Stages
1. Virtual env setup (.venv)
2. Dependency install
3. Dataset fetch (if env vars present)
4. Data preparation (real + synthetic fallback)
5. Chat NER training (or reuse)
6. ONNX export(s)
7. Bundle artifacts into `dist/`

## Cleanliness
Generated artifacts and raw data are `.gitignore`d for a tidy repo.

## Troubleshooting
- Kaggle errors: ensure credentials (permissions 600 on kaggle.json).
- Google Drive: requires `gdown` (add to requirements if missing).
- LayoutLMv3 OOM: reduce batch size inside `layoutlmv3_cord_finetuned.py`.

## Manual Minimal (reference)
```bash
python prep_data.py
python train_chat_ner.py --train data/processed/chat_ner_train.conll --val data/processed/chat_ner_val.conll --labels data/processed/labels.txt --out_dir outputs/chat_ner
python export_onnx.py --ner_ckpt outputs/chat_ner --onnx_out onnx_out
```
