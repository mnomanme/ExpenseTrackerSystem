#!/usr/bin/env bash
# Unified, idempotent training/export pipeline used by README quick start.
#
# Stages: venv -> deps -> optional fetch -> prep -> train -> export -> dist
set -euo pipefail

echo "[pipeline] Unified receipt model training starting"
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

if [[ -f .env ]]; then
  echo "[pipeline] Loading .env"
  # shellcheck disable=SC1091
  source .env
fi

PYTHON_BIN="${PYTHON_BIN:-python3.12}" # adjust if python3.12 not installed
VENV_DIR=.venv
CHAT_OUT_DIR=outputs/chat_ner
CHAT_ONNX_DIR=onnx_out
BASE_MODEL_CHAT="${BASE_MODEL_CHAT:-distilbert-base-uncased}"
TRAIN_LAYOUTLMV3="${TRAIN_LAYOUTLMV3:-0}"
LAYOUT_ONNX_DIR=layoutlmv3_cord_finetuned_onnx
DIST_DIR=dist
SKIP_CHAT_TRAIN="${SKIP_CHAT_TRAIN:-0}"
EXISTING_CHAT_CKPT="${EXISTING_CHAT_CKPT:-}"

echo "[1/7] Ensuring virtual environment ($VENV_DIR) with $PYTHON_BIN"
if [[ ! -d $VENV_DIR ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "[2/7] Installing dependencies"
pip install --upgrade pip >/dev/null
pip install -r requirements.txt

echo "[3/7] Fetching datasets (if configured)"
FETCH_ARGS=()
if [[ -n "${SROIE_KAGGLE_DATASET:-}" ]]; then
  FETCH_ARGS+=(--sroie-kaggle-dataset "$SROIE_KAGGLE_DATASET")
fi
if [[ -n "${CORD_GDRIVE_ID:-}" ]]; then
  FETCH_ARGS+=(--cord-gdrive-id "$CORD_GDRIVE_ID")
fi
if [[ ${#FETCH_ARGS[@]} -gt 0 ]]; then
  python fetch_datasets.py "${FETCH_ARGS[@]}"
else
  echo "[fetch] No dataset sources provided; will rely on synthetic or existing data."
fi

echo "[4/7] Preparing chat NER data"
python prep_data.py

if [[ "$SKIP_CHAT_TRAIN" == "1" ]]; then
  echo "[5/7] Skipping chat NER training (requested)"
  if [[ -z "$EXISTING_CHAT_CKPT" ]]; then
    echo "ERROR: SKIP_CHAT_TRAIN=1 but no EXISTING_CHAT_CKPT provided" >&2; exit 2
  fi
  CHAT_CKPT="$EXISTING_CHAT_CKPT"
else
  echo "[5/7] Training chat NER model"
  CHAT_CKPT="$CHAT_OUT_DIR"
  python train_chat_ner.py \
    --train data/processed/chat_ner_train.conll \
    --val   data/processed/chat_ner_val.conll \
    --labels data/processed/labels.txt \
    --base_model "$BASE_MODEL_CHAT" \
    --out_dir "$CHAT_CKPT"
fi

echo "[6/7] Exporting chat NER to ONNX"
python export_onnx.py --ner_ckpt "$CHAT_CKPT" --onnx_out "$CHAT_ONNX_DIR"

LAYOUT_DONE=0
if [[ "$TRAIN_LAYOUTLMV3" == "1" ]]; then
  if compgen -G "data/raw/cord/*" >/dev/null; then
    echo "[layoutlmv3] Training enabled & CORD detected"
    if python layoutlmv3_cord_finetuned.py; then
      echo "[layoutlmv3] Exporting ONNX"
      if python export_layoutlmv3_onnx.py --ckpt layoutlmv3_cord_finetuned --out "$LAYOUT_ONNX_DIR"; then
        LAYOUT_DONE=1
      else
        echo "[layoutlmv3] Export failed (continuing)" >&2
      fi
    else
      echo "[layoutlmv3] Training failed (continuing)" >&2
    fi
  else
    echo "[layoutlmv3] TRAIN_LAYOUTLMV3=1 but no CORD dataset directory; skipping"
  fi
else
  echo "[layoutlmv3] Skipped (TRAIN_LAYOUTLMV3 not set)"
fi

echo "[7/7] Assembling distribution bundle -> $DIST_DIR"
rm -rf "$DIST_DIR" && mkdir -p "$DIST_DIR"
if [[ -f "$CHAT_ONNX_DIR/chat_ner.onnx" ]]; then
  cp "$CHAT_ONNX_DIR/chat_ner.onnx" "$DIST_DIR/"
fi
if [[ -d "$CHAT_ONNX_DIR/tokenizer_ner" ]]; then
  cp -R "$CHAT_ONNX_DIR/tokenizer_ner" "$DIST_DIR/"
fi
if [[ $LAYOUT_DONE -eq 1 ]]; then
  if [[ -f "$LAYOUT_ONNX_DIR/layoutlmv3_token_classification.onnx" ]]; then
    cp "$LAYOUT_ONNX_DIR/layoutlmv3_token_classification.onnx" "$DIST_DIR/"
  fi
  if [[ -d "$LAYOUT_ONNX_DIR/tokenizer_receipt_ner" ]]; then
    cp -R "$LAYOUT_ONNX_DIR/tokenizer_receipt_ner" "$DIST_DIR/"
  elif [[ -d "$LAYOUT_ONNX_DIR/tokenizer_ner" ]]; then
    cp -R "$LAYOUT_ONNX_DIR/tokenizer_ner" "$DIST_DIR/tokenizer_receipt_ner"
  fi
fi

echo "[pipeline] Done. Contents of $DIST_DIR:" 
find "$DIST_DIR" -maxdepth 2 -type f -print | sed 's/^/[dist] /'
echo "[pipeline] Copy dist/* into backend models/ and reload service."
