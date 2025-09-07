# Expense Tracker — Full System

Modern, end-to-end expense extraction system:
- Backend: FastAPI service that OCRs receipts, runs ONNX models, and returns structured line items + category suggestions.
- Mobile app: Flutter client to capture receipts and view insights.
- Training: Scripts to fine-tune and export models to ONNX.

This repo stores large ONNX models via Git LFS. Make sure Git LFS is installed before cloning or after clone run `git lfs pull` to fetch model binaries.

## Project layout

```
backend/
  app/
    main.py
    routers/
      extract.py   # /v1/extract/receipt (image), /v1/extract/text
      admin.py     # /models/status, /models/reload, /categories
    services/      # OCR, inference, parsing
    settings.py    # Pydantic settings (ENV)
  models/          # ONNX models + tokenizers (tracked via LFS)
  Dockerfile
  docker-compose.yml

mobile_app/        # Flutter application

model_training/    # Training and ONNX export utilities
```

## Prerequisites

- Git + Git LFS
  - macOS: `brew install git-lfs && git lfs install`
  - Windows: Install Git for Windows and enable “Git LFS”, then `git lfs install`
- Docker + Docker Compose (recommended for backend), or Python 3.10 if running locally
- Flutter SDK (for the mobile app)

## Quick start (backend with Docker)

```bash
# From repository root
cd backend
# Build and start API server at http://localhost:8080
docker compose up --build
```

Notes:
- `backend/models` is mounted into the container as `/app/models` (see compose file). Ensure the three ONNX files and tokenizer directories are present there.
- Health check: http://localhost:8080/healthz

## Running the backend locally (without Docker)

```bash
# macOS/Linux example
cd backend
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Optional: configure via environment variables
export SERVICE_PORT=8080
export LOG_LEVEL=INFO
export OCR_LANG=en
export MAX_IMAGE_MB=10
export CATEGORIES_VERSION=1
export MODELS_DIR="$(pwd)/models"
export MOCK_MODE=0

# Run API
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

On first run, make sure ONNX models and tokenizer folders exist under `backend/models`.

## API overview

Base URL (local): `http://localhost:8080`

- GET `/healthz` — service and model status
- POST `/v1/extract/receipt` — multipart form with `image` (file), optional `aggregate` (per_item|per_category), `currency`
- POST `/v1/extract/text` — JSON `{ text: string, aggregate?: 'per_item'|'per_category' }`
- GET `/models/status` — model load status
- POST `/models/reload` — reload models from `MODELS_DIR`
- GET `/categories` — list of available item categories

Example (receipt):
```bash
curl -F "image=@/path/to/receipt.jpg" \
  -F "aggregate=per_category" \
  http://localhost:8080/v1/extract/receipt
```

## Mobile app (Flutter)

```bash
cd mobile_app
flutter pub get
flutter run
```

Set the API base URL in the app if needed (see `lib/services/api_client.dart`). Run on an emulator or a physical device.

## Models

The backend expects the following under `backend/models`:
- `layoutlmv3_token_classification.onnx`
- `item_categorizer.onnx`
- `chat_ner.onnx`
- Tokenizer folders (e.g., `tokenizer_receipt_ner/`, `tokenizer_categorizer/`, etc.)

This repository uses Git LFS for `*.onnx`. After cloning:
```bash
git lfs install
git lfs pull
```

If you prefer to provide models manually, drop them into `backend/models` and call `POST /models/reload`.

## Configuration (ENV)

See `backend/app/settings.py` for defaults and environment variable names:
- `SERVICE_PORT` (default `8080`)
- `LOG_LEVEL` (default `INFO`)
- `OCR_LANG` (default `en`)
- `MAX_IMAGE_MB` (default `10`)
- `CATEGORIES_VERSION` (default `1`)
- `MODELS_DIR` (default `/app/models`)
- `MOCK_MODE` (default `0` / false)

## Development tips

- When adding or updating ONNX files, keep them tracked by LFS (`*.onnx` is configured in `.gitattributes`).
- If Docker volume paths involve spaces, quote them or prefer the existing `backend/models` mount.
- PaddleOCR may require system libraries when running outside Docker; Dockerfile already installs them for the container.

## License

Specify your project license here (e.g., MIT). If reusing models or datasets, ensure their licenses allow your use.
