FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_DEFAULT_TIMEOUT=180

WORKDIR /app

COPY requirements.txt /app/
RUN apt-get update \
	&& apt-get install -y --no-install-recommends ca-certificates build-essential swig libgomp1 libgl1 libglib2.0-0 \
	&& rm -rf /var/lib/apt/lists/* \
	&& python -m pip install --upgrade pip setuptools wheel \
	&& pip install --no-cache-dir --retries 10 -r requirements.txt

COPY app /app/app
RUN mkdir -p /app/models

ENV SERVICE_PORT=8080
ENV LOG_LEVEL=INFO
ENV OCR_LANG=en
ENV MAX_IMAGE_MB=10
ENV CATEGORIES_VERSION=1
ENV MODELS_DIR=/app/models
ENV MOCK_MODE=0

EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]