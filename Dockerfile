# Zero-Egress KYC: container for the hosted demo (e.g. a Hugging Face Space).
#
#   docker build -t zero-egress .
#   docker run --rm -p 7860:7860 zero-egress      ->  http://localhost:7860/
#
# Internet is used only while BUILDING: apt/pip packages and the three model
# files (hash-checked by scripts/fetch_models.py). The running app blocks its
# own outbound traffic (app/core/egress_guard.py) and never downloads anything.

FROM python:3.12-slim

# Tesseract (with its eng and osd models) for reading the MRZ.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs containers as user 1000; use the same user everywhere.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Models: downloaded and verified at build time, baked into the image.
COPY scripts/fetch_models.py scripts/fetch_models.py
# (The fetcher writes via temp files, which are owner-only; the app user needs to read them.)
RUN python scripts/fetch_models.py && python scripts/fetch_models.py --check \
    && chmod -R a+rX ml/models

COPY backend/app backend/app
COPY frontend/public frontend/public

# The audit log is the only file the app writes (no images, no personal data).
RUN mkdir -p logs && chown app:app logs
USER app

ENV PYTHONUNBUFFERED=1 \
    PORT=7860 \
    # Public demo: warn visitors not to use a real ID, and accept the ICAO
    # specimen passports (fictional "UTO" state) so they can try it safely.
    KYC_DEMO_MODE=1 \
    KYC_ALLOW_SPECIMEN=1 \
    # The Space page on huggingface.co shows the app in a frame.
    FRAME_ANCESTORS="https://huggingface.co"

EXPOSE 7860

# One worker: liveness challenges and the audit log live in this one process.
CMD ["sh", "-c", "exec uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT}"]
