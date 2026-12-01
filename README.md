# Zero-Egress KYC

A Know-Your-Customer (KYC) verification system where customer data **never leaves the local environment**. Document OCR, face matching, liveness checks, and verification all run on-premise / on-device. No calls to third-party APIs or cloud services.

## Principles

- **Zero egress**: no outbound network traffic carrying PII.
- **Local inference**: all ML models are bundled and run locally.
- **Encrypted at rest**: stored identity data is encrypted.
- **Auditable**: every verification step is logged locally.

See [docs/architecture.md](docs/architecture.md) for the design and open decisions.

## Getting started (backend)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000/health. The app blocks its own outbound network access at startup (`app/core/egress_guard.py`), and every test runs with that guard on.

### OCR engine

`POST /verify/document` reads the MRZ (the `<<<` lines) from a passport or ID card image. It uses the local **Tesseract** binary, which `pip` does not install:

1. Install Tesseract for Windows (the UB Mannheim build is the usual one).
   With winget: `winget install --id UB-Mannheim.TesseractOCR --exact`
2. It is found automatically on PATH or in `C:\Program Files\Tesseract-OCR\`. Anywhere else, set `TESSERACT_CMD` to the full path of `tesseract.exe`.
3. Fetch the models: the MRZ-trained OCR model and the two face models (one-off, the only step that needs internet; details in [ml/MODELS.md](ml/MODELS.md)):
   `python scripts/fetch_models.py`

The MRZ model is tried first, with Tesseract's `eng` model as a second opinion; check digits pick the best data, and names come from the MRZ model. Without the MRZ model it falls back to `eng` alone (names may contain stray letters). Without Tesseract at all the endpoint returns `503`. The tests need neither: they use a fake engine.

### Endpoints

| Endpoint | Uploads | Returns |
|---|---|---|
| `POST /verify/document` | `file`: ID image | Document decision, reasons, image quality, MRZ data |
| `POST /verify/face` | `id_image`, `selfie` | Face match status and similarity |
| `POST /verify/kyc` | `id_image`, `selfie` | Both, plus one overall decision (the most severe) |

Every decision is one of `approved`, `review`, `retake` or `rejected`; see [docs/architecture.md](docs/architecture.md).

```powershell
curl.exe -F "id_image=@passport.jpg;type=image/jpeg" -F "selfie=@selfie.jpg;type=image/jpeg" http://127.0.0.1:8000/verify/kyc
```

## Project structure

```
backend/                 API server and core verification logic
  app/api/               HTTP routes / endpoints
  app/core/              Config, security, encryption helpers
  app/services/
    ocr/                 Extract text from ID documents
    face_match/          Compare selfie against ID photo
    liveness/            Detect spoofing (photos, screens, masks)
    document_verification/  Validate document authenticity and fields
  app/models/            Data models / schemas
  app/storage/           Local encrypted storage layer
  tests/                 Backend tests
frontend/                Capture UI (document + selfie upload)
ml/
  models/                Local model weights (not committed)
  training/              Training / fine-tuning scripts
  inference/             Model loading and inference wrappers
infra/
  docker/                Container definitions
  network-policies/      Egress-blocking firewall / network rules
config/                  Environment and app configuration
docs/                    Architecture and compliance documentation
scripts/                 Setup and utility scripts
tests/                   Cross-component unit and integration tests
data/                    Local data (gitignored)
logs/                    Local audit logs (gitignored)
```
