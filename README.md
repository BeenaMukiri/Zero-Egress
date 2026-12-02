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

Then open **http://127.0.0.1:8000/** for the capture page: photograph the ID, take a selfie, follow the head-turn steps, see the result. The camera needs `127.0.0.1` or `localhost` (browsers only allow cameras on secure or local addresses). Without a camera, photos can be uploaded instead.

The app blocks its own outbound network access at startup (`app/core/egress_guard.py`), and every test runs with that guard on. The page is sent with a Content-Security-Policy that stops the browser from loading or sending anything to any other address.

## Run with Docker

The image installs Tesseract and downloads and checks the models while it builds, so nothing else needs to be installed:

```powershell
docker build -t zero-egress .
docker run --rm -p 7860:7860 zero-egress
```

Then open **http://localhost:7860/**. The image is set up as a public demo: the page warns visitors not to use a real ID, and ICAO specimen passports are accepted. To turn that off, add `-e KYC_DEMO_MODE=0 -e KYC_ALLOW_SPECIMEN=0`. Internet is used only during the build; the running app blocks its own outbound traffic as usual.

### Deploy as a public demo

**Render (free):** click [Deploy to Render](https://render.com/deploy?repo=https://github.com/BeenaMukiri/Zero-Egress). It reads [render.yaml](render.yaml), builds the Dockerfile and serves the app over HTTPS, which browsers require before they allow the camera. Free instances sleep after 15 minutes without visitors, and the first visit after that takes about a minute.

**Hugging Face Spaces (needs PRO):** `HF_TOKEN=hf_xxx bash scripts/deploy_space.sh`, with a write token. Free accounts can't create Docker Spaces (HTTP 402).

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
| `POST /liveness/challenge` | – | A random sequence of head poses to capture (single use, 2 minutes) |
| `POST /liveness/verify` | `challenge_id`, `frames` (one per step), optional `selfie` | Whether a live person followed the challenge |
| `POST /verify/kyc` | `id_image`, `selfie`, plus `challenge_id` and `liveness_frames` | **Full check**: document, face match and liveness, with one overall decision (the most severe) |

Every decision is one of `approved`, `review`, `retake` or `rejected`; see [docs/architecture.md](docs/architecture.md). Without liveness frames, `/verify/kyc` is at best `review`.

```powershell
curl.exe -X POST http://127.0.0.1:8000/liveness/challenge
```

```powershell
curl.exe -F "id_image=@passport.jpg" -F "selfie=@selfie.jpg" -F "challenge_id=<id from above>" -F "liveness_frames=@step1.jpg" -F "liveness_frames=@step2.jpg" -F "liveness_frames=@step3.jpg" -F "liveness_frames=@step4.jpg" http://127.0.0.1:8000/verify/kyc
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
frontend/public/         Capture page: plain HTML, CSS and JS, served by the backend (no build step, no external libraries)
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
