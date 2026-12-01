# Zero-Egress KYC

A Know-Your-Customer (KYC) verification system where customer data **never leaves the local environment**. Document OCR, face matching, liveness checks, and verification all run on-premise / on-device. No calls to third-party APIs or cloud services.

## Principles

- **Zero egress**: no outbound network traffic carrying PII.
- **Local inference**: all ML models are bundled and run locally.
- **Encrypted at rest**: stored identity data is encrypted.
- **Auditable**: every verification step is logged locally.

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
