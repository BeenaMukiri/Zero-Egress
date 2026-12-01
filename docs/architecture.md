# Architecture

> Status: **draft**. Items marked **[DECIDE]** are open questions to settle before building the matching part.

## 1. Goal

Verify a customer's identity (KYC) from an ID document and a selfie, with **no customer data ever leaving the environment the system runs in**. No third-party KYC APIs, no cloud OCR, no telemetry, no model downloads at runtime.

## 2. What "zero egress" means here

| Rule | How it's enforced |
|---|---|
| No outbound network connections from the app process | `app/core/egress_guard.py` blocks non-loopback sockets and DNS lookups, both at runtime and in every test run |
| No outbound traffic from the host/container | Firewall / network policy in `infra/network-policies/` (deny all egress by default) |
| No runtime model downloads | Model weights are placed in `ml/models/` ahead of time; libraries are configured for offline mode |
| No PII in logs | Logs record verification IDs and outcomes, never document images or extracted fields |

Two layers on purpose: the in-process guard catches mistakes early (in tests), the network policy catches anything the guard misses.

## 3. Verification pipeline

```
 Capture (frontend)
      │  ID image(s) + selfie
      ▼
 ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
 │ Document     │──▶│ OCR          │──▶│ Face match   │──▶│ Liveness     │
 │ verification │   │ extract      │   │ selfie vs    │   │ anti-spoof   │
 │ type, quality│   │ fields, MRZ  │   │ ID photo     │   │ on selfie    │
 └──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘
      │                                                         │
      └──────────────────────┬──────────────────────────────────┘
                             ▼
                  Decision: approved / rejected / manual review
                             │
                             ▼
                  Encrypted local storage + audit log
```

Each stage is its own module under `backend/app/services/` with a small interface (input → result + confidence), so models can be swapped without touching the API.

Build order: **OCR → document verification → face match → liveness.** Get one stage working end to end before starting the next.

Status: OCR (MRZ), document verification and face match are built. `POST /verify/document` checks the document, `POST /verify/face` compares faces, `POST /verify/kyc` does both and returns the most severe decision. Liveness is next.

### Face match

YuNet finds the face on the ID (largest face, since many cards also print a small "ghost" portrait) and in the selfie (exactly one face required). SFace turns each into a 128-number embedding; cosine similarity decides:

| Similarity | Status | Decision |
|---|---|---|
| ≥ 0.45 (`FACE_MATCH_THRESHOLD`) | `match` | approved |
| 0.363 – 0.45 | `uncertain` | review |
| < 0.363 (`FACE_REVIEW_THRESHOLD`) | `no_match` | rejected |

0.363 is OpenCV's published SFace threshold, measured on the LFW benchmark of web photos. ID-vs-selfie pairs are harder (small printed photos, taken years earlier), so **both thresholds must be calibrated on real pairs** before production use. Face match alone does not prove the selfie is a live person: that's the liveness stage.

**Biometric data:** face images and embeddings are processed in memory only and are not logged or stored. Storing them needs an explicit retention and consent decision (section 6).

### Document decision

| Decision | When |
|---|---|
| `rejected` | Checked MRZ data breaks a rule: expired, under minimum age (`KYC_MIN_AGE`, default 18), birth date in the future, expiry before birth, document type not accepted |
| `retake` | The photo can't be trusted: MRZ not found, check digits failed, too blurry, strong glare, too dark, too small |
| `review` | Nothing clearly wrong but a person should look: MRZ needed corrections, unknown country code (not covered by check digits, so may be a misread), age over 120, expiry more than 11 years away |
| `approved` | None of the above |

Most severe wins, in the order above. Business rules only run on MRZ data whose check digits passed, so tampered or misread data leads to `retake`, never to a confident `rejected` or `approved`. Repeated `retake` on good photos can indicate tampering; escalating that is the caller's job.

Quality thresholds (blur, glare) were calibrated on generated images and need re-tuning on real photos.

## 4. Components

| Folder | Responsibility |
|---|---|
| `backend/app/api/` | HTTP endpoints (FastAPI) |
| `backend/app/core/` | Config, egress guard, encryption helpers |
| `backend/app/services/*` | One folder per pipeline stage |
| `backend/app/models/` | Request/response schemas (Pydantic) |
| `backend/app/storage/` | Encrypted local storage of verification records |
| `ml/inference/` | Loads local model weights, runs inference |
| `frontend/` | Document and selfie capture UI |
| `infra/` | Containers and egress-deny network rules |

## 5. Stack

- **Backend:** Python 3.11+, FastAPI, Pydantic
- **Inference:** ONNX Runtime (CPU first, GPU optional)
- **Candidate models** (all run locally): PaddleOCR or Tesseract for OCR; InsightFace (ArcFace) for face match; a MiniFASNet-style model for liveness
- **Storage:** SQLite or PostgreSQL on the same host, with application-level encryption (AES-GCM) for PII fields
- **Frontend:** [DECIDE] plain web app vs mobile app

## 6. Data handling

- Images are processed in memory where possible and are not written to disk unencrypted.
- Stored records hold the decision, confidence scores, and encrypted extracted fields.
- [DECIDE] Retention period for images and extracted data, and the deletion process.
- [DECIDE] Where encryption keys live (local file, OS keystore, HSM).

## 7. Open questions

- [DECIDE] **Deployment:** on-device, on-premise server, or air-gapped machine?
- [DECIDE] **Documents:** which ID types and countries are in scope first?
- [DECIDE] **Decision rules:** score thresholds for auto-approve vs manual review.
- [DECIDE] **Compliance:** which regulations apply (e.g. GDPR, local KYC/AML rules)?
