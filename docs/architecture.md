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

Two layers on purpose: the in-process guard catches mistakes early (in tests), the network policy catches anything the guard misses. The firewall layer is in `infra/network-policies/` (Windows Firewall script, a check script that proves the block without contacting the internet, and a Linux nftables equivalent). It is installed by an administrator, not by the app. Known gap: on Windows, DNS lookups go through a system service the firewall rule doesn't cover (see that folder's README).

The capture page adds a third layer in the browser: a Content-Security-Policy that lets the page load from and send to this server only.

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

Status: all four stages are built. `POST /verify/document` checks the document, `POST /verify/face` compares faces, `POST /liveness/challenge` + `POST /liveness/verify` check liveness, and `POST /verify/kyc` does everything and returns the most severe decision.

### Lessons from the first real passport

Tested on a real Indian passport scan (sideways PDF) and a real selfie. Each problem below was invisible on generated images:

| Found | Fix |
|---|---|
| Scan was 90° sideways: MRZ not found; face similarity 0.003 for the same person (0.58 upright) | OCR tries upright first, then other rotations (Tesseract OSD's guess first). Face match picks the ID orientation where the detector is most confident |
| A repair inserted `<` before the document number and the checks passed by coincidence | `<` is only inserted next to existing fillers |
| Each engine read different fields right | Fields are merged from different readings, each with its own check digit |
| Merging took a wrong number from a noisy reading (1-in-10 check digit coincidence). **The composite check gives no extra protection for a passport number**: it uses the same weights | A field from a reading with other failed checks needs a second reading to agree. Unchecked fields use majority vote |
| `P<` read as `C<` or `PC`; `O` on a low-resolution scan | Type letter must be valid for the format; an impossible letter means `review`, not `rejected` |
| Selfie holding a PAN card: its 30 px photo counted as a second person | A face under 30% of the main face's size is a photo, not a person |

Results on that scan, including degraded copies: correct `approved` at all four rotations, with blur σ=1, at 50% scale (now `review` for the type letter) and at JPEG quality 15. `retake` (never wrong data) with blur σ≥2 or at 35% scale. Typical time is 3–6 s per KYC request, mostly Tesseract.

### Face match

YuNet finds the face on the ID (largest face, since many cards also print a small "ghost" portrait) and in the selfie (exactly one face required). SFace turns each into a 128-number embedding; cosine similarity decides:

| Similarity | Status | Decision |
|---|---|---|
| ≥ 0.45 (`FACE_MATCH_THRESHOLD`) | `match` | approved |
| 0.363 – 0.45 | `uncertain` | review |
| < 0.363 (`FACE_REVIEW_THRESHOLD`) | `no_match` | rejected |

0.363 is OpenCV's published SFace threshold, measured on the LFW benchmark of web photos. ID-vs-selfie pairs are harder (small printed photos, taken years earlier), so **both thresholds must be calibrated on real pairs** before production use. Face match alone does not prove the selfie is a live person: that's the liveness stage.

**Biometric data:** face images and embeddings are processed in memory only and are not logged or stored. Storing them needs an explicit retention and consent decision (section 6).

### Liveness

Challenge-response, using the face models already in place (no extra model):

1. `POST /liveness/challenge` returns a random, single-use challenge that expires in 2 minutes: look straight → both head turns in random order → look straight.
2. The client captures one photo per step and sends them with the challenge id to `POST /verify/kyc` (or `POST /liveness/verify`).
3. Each frame must show one person, in the requested pose, and the same person as the selfie.

**Why a photo can't pass:** the head turn is measured as the nose's offset from the midpoint between the eyes, divided by the eye distance. A real head is 3-D, so turning it moves the nose sideways (typically 0.25–0.5 for ~30°). A flat photo tilted in front of the camera keeps the nose near the centre. With the real selfie, a simulated printed copy tilted ±20–50° measured 0.007–0.084, against a required **0.20**. Sending one photo for every step measured 0.011 throughout and fails too.

| Outcome | When |
|---|---|
| `rejected` | Challenge reused (replay), or a different person in any frame or compared with the selfie |
| `retake` | Pose not as requested (also what a photo attack produces), no face or several people, poor quality, wrong number of frames, unknown or expired challenge |
| `approved` | Every step passed |

A full KYC check without liveness is at best `review` (`KYC_REQUIRE_LIVENESS`, default on). Front cameras that mirror images send `mirrored=true`.

**Not yet verified:** the 0.20 turn threshold is a textbook estimate; no real head-turn photos have been tested yet. **Not stopped by this design:** swapping between several photos taken at different angles, a pre-recorded video that happens to follow the random order, realistic masks, real-time deepfakes. A passive anti-spoofing model (screen and print texture detection) would be the next layer. Challenges are held in memory, so the server must run as a single process until a shared local store is added.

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

## Audit log

Every check (`/verify/document`, `/verify/face`, `/verify/kyc`, `/liveness/verify`) adds one line to `logs/audit.jsonl`, including failed checks. Each API response carries the same `check_id`, which the capture page shows as "Reference".

- **Recorded:** time, check type, decision, reason codes, which check digits passed, repairs, rotation, image quality, face similarity, liveness poses.
- **Never recorded:** images, names, document numbers, dates of birth or expiry, nationality or issuing country, face embeddings, reason messages (they can contain personal values). Fields are copied one by one from an allow-list (`app/services/audit_summary.py`); a test runs a full check with distinctive made-up personal data and searches the log for it.
- **Tamper evidence:** each entry stores the SHA-256 of its content and of the previous entry. `python scripts/verify_audit_log.py` reports the first edited, removed, inserted or reordered line. Rewriting the whole file and recomputing every hash isn't detected that way, so keep a copy of the printed latest hash elsewhere and check it later with `--anchor`.
- Single server process only (one writer). `AUDIT_LOG_ENABLED=false` turns it off; `AUDIT_LOG_PATH` moves it.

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
