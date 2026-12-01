# Model files

Model weights are **not committed** (`ml/models/` is gitignored). They are fetched once during setup, verified against the hashes below, and then used fully offline. The app itself never downloads anything.

Fetch and verify everything listed here:

```powershell
python scripts/fetch_models.py
```

| File | Used for | Source | License | Size | SHA-256 |
|---|---|---|---|---|---|
| `ml/models/tessdata/mrz.traineddata` | Tesseract model trained on MRZ text (reads `<` fillers and names far better than `eng`) | [DoubangoTelecom/tesseractMRZ](https://github.com/DoubangoTelecom/tesseractMRZ) `tessdata_best/`, commit `1e7adfecda5f3c9ae1fb12cf6b4b8c3958c63e46` | BSD-3-Clause | 11,396,382 bytes | `e44f5b7a6bdd3f382ef3bfa84ee0057f5897946a84a094c26910e0a124f3a9bd` |

| `ml/models/face/face_detection_yunet_2023mar.onnx` | YuNet face detector: finds faces and 5 landmarks | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) `models/face_detection_yunet/`, commit `48b10fa505aeb51fbd127fc60a5c660040e823b7` | MIT | 232,589 bytes | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `ml/models/face/face_recognition_sface_2021dec.onnx` | SFace face recognizer: 128-number face embedding | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) `models/face_recognition_sface/`, same commit | Apache-2.0 | 38,696,353 bytes | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

Tesseract's own `eng` model ships with the Tesseract installer and is used as a second opinion.

Why these face models: they run on OpenCV's built-in DNN module (no extra packages) and their licenses allow commercial use. The popular InsightFace models are more accurate but their weights are licensed for non-commercial research only.

## Adding a model

1. Pin it to an exact commit or release, never a branch.
2. Add it to `MODELS` in `scripts/fetch_models.py` with its SHA-256.
3. Add a row to the table above with the source and license.
