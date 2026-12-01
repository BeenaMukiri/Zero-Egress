# Model files

Model weights are **not committed** (`ml/models/` is gitignored). They are fetched once during setup, verified against the hashes below, and then used fully offline. The app itself never downloads anything.

Fetch and verify everything listed here:

```powershell
python scripts/fetch_models.py
```

| File | Used for | Source | License | Size | SHA-256 |
|---|---|---|---|---|---|
| `ml/models/tessdata/mrz.traineddata` | Tesseract model trained on MRZ text (reads `<` fillers and names far better than `eng`) | [DoubangoTelecom/tesseractMRZ](https://github.com/DoubangoTelecom/tesseractMRZ) `tessdata_best/`, commit `1e7adfecda5f3c9ae1fb12cf6b4b8c3958c63e46` | BSD-3-Clause | 11,396,382 bytes | `e44f5b7a6bdd3f382ef3bfa84ee0057f5897946a84a094c26910e0a124f3a9bd` |

Tesseract's own `eng` model ships with the Tesseract installer and is used as a second opinion.

## Adding a model

1. Pin it to an exact commit or release, never a branch.
2. Add it to `MODELS` in `scripts/fetch_models.py` with its SHA-256.
3. Add a row to the table above with the source and license.
