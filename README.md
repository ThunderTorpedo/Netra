# NETRA AI

NETRA AI is a FastAPI inference service and PyTorch training pipeline for five-stage Diabetic Retinopathy (DR) grading on the APTOS 0-4 scale (`No DR`, `Mild`, `Moderate`, `Severe`, `Proliferative`). It supports both a heavy workstation model and a lightweight edge model, along with image quality filtering and contrast enhancement before inference.

## Pipeline Overview

When an image is posted to `/internal/ai/analyze`, it goes through four steps:

1. **Quality check (`ai_worker/app/services/quality.py`):** Computes blur via Laplacian variance and checks exposure while masking out dark circular border padding. Low-quality scans return `RETAKE_REQUIRED` immediately.
2. **Optical restoration (`ai_worker/app/utils/image_processing.py`):** Applies CLAHE on the luminance channel in CIE L*a*b* space followed by Gaussian unsharp masking to bring out vessels and lesions.
3. **Dual-tier classification (`ai_worker/app/services/classifier.py`):**
   * `hospital`: `ConvNeXt-Base` (`256x256`), trained on a class-balanced 28k APTOS 2019 pipeline.
   * `edge`: `EfficientNet-B0` (`224x224`) for lower-resource CPU environments.
   * `auto`: Runs `edge` first and escalates to `hospital` when `grade >= 2` or confidence is below `0.60`.
4. **Lesion detection and referral verdict (`ai_worker/app/services/pipeline.py`):** Outputs normalized lesion bounding boxes and returns either `URGENT_REFERRAL` (`grade >= 2` or `referable_probability >= 0.40`) or `ROUTINE_ANNUAL_CHECK`.

## Evaluation Results (APTOS 2019 Test Split, 550 Scans)

| Metric | Tier 1 (`ConvNeXt-Base`) |
|---|---:|
| 5-Grade Accuracy | 84.18% |
| Quadratic Weighted Kappa (QWK) | 0.9065 |
| Referable Sensitivity (Grade >= 2) | 94.17% |
| Referable Specificity | 93.27% |
| GPU Inference Latency | ~24.3 ms / scan (RTX 4060 Laptop) |

## Repository Layout

* `ai_worker/` - FastAPI server, Pydantic schemas, IQA, model loaders, and 25 unit/integration tests
* `training/` - Colab notebooks, training scripts (`train_convnext.py`, `train_cnn.py`), evaluation (`evaluate.py`), CLI inference (`infer.py`), and model configs
* `docs/` - Research paper draft and diagrams
* `docker-compose.yml` - Local setup for `ai_worker` and PostgreSQL

## API Endpoints & Selecting Tiers

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/internal/ai/quality-check` | Runs blur and exposure checks (`GRADABLE` / `RETAKE_REQUIRED`) |
| `POST` | `/internal/ai/analyze` | Runs the full pipeline (`?tier=hospital\|edge\|auto&restore=true\|false`) |
| `GET` | `/internal/ai/health` | Service health and model-load status |
| `GET` | `/internal/ai/model-info` | Active model architecture, parameter count, and input size |

### Choosing Tier 1 vs. Tier 2 vs. Auto Mode

Pass the `tier` query parameter on `POST /internal/ai/analyze`:

* **`?tier=hospital` (default):** Runs Tier 1 (`ConvNeXt-Base`) directly.
* **`?tier=edge`:** Runs Tier 2 (`EfficientNet-B0`) directly.
* **`?tier=auto`:** Automatically selects between Tier 2 and Tier 1 per scan:
  1. Screens the image with **Tier 2 (`EfficientNet-B0`)** first.
  2. If the scan is non-referable (`grade < 2`) and confident (`confidence >= 0.60`), it returns the fast Tier 2 result (`escalated: false`).
  3. If Tier 2 predicts referable DR (`grade >= 2`) or low confidence (`confidence < 0.60`), it automatically escalates the scan to **Tier 1 (`ConvNeXt-Base`)** and returns the Tier 1 diagnosis along with `escalated: true`, `tier2_grade`, and `tier2_referable_probability`.

## Setup & Usage

### Run the FastAPI worker and tests
```bash
cd ai_worker
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

pytest tests/ -v
uvicorn app.main:app --reload --port 8000
```

### Interactive browser UI or curl
* **Browser (Swagger UI):** Open `http://localhost:8000/internal/ai/docs`, expand `POST /internal/ai/analyze`, click **Try it out**, pick `hospital`, `edge`, or `auto` from the `tier` dropdown, upload a scan, and click **Execute**.
* **Command line (`curl`):**
```bash
# Tier 1 (Hospital workstation)
curl -X POST "http://localhost:8000/internal/ai/analyze?tier=hospital" -F "file=@scan.jpg"

# Tier 2 (Edge lightweight)
curl -X POST "http://localhost:8000/internal/ai/analyze?tier=edge" -F "file=@scan.jpg"

# Auto tier selection (Tier 2 with automatic escalation to Tier 1)
curl -X POST "http://localhost:8000/internal/ai/analyze?tier=auto" -F "file=@scan.jpg"
```

### Model weights
Trained `.pt` files are too large for Git (>100 MB) and are hosted under [GitHub Releases (`v1.0.0`)](https://github.com/ThunderTorpedo/Netra/releases/tag/v1.0.0):
* `hospital_cnn.pt` (Tier 1 `ConvNeXt-Base`)
* `classifier.pt` (Tier 2 `EfficientNet-B0`)

When you start the FastAPI server or run `training/infer.py`, any missing weights in `ai_worker/model/weights/` are **downloaded automatically on first run** (set `AUTO_DOWNLOAD_WEIGHTS=false` to disable). If weights cannot be fetched offline, the API falls back to deterministic mock outputs so tests and endpoints still run.

### CLI inference & evaluation
```bash
# Run inference on one scan (Tier 1 hospital or Tier 2 edge)
python training/infer.py --image path/to/scan.jpg --tier hospital
python training/infer.py --image path/to/scan.jpg --tier edge

# Evaluate on local APTOS dataset (expects training/data/aptos_224)
python training/evaluate.py --tier hospital
```

### Docker
```bash
docker compose up --build
```

## Future Scope

The APTOS 2019 pipeline and the 5-grade DR classifiers (`hospital_cnn.pt` and `classifier.pt`) are trained and integrated. Next planned additions:

* **Spring Boot Backend:** Patient persistence (PostgreSQL + Flyway), authentication, and referral routing calling `/internal/ai/analyze`.
* **Web Frontend:** Next.js interface for scan uploads, retake warnings, and visual review.
* **Lesion Detector (`detector.pt`):** Train dedicated bounding-box weights for microaneurysms, haemorrhages, and exudates.
* **Edge Quantization:** Export Tier 2 to INT8 ONNX Runtime for faster CPU/tablet inference.

## License

[MIT](LICENSE)
