# NETRA AI - Dual-Tier Diabetic Retinopathy Screening

NETRA AI is the deep learning inference microservice and model training pipeline for five-stage Diabetic Retinopathy (DR) grading on the APTOS 0–4 scale (`No DR`, `Mild`, `Moderate`, `Severe`, `Proliferative`). It pairs a lightweight edge model for fast screening with a larger workstation model for confirmatory grading, fronted by automated image quality assessment and contrast restoration.

*Developed as the AI backend and deep learning pipeline for the NETRA team project.*

![NETRA Workflow](docs/project_workflow.jpg)

## How It Works

Every scan sent to `POST /internal/ai/analyze` runs through four stages:

1. **Image Quality Check (`ai_worker/app/services/quality.py`):** Measures blur (Laplacian variance) and exposure (ignoring black circular background padding). Blurry or poorly exposed scans immediately return `RETAKE_REQUIRED`.
2. **Optical Restoration (`ai_worker/app/utils/image_processing.py`):** Enhances retinal vessel and lesion contrast using CIE $L^*a^*b^*$ L-channel CLAHE + Gaussian unsharp masking.
3. **Dual-Tier Classification (`ai_worker/app/services/classifier.py`):**
   * **`hospital` (Tier 1):** `ConvNeXt-Base` (`256×256`), trained on a class-balanced 28k APTOS 2019 pipeline.
   * **`edge` (Tier 2):** `EfficientNet-B0` (`224×224`) for low-resource CPU screening.
   * **`auto`:** Runs Tier 2 first and automatically escalates referable ($\text{Grade} \ge 2$) or low-confidence (`< 0.60`) scans to Tier 1.
4. **Lesion Detection & Referral Verdict (`ai_worker/app/services/pipeline.py`):** Returns normalized bounding boxes (currently deterministic stubs when `detector.pt` is absent) and outputs `URGENT_REFERRAL` ($\text{Grade} \ge 2$ or `referable_probability >= 0.40`) or `ROUTINE_ANNUAL_CHECK`.

## Results (APTOS 2019 Clean Test Split, 550 Scans)

| Metric | Tier 1 (`ConvNeXt-Base`) |
|---|---:|
| **5-Grade Accuracy** | **84.18%** |
| **Quadratic Weighted Kappa (QWK)** | **0.9065** |
| **Referable Sensitivity ($\text{Grade} \ge 2$)** | **94.17%** |
| **Referable Specificity** | **93.27%** |
| **GPU Inference Speed** | **~24.3 ms / scan** (RTX 4060 Laptop) |

*Note: Zero Grade 3 (Severe) or Grade 4 (Proliferative) scans were misclassified as Grade 0 (No DR).*

## Project Layout

```text
Netra/
├── ai_worker/              # FastAPI inference API, schemas, IQA, model loaders & tests
│   ├── app/                # Routes, pipeline, classifier, IQA, detector, schemas
│   ├── model/weights/      # Drop hospital_cnn.pt & classifier.pt here (gitignored)
│   ├── tests/              # 25 unit & API integration tests
│   └── Dockerfile
├── training/               # Training scripts, Colab notebooks, evaluation & configs
│   ├── notebooks/          # Train_Option2_Balanced_28k_Colab.ipynb + experiments
│   ├── configs/            # classifier_config.json & training history JSONs
│   ├── common.py           # Shared architectures, restoration & weight loaders
│   ├── train_convnext.py   # Local ConvNeXt fine-tuning
│   ├── train_cnn.py        # Legacy 5-layer CNN trainer
│   ├── evaluate.py         # Benchmark & confusion matrix script
│   ├── infer.py            # Single-image CLI inference
│   └── inspect_checkpoint.py
├── docs/                   # Paper draft & workflow diagram
├── docker-compose.yml      # Runs ai_worker + PostgreSQL locally
├── README.md
└── LICENSE
```

## API Endpoints (`ai_worker`)

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/internal/ai/quality-check` | Fast sharpness & exposure IQA gate (`GRADABLE` / `RETAKE_REQUIRED`) |
| `POST` | `/internal/ai/analyze` | Full pipeline (`?tier=hospital\|edge\|auto&restore=true\|false`) |
| `GET` | `/internal/ai/health` | Liveness/readiness probe |
| `GET` | `/internal/ai/model-info` | Active model architecture, parameter count, and input dimensions |

## Running Locally

### AI Worker & Tests
```bash
cd ai_worker
python -m venv .venv
.venv\Scripts\activate          # Windows (or: source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt

# Run the 25 unit & API integration tests
pytest tests/ -v

# Start the FastAPI server (docs at http://localhost:8000/internal/ai/docs)
uvicorn app.main:app --reload --port 8000
```

### Model Weights
Trained `.pt` weights exceed GitHub's 100 MB limit and are excluded from Git. Place trained weights in `ai_worker/model/weights/`:
* `hospital_cnn.pt` (Tier 1 `ConvNeXt-Base`)
* `classifier.pt` (Tier 2 `EfficientNet-B0`)

Without weight files, `ai_worker` starts cleanly in **stub mode** for API and integration testing.

### Standalone CLI Inference & Evaluation
```bash
# Single image
python training/infer.py --image path/to/scan.jpg --tier hospital

# Evaluate on local APTOS split (expects training/data/aptos_224)
python training/evaluate.py --tier hospital
```

### Docker
```bash
docker compose up --build
```

## Future Scope

*(Note: The APTOS 2019 dataset pipeline and the 5-stage DR classification models, Tier 1 `ConvNeXt-Base` (`hospital_cnn.pt`) and Tier 2 `EfficientNet-B0` (`classifier.pt`), are already trained, integrated, and verified. Only the items below are future extensions.)*

* **Spring Boot Backend Orchestrator:** Build patient record persistence (PostgreSQL + Flyway), authentication, and referral routing to consume `/internal/ai/analyze`.
* **Clinician & Technician Frontend:** Build a Next.js upload, quality-retake warning, and Grad-CAM/lesion review dashboard.
* **Lesion Bounding-Box Localization (`detector.pt`):** Currently `lesion_detector.py` returns deterministic stub boxes; training a dedicated object detector (microaneurysms, haemorrhages, exudates) is planned next.
* **Edge Optimization:** Export Tier 2 to INT8-quantized ONNX Runtime and benchmark end-to-end latency on CPU/tablet hardware.

## License

[MIT](LICENSE)
