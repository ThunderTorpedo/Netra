# NETRA AI Worker

FastAPI inference service for Diabetic Retinopathy screening.

## Quick Start

```bash
cd ai_worker
python -m venv .venv
.venv\Scripts\activate        # Windows (or: source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
copy .env.example .env       # or: cp .env.example .env

uvicorn app.main:app --reload --port 8000
# API docs: http://localhost:8000/internal/ai/docs
```

## Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/internal/ai/quality-check` | Sharpness and exposure check |
| `POST` | `/internal/ai/analyze` | Full pipeline (IQA -> restoration -> grading -> lesion boxes) |
| `GET` | `/internal/ai/health` | Liveness and readiness check |
| `GET` | `/internal/ai/model-info` | Active model architecture, parameters, and input size |

## Stub Mode

If weight files are missing from `model/weights/`, the server automatically starts in stub mode and returns deterministic image-seeded mock predictions for API testing. Drop `hospital_cnn.pt` and `classifier.pt` into `model/weights/` and restart to enable real inference (see `model/README.md`).

## Testing

```bash
python -m pytest tests/ -v
```

## Docker

```bash
docker build -t netra-ai-worker .
docker run -p 8000:8000 netra-ai-worker
```

## Structure

```text
ai_worker/
├── app/
│   ├── main.py              # FastAPI app and lifespan model loading
│   ├── config.py            # Environment settings
│   ├── models/              # Tier 1 model definitions and checkpoint loader
│   ├── routes/              # API endpoints
│   ├── schemas/             # Pydantic response models
│   ├── services/            # IQA, classifier, lesion detector, pipeline
│   └── utils/               # OpenCV/PIL image helpers
├── model/
│   ├── weights/             # .pt weights (gitignored)
│   └── README.md
├── tests/                   # Unit and endpoint tests
├── Dockerfile
├── requirements.txt
└── .env.example
```
