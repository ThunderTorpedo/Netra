"""Model metadata endpoint (GET /internal/ai/model-info)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.config import settings
from app.schemas.responses import ModelInfoResponse

router = APIRouter()


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Model metadata for audit traceability",
    tags=["Ops"],
)
async def model_info(request: Request) -> ModelInfoResponse:
    """Return metadata about the loaded classification and detection models."""
    pipeline = request.app.state.pipeline
    classifier = pipeline.classifier

    tier1_model = classifier.tier1_model
    if tier1_model:
        if hasattr(tier1_model, "total_parameters"):
            tier1_params = tier1_model.total_parameters()
        else:
            tier1_params = sum(p.numel() for p in tier1_model.parameters() if p.requires_grad)
    else:
        tier1_params = 87571589

    metrics = getattr(tier1_model, "checkpoint_metrics", {}) if tier1_model else {}
    is_convnext = "convnext" in str(getattr(tier1_model, "architecture", "")).lower()

    if is_convnext:
        val_acc = metrics.get("val_acc")
        qwk = metrics.get("qwk")
        tier1_accuracy = f"{val_acc * 100:.2f}%" if isinstance(val_acc, (int, float)) else "84.18%"
        tier1_qwk = round(float(qwk), 4) if isinstance(qwk, (int, float)) else 0.9065
        tier1_sens = "94.17%"
        tier1_spec = "93.27%"
    else:
        tier1_accuracy = "95.27%"
        tier1_qwk = None
        tier1_sens = "98.15%"
        tier1_spec = "94.98%"

    return ModelInfoResponse(
        classifier=classifier.MODEL_NAME,
        classifier_version=classifier.VERSION,
        detector=pipeline.detector.MODEL_NAME,
        detector_version=pipeline.detector.VERSION,
        input_size=list(classifier.active_input_size),
        stub_mode=classifier.stub_mode and pipeline.detector.stub_mode,
        active_tier=settings.default_tier,
        tier1_hospital={
            "name": classifier.tier1_name,
            "architecture": getattr(tier1_model, "architecture", "custom_conv2d"),
            "parameters": tier1_params,
            "input_size": list(getattr(tier1_model, "input_size", (224, 224))) if tier1_model else [224, 224],
            "accuracy_aptos": tier1_accuracy,
            "qwk": tier1_qwk,
            "binary_sensitivity": tier1_sens,
            "binary_specificity": tier1_spec,
            "weights_loaded": not classifier.tier1_stub_mode,
            "target": "Clinical Workstations & Central Hospital Servers",
        },
        tier2_edge={
            "name": classifier.TIER2_NAME,
            "parameters": 4010000,
            "input_size": [224, 224],
            "accuracy_aptos": "83.20% - 85.30%",
            "cpu_latency": "< 250 ms",
            "weights_loaded": not classifier.tier2_stub_mode,
            "target": "Point-of-Care & Rural Offline Screening",
        },
    )

