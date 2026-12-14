"""Liveness / readiness endpoint (GET /internal/ai/health)."""

from __future__ import annotations

import time

from fastapi import APIRouter, Request

from app.schemas.responses import HealthResponse

router = APIRouter()

_start_time: float = 0.0


def set_start_time(t: float) -> None:
    global _start_time
    _start_time = t


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness / readiness probe",
    tags=["Ops"],
)
async def health_check(request: Request) -> HealthResponse:
    pipeline = getattr(request.app.state, "pipeline", None)
    model_loaded = bool(pipeline and pipeline.models_loaded)

    return HealthResponse(
        status="healthy" if pipeline is not None else "unhealthy",
        model_loaded=model_loaded,
        uptime_seconds=round(time.time() - _start_time, 1),
    )
