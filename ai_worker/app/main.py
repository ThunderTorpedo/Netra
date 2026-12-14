"""FastAPI application entry point for the NETRA AI worker."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes import analyze, health, model_info, quality_check
from app.routes.health import set_start_time
from app.services.pipeline import InferencePipeline

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("netra.ai_worker")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting NETRA-AI Worker...")
    set_start_time(time.time())

    pipeline = InferencePipeline()
    app.state.pipeline = pipeline

    if pipeline.classifier.stub_mode:
        logger.warning("Classifier running in stub mode (no weights loaded)")
    else:
        logger.info("Classifier loaded from weights")

    if pipeline.detector.stub_mode:
        logger.warning("Detector running in stub mode (no weights loaded)")
    else:
        logger.info("Detector loaded from weights")

    logger.info("NETRA-AI Worker ready on port %d", settings.port)
    yield
    logger.info("NETRA-AI Worker shutting down")


app = FastAPI(
    title="NETRA-AI Worker",
    description="Stateless AI inference microservice for Diabetic Retinopathy screening.",
    version="0.1.0",
    docs_url="/internal/ai/docs",
    redoc_url="/internal/ai/redoc",
    openapi_url="/internal/ai/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/internal/ai")
app.include_router(model_info.router, prefix="/internal/ai")
app.include_router(quality_check.router, prefix="/internal/ai")
app.include_router(analyze.router, prefix="/internal/ai")
