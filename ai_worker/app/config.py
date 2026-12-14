"""Application settings loaded from environment variables / .env."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    # Model weights (relative to ai_worker root)
    tier1_weights_path: str = "model/weights/hospital_cnn.pt"
    tier2_weights_path: str = "model/weights/classifier.pt"
    detector_weights_path: str = "model/weights/detector.pt"
    auto_download_weights: bool = True
    weights_release_base_url: str = "https://github.com/ThunderTorpedo/Netra/releases/download/v1.0.0"

    # Tier routing & preprocessing
    default_tier: str = "hospital"  # "hospital", "edge", or "auto"
    enable_optical_restoration: bool = True
    escalation_confidence_threshold: float = 0.60

    # Image quality thresholds
    blur_threshold: float = 100.0
    exposure_low: int = 60
    exposure_high: int = 220

    # Referral threshold (kept low at 0.40 to favor sensitivity)
    referral_threshold: float = 0.40

    # CORS
    allowed_origins: str = "http://localhost:8080"

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[1]

    @property
    def tier1_weights(self) -> Path:
        return self.project_root / self.tier1_weights_path

    @property
    def tier2_weights(self) -> Path:
        return self.project_root / self.tier2_weights_path

    @property
    def detector_weights(self) -> Path:
        return self.project_root / self.detector_weights_path

    @property
    def origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",")]


settings = Settings()
