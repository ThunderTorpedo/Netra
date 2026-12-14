"""
Tests for Dual-Tier DR Classification & Optical Restoration.
"""

import io
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.tier1_cnn import Tier1HospitalCNN
from app.utils.image_processing import apply_optical_restoration


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _make_sample_fundus(width: int = 400, height: int = 400) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 2] = 160
    image[:, :, 1] = 80
    noise = np.random.RandomState(42).randint(0, 40, (height, width, 3), dtype=np.uint8)
    image = cv2.add(image, noise)
    _, buffer = cv2.imencode(".jpg", image)
    return buffer.tobytes()


class TestDualTierClassification:
    def test_tier1_model_parameter_count(self):
        """Verify Tier 1 Hospital CNN has ~103M parameters as specified in the paper."""
        model = Tier1HospitalCNN(num_classes=5)
        params = model.total_parameters()
        assert 100_000_000 < params < 105_000_000

    def test_optical_restoration_output_shape_and_range(self):
        """Verify CLAHE + unsharp restoration preserves dimensions and uint8 bounds."""
        img = np.random.randint(50, 200, (224, 224, 3), dtype=np.uint8)
        restored = apply_optical_restoration(img)
        assert restored.shape == (224, 224, 3)
        assert restored.dtype == np.uint8
        assert restored.min() >= 0
        assert restored.max() <= 255

    def test_analyze_hospital_tier(self, client: TestClient):
        """Verify /analyze defaults to or accepts tier=hospital."""
        img_bytes = _make_sample_fundus()
        response = client.post(
            "/internal/ai/analyze?tier=hospital",
            files={"file": ("fundus.jpg", io.BytesIO(img_bytes), "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["screening_result"]["tier_used"] == "hospital"
        model_name = data["screening_result"]["model_name"]
        assert "ConvNeXt-Tier1-Hospital" in model_name or "Custom-Conv2D-Tier1-Hospital" in model_name

    def test_analyze_edge_tier(self, client: TestClient):
        """Verify /analyze with tier=edge."""
        img_bytes = _make_sample_fundus()
        response = client.post(
            "/internal/ai/analyze?tier=edge",
            files={"file": ("fundus.jpg", io.BytesIO(img_bytes), "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["screening_result"]["tier_used"] == "edge"

    def test_analyze_auto_triage_mode(self, client: TestClient):
        """Verify /analyze in auto mode returns valid screening result."""
        img_bytes = _make_sample_fundus()
        response = client.post(
            "/internal/ai/analyze?tier=auto",
            files={"file": ("fundus.jpg", io.BytesIO(img_bytes), "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["screening_result"]["tier_used"] in ["hospital", "edge"]

    def test_model_info_returns_both_tiers(self, client: TestClient):
        """Verify /model-info reports specifications for Tier 1 and Tier 2."""
        data = client.get("/internal/ai/model-info").json()
        assert "tier1_hospital" in data
        assert "tier2_edge" in data
        tier1 = data["tier1_hospital"]
        assert tier1["parameters"] > 40_000_000
        if tier1["weights_loaded"] and "convnext" in tier1.get("architecture", ""):
            assert tier1["accuracy_aptos"] == "84.18%"
        else:
            assert tier1["accuracy_aptos"] == "95.27%"
