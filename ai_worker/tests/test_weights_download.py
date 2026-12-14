"""Tests for the automatic GitHub Release weight downloader."""

from pathlib import Path
from unittest.mock import patch

from app.utils.weights import ensure_weight_file


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._offset = 0

    def read(self, size: int = -1) -> bytes:
        if self._offset >= len(self._payload):
            return b""
        if size < 0:
            chunk = self._payload[self._offset :]
            self._offset = len(self._payload)
            return chunk
        chunk = self._payload[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_ensure_weight_file_skips_when_present(tmp_path: Path):
    target = tmp_path / "hospital_cnn.pt"
    target.write_bytes(b"existing-weights")

    with patch("app.utils.weights.urllib.request.urlopen") as mock_open:
        assert ensure_weight_file(target) is True
        mock_open.assert_not_called()


def test_ensure_weight_file_respects_disabled_flag(tmp_path: Path):
    target = tmp_path / "hospital_cnn.pt"
    assert ensure_weight_file(target, enabled=False) is False
    assert not target.exists()


def test_ensure_weight_file_downloads_atomically(tmp_path: Path):
    target = tmp_path / "classifier.pt"

    with patch("app.utils.weights.urllib.request.urlopen", return_value=_FakeResponse(b"abc123")) as mock_open:
        ok = ensure_weight_file(target, base_url="https://example.com/releases/v1.0.0")
        assert ok is True
        assert target.read_bytes() == b"abc123"
        assert not (tmp_path / "classifier.pt.tmp").exists()
        req = mock_open.call_args[0][0]
        assert req.full_url == "https://example.com/releases/v1.0.0/classifier.pt"


def test_ensure_weight_file_handles_network_failure_gracefully(tmp_path: Path):
    target = tmp_path / "hospital_cnn.pt"

    with patch("app.utils.weights.urllib.request.urlopen", side_effect=OSError("offline")):
        ok = ensure_weight_file(target, base_url="https://example.com/releases/v1.0.0")
        assert ok is False
        assert not target.exists()
        assert not (tmp_path / "hospital_cnn.pt.tmp").exists()
