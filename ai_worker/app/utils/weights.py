"""Download helper for fetching model weights from GitHub Releases on first run."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_RELEASE_BASE_URL = "https://github.com/ThunderTorpedo/Netra/releases/download/v1.0.0"


def ensure_weight_file(
    path: Path,
    base_url: str = DEFAULT_RELEASE_BASE_URL,
    enabled: bool = True,
    timeout: int = 30,
) -> bool:
    """Ensure a weight file exists locally, downloading it from GitHub Releases if missing."""
    if path.exists():
        return True
    if not enabled:
        return False

    url = f"{base_url.rstrip('/')}/{path.name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    logger.info("Downloading weights from '%s' to '%s'...", url, path)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "netra-ai-worker"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp_path.replace(path)
        logger.info("Downloaded '%s' (%d bytes)", path.name, path.stat().st_size)
        return True
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        logger.warning("Could not download weights from '%s' (%s)", url, exc)
        return False
