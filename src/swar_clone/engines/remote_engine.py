"""Zero-dependency HTTP client for a remote Swar Clone GPU server (Colab / RunPod / Linux GPU)."""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..config import SwarConfig
from .base import SynthesisRequest, TTSEngine


class RemoteGPUEngine(TTSEngine):
    """Forwards voice-cloning synthesis to a remote Swar Clone GPU server over HTTPS."""

    name = "remote"

    def __init__(self, config: SwarConfig, timeout_sec: int = 300) -> None:
        self.config = config
        self.timeout_sec = timeout_sec

    def is_available(self) -> bool:
        return bool(self.config.remote_url.strip())

    def _base_url(self) -> str:
        url = self.config.remote_url.strip().rstrip("/")
        if not url:
            raise RuntimeError(
                "Remote GPU server URL is not configured. Run configure_backend("
                "mode='remote', remote_url='https://your-gpu-server') first."
            )
        return url

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, audio/wav",
        }
        if self.config.remote_token.strip():
            headers["Authorization"] = f"Bearer {self.config.remote_token.strip()}"
        return headers

    def check_health(self) -> dict[str, Any]:
        """Ping the remote GPU server's /health endpoint."""
        req = urllib.request.Request(
            f"{self._base_url()}/health",
            headers=self._headers(),
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def synthesize_chunk(self, req: SynthesisRequest, out_wav: Path) -> tuple[Path, int]:
        ref_bytes = Path(req.ref_audio_path).read_bytes()
        payload = {
            "text": req.text,
            "language": req.language,
            "voice_id": req.voice_id,
            "engine": self.config.remote_engine or "auto",
            "ref_audio_b64": base64.b64encode(ref_bytes).decode("ascii"),
            "ref_text": req.ref_text,
            "ref_language": req.ref_language,
            "exaggeration": req.exaggeration,
            "cfg_weight": req.cfg_weight,
            "style_prompt": req.style_prompt,
            "seed": req.seed,
            "normalize": False,  # Already normalized locally before chunking
        }
        body = json.dumps(payload).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self._base_url()}/v1/clone/speak",
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_req, timeout=self.timeout_sec) as resp:
                content_type = resp.headers.get("Content-Type", "")
                raw = resp.read()
                if "application/json" in content_type:
                    data = json.loads(raw.decode("utf-8"))
                    audio_bytes = base64.b64decode(data["audio_b64"])
                    sr = int(data.get("sample_rate", 24000))
                else:
                    audio_bytes = raw
                    sr = int(resp.headers.get("X-Sample-Rate", "24000"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Remote GPU server returned HTTP {exc.code}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach remote GPU server at {self._base_url()}: {exc.reason}"
            ) from exc

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(audio_bytes)
        return out_wav, sr
