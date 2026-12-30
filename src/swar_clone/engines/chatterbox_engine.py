"""Chatterbox Multilingual V3 + Hindi Single-Language adapter (MIT license).

Supports NVIDIA CUDA, Apple Silicon MPS, AMD ROCm, and CPU.
Requires only 5–10 seconds of clean reference audio (no transcript needed).
"""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path
from typing import Any

from ..config import SwarConfig, detect_hardware
from .base import SynthesisRequest, TTSEngine


class ChatterboxEngine(TTSEngine):
    """Adapter around ResembleAI's MIT-licensed Chatterbox Multilingual models."""

    name = "chatterbox"

    def __init__(self, config: SwarConfig) -> None:
        self.config = config
        self._mtl_model: Any = None
        self._hi_model: Any = None
        self._device: str = self._resolve_device()

    def _resolve_device(self) -> str:
        if self.config.device != "auto":
            return self.config.device
        hw = detect_hardware()
        return hw["recommended_device"]

    def is_available(self) -> bool:
        return importlib.util.find_spec("chatterbox") is not None

    def warmup(self) -> None:
        """Eagerly load Chatterbox Multilingual V3 weights onto GPU at server startup."""
        self._load_multilingual()

    def _load_multilingual(self) -> Any:
        if self._mtl_model is not None:
            return self._mtl_model
        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Chatterbox TTS is not installed. Run:\n"
                "  python scripts/install_engine.py --engine chatterbox"
            ) from exc

        # Try V3 checkpoint first when supported, falling back to default pretrained.
        t3_model = self.config.chatterbox_t3_model
        try:
            self._mtl_model = ChatterboxMultilingualTTS.from_pretrained(
                device=self._device,
                t3_model=t3_model,
            )
        except TypeError:
            self._mtl_model = ChatterboxMultilingualTTS.from_pretrained(device=self._device)
        return self._mtl_model

    def _load_hindi_specialist(self) -> Any:
        """Load ResembleAI/Chatterbox-Multilingual-hi dedicated Hindi finetune if available."""
        if os.environ.get("SWAR_CHATTERBOX_SINGLE_MODEL", "").strip().lower() in ("1", "true", "yes"):
            return self._load_multilingual()
        if self._hi_model is not None:
            return self._hi_model
        if not self.config.chatterbox_use_hindi_checkpoint:
            return self._load_multilingual()
        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore
            from huggingface_hub import snapshot_download  # type: ignore

            local_dir = snapshot_download(repo_id="ResembleAI/Chatterbox-Multilingual-hi")
            self._hi_model = ChatterboxMultilingualTTS.from_local(
                local_dir, device=self._device
            )
            return self._hi_model
        except Exception:
            # Graceful fallback to general multilingual checkpoint
            return self._load_multilingual()

    def synthesize_chunk(self, req: SynthesisRequest, out_wav: Path) -> tuple[Path, int]:
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore
        import torch  # type: ignore

        lang_id = "hi" if req.language in ("hi", "hinglish") else "en"
        if lang_id == "hi":
            model = self._load_hindi_specialist()
        else:
            model = self._load_multilingual()

        if req.seed is not None:
            torch.manual_seed(int(req.seed))

        kwargs: dict[str, Any] = {
            "language_id": lang_id,
            "audio_prompt_path": str(req.ref_audio_path),
            "exaggeration": float(req.exaggeration),
            "cfg_weight": float(req.cfg_weight),
        }

        t0 = time.monotonic()
        print(
            f"[chatterbox] Synthesizing {lang_id} chunk ({len(req.text)} chars) on {self._device}...",
            flush=True,
        )
        try:
            wav = model.generate(req.text, **kwargs)
        except TypeError:
            # Fallback if a single-language checkpoint omits language_id
            kwargs.pop("language_id", None)
            wav = model.generate(req.text, **kwargs)

        if hasattr(wav, "detach"):
            wav_np = wav.detach().cpu().float().numpy()
        else:
            wav_np = np.asarray(wav, dtype=np.float32)
        wav_np = np.asarray(wav_np, dtype=np.float32).squeeze()

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sr = int(getattr(model, "sr", 24000))
        sf.write(str(out_wav), wav_np, sr, subtype="PCM_16")
        print(
            f"[chatterbox] Chunk ready ({len(wav_np) / max(sr, 1):.1f}s audio) in {time.monotonic() - t0:.1f}s",
            flush=True,
        )
        return out_wav, sr
