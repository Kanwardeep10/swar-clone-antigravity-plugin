"""Chatterbox Multilingual V3 + Hindi Single-Language adapter (MIT license).

Supports NVIDIA CUDA, Apple Silicon MPS, AMD ROCm, and CPU.
Requires only 5–10 seconds of clean reference audio (no transcript needed).
"""

from __future__ import annotations

import importlib.util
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
        import torch  # type: ignore
        import torchaudio as ta  # type: ignore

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

        try:
            wav = model.generate(req.text, **kwargs)
        except TypeError:
            # Fallback if a single-language checkpoint omits language_id
            kwargs.pop("language_id", None)
            wav = model.generate(req.text, **kwargs)

        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = wav.detach().cpu().float()
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sr = int(getattr(model, "sr", 24000))
        ta.save(str(out_wav), wav, sr)
        return out_wav, sr
