"""Maya 2 Native (`maya3`) engine adapter (Apache-2.0 license).

Purpose-built by Maya Research for 11 Indian languages + English, including
zero-shot & cross-lingual voice cloning and code-mixed Hinglish at 24 kHz.
Requires Linux + NVIDIA GPU (12 GB+ VRAM recommended) with CUDA 12.8.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

from ..config import SwarConfig
from .base import SynthesisRequest, TTSEngine


class Maya2Engine(TTSEngine):
    """Adapter around MayaResearch/maya2-native (`maya3.Maya3TTS`)."""

    name = "maya2"

    def __init__(self, config: SwarConfig) -> None:
        self.config = config
        self._tts: Any = None
        self._registered: dict[str, str] = {}

    def is_available(self) -> bool:
        return importlib.util.find_spec("maya3") is not None

    def _load(self) -> Any:
        if self._tts is not None:
            return self._tts
        try:
            from maya3 import Maya3TTS  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Maya 2 Native (`maya3`) is not installed. Run on a CUDA 12.8 Linux GPU:\n"
                "  python scripts/install_engine.py --engine maya2"
            ) from exc

        self._tts = Maya3TTS.from_pretrained(
            self.config.maya2_model_id,
            max_seats=int(self.config.maya2_max_seats),
        )
        return self._tts

    def _ensure_voice_registered(self, tts: Any, req: SynthesisRequest) -> str:
        """Register the reference clip with Maya3TTS once per unique audio+transcript."""
        key_src = f"{req.voice_id}:{req.ref_audio_path}:{req.ref_text}:{req.ref_language}"
        digest = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:10]
        reg_name = f"swar_{req.voice_id}_{digest}"
        if self._registered.get(reg_name) == key_src:
            return reg_name

        ref_lang = "hi" if req.ref_language in ("hi", "hinglish") else "en"
        kwargs: dict[str, Any] = {
            "ref_audio": str(req.ref_audio_path),
            "lang": ref_lang,
        }
        if req.ref_text.strip():
            # Highest fidelity: in-context audio + ECAPA speaker embedding (`icl_spk`)
            kwargs["ref_text"] = req.ref_text.strip()
        else:
            # Embedding-only conditioning (`spk`) when no transcript is provided
            kwargs["mode"] = "spk"

        try:
            tts.register_voice(reg_name, **kwargs)
        except TypeError:
            kwargs.pop("mode", None)
            if "ref_text" not in kwargs:
                kwargs["ref_text"] = ""
            tts.register_voice(reg_name, **kwargs)

        self._registered[reg_name] = key_src
        return reg_name

    def synthesize_chunk(self, req: SynthesisRequest, out_wav: Path) -> tuple[Path, int]:
        import soundfile as sf  # type: ignore

        tts = self._load()
        reg_name = self._ensure_voice_registered(tts, req)
        lang_code = "hi" if req.language in ("hi", "hinglish") else "en"

        audio = tts.generate(
            req.text,
            lang=lang_code,
            voice=reg_name,
            normalize=bool(self.config.normalize_text),
        )
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sr = 24000
        sf.write(str(out_wav), audio, sr)
        return out_wav, sr

    def close(self) -> None:
        if self._tts is not None and hasattr(self._tts, "close"):
            try:
                self._tts.close()
            except Exception:
                pass
            self._tts = None
            self._registered.clear()
