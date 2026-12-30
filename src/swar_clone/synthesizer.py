"""High-level synthesis pipeline uniting normalization, voice routing, engines, and stitching."""

from __future__ import annotations

import datetime as dt
import tempfile
import uuid
from pathlib import Path
from typing import Any

from .audio_utils import export_audio_format, stitch_wav_files
from .config import SwarConfig, get_data_dir
from .engines import SynthesisRequest, SynthesisResult, TTSEngine, create_engine, resolve_engine_name
from .text_normalizer import normalize_text
from .voice_store import VoiceStore


class VoiceSynthesizer:
    """Orchestrates end-to-end voice cloning synthesis across local and remote engines."""

    def __init__(
        self,
        config: SwarConfig | None = None,
        store: VoiceStore | None = None,
        data_dir: Path | None = None,
    ) -> None:
        self.data_dir = data_dir or get_data_dir()
        self.config = config or SwarConfig.load(self.data_dir)
        self.store = store or VoiceStore(self.data_dir)
        self._engine_cache: dict[str, TTSEngine] = {}

    def get_engine(self, engine_name: str) -> TTSEngine:
        key = engine_name.lower()
        if key not in self._engine_cache:
            self._engine_cache[key] = create_engine(key, self.config)
        return self._engine_cache[key]

    def synthesize(
        self,
        text: str,
        voice_id: str,
        language: str = "auto",
        engine: str = "auto",
        output_path: Path | None = None,
        output_format: str | None = None,
        normalize: bool | None = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        style_prompt: str = "",
        seed: int | None = None,
        custom_engine: TTSEngine | None = None,
    ) -> SynthesisResult:
        """Synthesize text in an enrolled speaker's voice (Hindi, English, or Hinglish)."""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        profile = self.store.get_voice(voice_id)
        use_norm = self.config.normalize_text if normalize is None else normalize

        if use_norm:
            norm = normalize_text(
                text,
                language=language,
                max_chunk_chars=self.config.max_chunk_chars,
            )
            chunks = norm.chunks
            target_lang = norm.target_language
            normalized_full = norm.normalized_text
        else:
            from .text_normalizer import chunk_text, detect_language

            target_lang = detect_language(text) if language == "auto" else language.lower()
            chunks = chunk_text(text.strip(), max_chars=self.config.max_chunk_chars)
            normalized_full = text.strip()

        if not chunks:
            raise ValueError("No speakable text remained after normalization.")

        clip = profile.select_clip_for_language(target_lang)
        ref_audio_path = Path(clip.audio_path)
        if not ref_audio_path.exists():
            raise FileNotFoundError(
                f"Reference audio for voice '{voice_id}' ({clip.language}) is missing: {ref_audio_path}"
            )

        requested_engine = engine if engine != "auto" else profile.preferred_engine
        has_voxcpm_lora = "voxcpm2" in profile.lora_checkpoints

        if custom_engine is not None:
            active_engine = custom_engine
            engine_name = custom_engine.name
        else:
            engine_name = resolve_engine_name(
                requested=requested_engine,
                config=self.config,
                language=target_lang,
                has_voxcpm_lora=has_voxcpm_lora,
            )
            active_engine = self.get_engine(engine_name)
            if not active_engine.is_available():
                raise RuntimeError(
                    f"Selected TTS engine '{engine_name}' is not installed or configured.\n"
                    f"Run `python scripts/install_engine.py --engine {engine_name}` to install locally, "
                    "or configure a remote GPU server with `configure_backend(mode='remote', remote_url=...)`."
                )

        lora_path: Path | None = None
        if engine_name in profile.lora_checkpoints:
            candidate = Path(profile.lora_checkpoints[engine_name])
            if candidate.exists():
                lora_path = candidate

        fmt = (output_format or self.config.output_format or "wav").lower().lstrip(".")
        if output_path is None:
            out_dir = self.data_dir / "outputs"
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
            out_file = out_dir / f"{profile.voice_id}_{target_lang}_{stamp}_{uuid.uuid4().hex[:6]}.{fmt}"
        else:
            out_file = Path(output_path).expanduser().resolve()
            if out_file.suffix:
                fmt = out_file.suffix.lower().lstrip(".")

        with tempfile.TemporaryDirectory(prefix="swar_chunks_") as tmp_str:
            tmp_dir = Path(tmp_str)
            chunk_wavs: list[Path] = []
            last_sr = 24000
            for idx, chunk in enumerate(chunks):
                chunk_wav = tmp_dir / f"chunk_{idx:04d}.wav"
                req = SynthesisRequest(
                    text=chunk,
                    language=target_lang,
                    voice_id=profile.voice_id,
                    ref_audio_path=ref_audio_path,
                    ref_text=clip.transcript,
                    ref_language=clip.language,
                    lora_path=lora_path,
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                    style_prompt=style_prompt or profile.style_notes,
                    seed=seed,
                )
                wav_p, last_sr = active_engine.synthesize_chunk(req, chunk_wav)
                chunk_wavs.append(wav_p)

            stitched_wav = tmp_dir / "stitched.wav"
            _, sr, duration_sec = stitch_wav_files(chunk_wavs, stitched_wav)
            final_path = export_audio_format(stitched_wav, out_file, audio_format=fmt)

        metadata: dict[str, Any] = {
            "voice_id": profile.voice_id,
            "reference_clip_language": clip.language,
            "used_lora": str(lora_path) if lora_path else None,
            "normalized_text": normalized_full,
            "chunks_count": len(chunks),
            "format": fmt,
        }
        return SynthesisResult(
            audio_path=final_path,
            sample_rate=sr or last_sr,
            duration_sec=duration_sec,
            engine_name=engine_name,
            language=target_lang,
            metadata=metadata,
        )
