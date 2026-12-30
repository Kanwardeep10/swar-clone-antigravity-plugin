"""Bilingual voice profile storage with automatic Hindi/English clip routing."""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .audio_utils import analyze_audio_quality, convert_and_clean_reference
from .config import get_data_dir

VOICE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def sanitize_voice_id(name: str) -> str:
    """Normalize a user-supplied voice name into a safe filesystem slug."""
    slug = re.sub(r"[^a-z0-9_-]+", "_", name.strip().lower()).strip("_-")
    if not slug or not VOICE_ID_RE.match(slug):
        raise ValueError(
            f"Invalid voice name '{name}'. Use letters, digits, underscores, or hyphens."
        )
    return slug


@dataclass
class VoiceClip:
    """A cleaned reference clip for a specific language (hi or en)."""

    language: str  # hi | en
    audio_path: str
    transcript: str = ""
    duration_sec: float = 0.0
    sample_rate: int = 24000
    quality: dict[str, Any] = field(default_factory=dict)


@dataclass
class VoiceProfile:
    """Persistent profile representing one speaker's cloned voice."""

    voice_id: str
    display_name: str
    consent_confirmed: bool = True
    clips: dict[str, VoiceClip] = field(default_factory=dict)
    lora_checkpoints: dict[str, str] = field(default_factory=dict)
    preferred_engine: str = "auto"
    style_notes: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "voice_id": self.voice_id,
            "display_name": self.display_name,
            "consent_confirmed": self.consent_confirmed,
            "clips": {k: asdict(v) for k, v in self.clips.items()},
            "lora_checkpoints": dict(self.lora_checkpoints),
            "preferred_engine": self.preferred_engine,
            "style_notes": self.style_notes,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VoiceProfile":
        raw_clips = data.get("clips", {})
        clips = {k: VoiceClip(**v) for k, v in raw_clips.items()}
        return cls(
            voice_id=data["voice_id"],
            display_name=data.get("display_name", data["voice_id"]),
            consent_confirmed=bool(data.get("consent_confirmed", True)),
            clips=clips,
            lora_checkpoints=dict(data.get("lora_checkpoints", {})),
            preferred_engine=data.get("preferred_engine", "auto"),
            style_notes=data.get("style_notes", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def select_clip_for_language(self, target_language: str) -> VoiceClip:
        """Select the best reference clip for Hindi, English, or Hinglish."""
        lang = target_language.lower()
        if lang == "hinglish":
            # Prefer Hindi clip for Hinglish Indian cadence; fall back to English
            for candidate in ("hi", "en"):
                if candidate in self.clips:
                    return self.clips[candidate]
        if lang in self.clips:
            return self.clips[lang]
        # Cross-lingual fallback if only one language clip is enrolled
        for fallback in ("hi", "en"):
            if fallback in self.clips:
                return self.clips[fallback]
        if self.clips:
            return next(iter(self.clips.values()))
        raise ValueError(f"Voice profile '{self.voice_id}' has no enrolled audio clips.")


def try_auto_transcribe(audio_path: Path, language: str | None = None) -> str:
    """Attempt automatic transcription using faster-whisper if installed."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        return ""
    try:
        model = WhisperModel("small", device="auto", compute_type="int8")
        lang_arg = language if language in ("hi", "en") else None
        segments, _ = model.transcribe(str(audio_path), language=lang_arg)
        return " ".join(seg.text.strip() for seg in segments).strip()
    except Exception:
        return ""


class VoiceStore:
    """Filesystem-backed repository of enrolled speaker profiles."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or get_data_dir()
        self.voices_dir = self.data_dir / "voices"
        self.voices_dir.mkdir(parents=True, exist_ok=True)

    def _profile_dir(self, voice_id: str) -> Path:
        return self.voices_dir / sanitize_voice_id(voice_id)

    def _profile_path(self, voice_id: str) -> Path:
        return self._profile_dir(voice_id) / "profile.json"

    def list_voices(self) -> list[VoiceProfile]:
        profiles: list[VoiceProfile] = []
        if not self.voices_dir.exists():
            return profiles
        for entry in sorted(self.voices_dir.iterdir()):
            prof_file = entry / "profile.json"
            if prof_file.is_file():
                try:
                    data = json.loads(prof_file.read_text(encoding="utf-8"))
                    profiles.append(VoiceProfile.from_dict(data))
                except (json.JSONDecodeError, KeyError, OSError):
                    continue
        return profiles

    def get_voice(self, voice_id: str) -> VoiceProfile:
        prof_path = self._profile_path(voice_id)
        if not prof_path.exists():
            raise FileNotFoundError(
                f"Voice profile '{voice_id}' not found. Enroll it first using enroll_voice."
            )
        return VoiceProfile.from_dict(json.loads(prof_path.read_text(encoding="utf-8")))

    def delete_voice(self, voice_id: str) -> bool:
        import shutil

        pdir = self._profile_dir(voice_id)
        if not pdir.exists():
            return False
        shutil.rmtree(pdir)
        return True

    def enroll_voice(
        self,
        voice_id: str,
        audio_path: Path,
        language: str = "hi",
        transcript: str = "",
        display_name: str = "",
        consent_confirmed: bool = True,
        preferred_engine: str = "auto",
        style_notes: str = "",
        auto_transcribe: bool = True,
    ) -> tuple[VoiceProfile, VoiceClip]:
        """Enroll or update a Hindi or English reference clip for a speaker profile."""
        if not consent_confirmed:
            raise PermissionError(
                "Explicit speaker consent is required before enrolling a voice profile."
            )

        lang = language.lower().strip()
        if lang not in ("hi", "en"):
            raise ValueError("Clip language must be 'hi' (Hindi) or 'en' (English).")

        slug = sanitize_voice_id(voice_id)
        pdir = self._profile_dir(slug)
        pdir.mkdir(parents=True, exist_ok=True)

        now = dt.datetime.now(dt.timezone.utc).isoformat()
        prof_path = self._profile_path(slug)
        if prof_path.exists():
            profile = VoiceProfile.from_dict(json.loads(prof_path.read_text(encoding="utf-8")))
            if display_name:
                profile.display_name = display_name
            if preferred_engine != "auto":
                profile.preferred_engine = preferred_engine
            if style_notes:
                profile.style_notes = style_notes
            profile.updated_at = now
        else:
            profile = VoiceProfile(
                voice_id=slug,
                display_name=display_name or slug,
                consent_confirmed=True,
                preferred_engine=preferred_engine,
                style_notes=style_notes,
                created_at=now,
                updated_at=now,
            )

        cleaned_wav = pdir / f"ref_{lang}.wav"
        convert_and_clean_reference(
            src_path=Path(audio_path),
            dst_path=cleaned_wav,
            target_sr=24000,
            trim=True,
            normalize=True,
        )
        quality = analyze_audio_quality(cleaned_wav)

        final_transcript = transcript.strip()
        if not final_transcript and auto_transcribe:
            final_transcript = try_auto_transcribe(cleaned_wav, language=lang)

        clip = VoiceClip(
            language=lang,
            audio_path=str(cleaned_wav),
            transcript=final_transcript,
            duration_sec=quality.duration_sec,
            sample_rate=quality.sample_rate,
            quality=quality.to_dict(),
        )
        profile.clips[lang] = clip
        self._save(profile)
        return profile, clip

    def attach_lora(self, voice_id: str, engine: str, checkpoint_path: Path) -> VoiceProfile:
        """Register a fine-tuned LoRA checkpoint path on an existing voice profile."""
        profile = self.get_voice(voice_id)
        ckpt = Path(checkpoint_path).expanduser().resolve()
        if not ckpt.exists():
            raise FileNotFoundError(f"LoRA checkpoint path not found: {ckpt}")
        profile.lora_checkpoints[engine.lower()] = str(ckpt)
        profile.updated_at = dt.datetime.now(dt.timezone.utc).isoformat()
        self._save(profile)
        return profile

    def _save(self, profile: VoiceProfile) -> None:
        prof_path = self._profile_path(profile.voice_id)
        prof_path.parent.mkdir(parents=True, exist_ok=True)
        prof_path.write_text(
            json.dumps(profile.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
