"""Abstract base contract for pluggable Swar Clone TTS engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SynthesisRequest:
    """Parameters passed to a TTS engine for single-chunk or full synthesis."""

    text: str
    language: str  # hi | en | hinglish
    voice_id: str
    ref_audio_path: Path
    ref_text: str = ""
    ref_language: str = "hi"
    lora_path: Path | None = None
    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    style_prompt: str = ""
    speed: float = 1.0
    seed: int | None = None


@dataclass
class SynthesisResult:
    """Audio output metadata returned by a TTS engine."""

    audio_path: Path
    sample_rate: int
    duration_sec: float
    engine_name: str
    language: str
    metadata: dict[str, Any]


class TTSEngine(ABC):
    """Base interface implemented by all local and remote TTS engines."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if dependencies or remote configuration are present."""

    @abstractmethod
    def synthesize_chunk(self, req: SynthesisRequest, out_wav: Path) -> tuple[Path, int]:
        """Generate a mono WAV file for a single text chunk and return (path, sample_rate)."""

    def close(self) -> None:
        """Optional cleanup hook for releasing GPU memory."""
        return None
