"""TTS engine registry and automatic selection."""

from __future__ import annotations

from ..config import SwarConfig, detect_hardware, detect_installed_engines, recommend_engine
from .base import SynthesisRequest, SynthesisResult, TTSEngine
from .chatterbox_engine import ChatterboxEngine
from .maya2_engine import Maya2Engine
from .remote_engine import RemoteGPUEngine
from .voxcpm2_engine import VoxCPM2Engine

ENGINE_CLASSES: dict[str, type[TTSEngine]] = {
    "chatterbox": ChatterboxEngine,
    "maya2": Maya2Engine,
    "voxcpm2": VoxCPM2Engine,
    "remote": RemoteGPUEngine,
}


def resolve_engine_name(
    requested: str,
    config: SwarConfig,
    language: str = "auto",
    has_voxcpm_lora: bool = False,
) -> str:
    """Resolve 'auto' into a concrete engine name based on hardware and availability."""
    choice = (requested or "auto").lower().strip()
    if choice != "auto":
        if choice not in ENGINE_CLASSES:
            raise ValueError(
                f"Unknown engine '{choice}'. Supported: {', '.join(ENGINE_CLASSES.keys())}"
            )
        return choice

    if config.default_engine != "auto":
        return config.default_engine

    if has_voxcpm_lora:
        engines = detect_installed_engines(config)
        if engines["voxcpm2"]["installed"]:
            return "voxcpm2"

    hw = detect_hardware()
    engines = detect_installed_engines(config)
    rec = recommend_engine(hardware=hw, engines=engines, config=config, language=language)
    return rec["engine"]


def create_engine(engine_name: str, config: SwarConfig) -> TTSEngine:
    """Instantiate a concrete TTSEngine adapter by name."""
    cls = ENGINE_CLASSES.get(engine_name.lower())
    if cls is None:
        raise ValueError(
            f"Unknown engine '{engine_name}'. Supported: {', '.join(ENGINE_CLASSES.keys())}"
        )
    return cls(config)


__all__ = [
    "ChatterboxEngine",
    "ENGINE_CLASSES",
    "Maya2Engine",
    "RemoteGPUEngine",
    "SynthesisRequest",
    "SynthesisResult",
    "TTSEngine",
    "VoxCPM2Engine",
    "create_engine",
    "resolve_engine_name",
]
