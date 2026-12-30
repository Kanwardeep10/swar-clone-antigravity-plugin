"""Configuration, storage paths, and hardware/engine detection for Swar Clone."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_ENGINES = ("auto", "chatterbox", "maya2", "voxcpm2", "remote")
SUPPORTED_LANGUAGES = ("auto", "hi", "en", "hinglish")


def get_plugin_root() -> Path:
    """Return the plugin installation root directory."""
    env_root = os.environ.get("PLUGIN_ROOT") or os.environ.get("SWAR_PLUGIN_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    # src/swar_clone/config.py -> repo root is 3 parents up
    return Path(__file__).resolve().parents[2]


def get_data_dir() -> Path:
    """Return the persistent plugin data directory (uses PLUGIN_DATA when present)."""
    env_data = os.environ.get("SWAR_DATA_DIR") or os.environ.get("PLUGIN_DATA")
    if env_data:
        path = Path(env_data).expanduser().resolve()
    else:
        path = Path.home() / ".swar-clone"
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class SwarConfig:
    """Persistent user configuration for Swar Clone."""

    default_engine: str = "auto"
    device: str = "auto"  # auto | cuda | mps | cpu
    default_language: str = "auto"  # auto | hi | en | hinglish
    remote_url: str = ""
    remote_token: str = ""
    remote_engine: str = "auto"  # engine requested on remote GPU server
    chatterbox_use_hindi_checkpoint: bool = True
    chatterbox_t3_model: str = "v3"
    maya2_model_id: str = "maya-research/maya2-native"
    maya2_max_seats: int = 1
    voxcpm2_model_id: str = "openbmb/VoxCPM2"
    voxcpm2_load_denoiser: bool = False
    normalize_text: bool = True
    max_chunk_chars: int = 240
    output_format: str = "wav"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, data_dir: Path | None = None) -> "SwarConfig":
        base = data_dir or get_data_dir()
        cfg_path = base / "config.json"
        data: dict[str, Any] = {}
        if cfg_path.exists():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                data = {}

        # Environment overrides (useful for CI, Docker, or remote MCP setups)
        env_map = {
            "SWAR_ENGINE": "default_engine",
            "SWAR_DEVICE": "device",
            "SWAR_REMOTE_URL": "remote_url",
            "SWAR_REMOTE_TOKEN": "remote_token",
            "SWAR_REMOTE_ENGINE": "remote_engine",
            "SWAR_DEFAULT_LANGUAGE": "default_language",
        }
        for env_key, attr in env_map.items():
            val = os.environ.get(env_key)
            if val is not None and val != "":
                data[attr] = val

        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    def save(self, data_dir: Path | None = None) -> Path:
        base = data_dir or get_data_dir()
        base.mkdir(parents=True, exist_ok=True)
        cfg_path = base / "config.json"
        cfg_path.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        # Protect token if present
        try:
            os.chmod(cfg_path, 0o600)
        except OSError:
            pass
        return cfg_path

    def to_safe_dict(self) -> dict[str, Any]:
        """Return config dict with remote_token masked for display."""
        payload = asdict(self)
        if payload.get("remote_token"):
            tok = str(payload["remote_token"])
            payload["remote_token"] = f"{tok[:4]}...({len(tok)} chars)" if len(tok) > 6 else "***"
        return payload


def _has_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def detect_hardware() -> dict[str, Any]:
    """Inspect local CPU, GPU (CUDA / Apple MPS), VRAM, and audio tools."""
    info: dict[str, Any] = {
        "os": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "cuda_available": False,
        "mps_available": False,
        "gpu_name": None,
        "vram_gb": 0.0,
        "recommended_device": "cpu",
    }

    # First check torch if installed (most accurate)
    if _has_module("torch"):
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                info["cuda_available"] = True
                info["gpu_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["vram_gb"] = round(props.total_memory / (1024**3), 2)
                info["recommended_device"] = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                info["mps_available"] = True
                info["gpu_name"] = "Apple Silicon (MPS)"
                info["recommended_device"] = "mps"
        except Exception:
            pass

    # Fallback: probe nvidia-smi even if torch is not installed yet
    if not info["cuda_available"] and shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            if out:
                first = out.splitlines()[0].split(",")
                info["cuda_available"] = True
                info["gpu_name"] = first[0].strip()
                if len(first) > 1:
                    info["vram_gb"] = round(float(first[1].strip()) / 1024.0, 2)
                info["recommended_device"] = "cuda"
        except Exception:
            pass

    # Fallback: detect Apple Silicon Mac even before torch is installed
    if (
        not info["cuda_available"]
        and not info["mps_available"]
        and platform.system() == "Darwin"
        and platform.machine() == "arm64"
    ):
        info["mps_available"] = True
        info["gpu_name"] = "Apple Silicon (MPS)"
        info["recommended_device"] = "mps"

    return info


def detect_installed_engines(config: SwarConfig | None = None) -> dict[str, dict[str, Any]]:
    """Return availability status of all supported TTS & ASR backends."""
    cfg = config or SwarConfig.load()
    return {
        "chatterbox": {
            "installed": _has_module("chatterbox"),
            "license": "MIT",
            "languages": ["en", "hi", "21+ others"],
            "supports_cpu_or_mps": True,
            "recommended_vram_gb": 6,
            "install_hint": "python scripts/install_engine.py --engine chatterbox",
        },
        "maya2": {
            "installed": _has_module("maya3"),
            "license": "Apache-2.0",
            "languages": ["hi", "en", "hinglish", "10 other Indic languages"],
            "supports_cpu_or_mps": False,
            "recommended_vram_gb": 12,
            "install_hint": "python scripts/install_engine.py --engine maya2",
        },
        "voxcpm2": {
            "installed": _has_module("voxcpm"),
            "license": "Apache-2.0",
            "languages": ["en", "hi", "28+ others"],
            "supports_cpu_or_mps": True,
            "supports_lora": True,
            "output_sample_rate": 48000,
            "recommended_vram_gb": 8,
            "install_hint": "python scripts/install_engine.py --engine voxcpm2",
        },
        "remote": {
            "installed": True,
            "configured": bool(cfg.remote_url.strip()),
            "remote_url": cfg.remote_url.strip() or None,
            "license": "Depends on remote engine",
            "languages": ["hi", "en", "hinglish"],
            "supports_cpu_or_mps": True,
            "install_hint": "Configure via configure_backend(mode='remote', remote_url='https://...')",
        },
        "asr_whisper": {
            "installed": _has_module("faster_whisper"),
            "purpose": "Optional automatic transcription of reference voice clips",
            "install_hint": "pip install faster-whisper",
        },
    }


def recommend_engine(
    hardware: dict[str, Any] | None = None,
    engines: dict[str, dict[str, Any]] | None = None,
    config: SwarConfig | None = None,
    language: str = "auto",
) -> dict[str, str]:
    """Recommend the best engine given hardware, installed backends, and language."""
    hw = hardware or detect_hardware()
    eng = engines or detect_installed_engines(config)
    cfg = config or SwarConfig.load()

    if cfg.remote_url.strip() and cfg.default_engine in ("remote", "auto"):
        # If no local GPU and remote URL is configured, prefer remote
        if cfg.default_engine == "remote" or not (hw["cuda_available"] or hw["mps_available"]):
            return {
                "engine": "remote",
                "reason": "Remote GPU backend is configured and avoids slow local CPU synthesis.",
            }

    # If a specific local engine is already installed, prefer the best installed match
    if hw["cuda_available"]:
        vram = float(hw.get("vram_gb", 0.0))
        if language in ("hi", "hinglish") and vram >= 10.0 and eng["maya2"]["installed"]:
            return {
                "engine": "maya2",
                "reason": "NVIDIA GPU with >=10 GB VRAM and Maya 2 Native installed (best Hindi/Hinglish).",
            }
        if vram >= 8.0 and eng["voxcpm2"]["installed"]:
            return {
                "engine": "voxcpm2",
                "reason": "NVIDIA GPU with >=8 GB VRAM and VoxCPM2 installed (48 kHz + LoRA support).",
            }
        if eng["chatterbox"]["installed"]:
            return {
                "engine": "chatterbox",
                "reason": "Chatterbox Multilingual is installed and runs smoothly on CUDA.",
            }
        # Nothing installed yet: give installation recommendation
        if vram >= 12.0 and language in ("hi", "hinglish"):
            return {
                "engine": "maya2",
                "reason": "12 GB+ NVIDIA GPU detected; Maya 2 Native is best for Hindi/Hinglish (install via install_engine.py).",
            }
        if vram >= 8.0:
            return {
                "engine": "voxcpm2",
                "reason": "8 GB+ NVIDIA GPU detected; VoxCPM2 (48 kHz + LoRA) or Chatterbox Multilingual recommended.",
            }
        return {
            "engine": "chatterbox",
            "reason": "Lightweight 0.5B Chatterbox Multilingual fits smaller NVIDIA GPUs best.",
        }

    if hw["mps_available"]:
        return {
            "engine": "chatterbox",
            "reason": "Apple Silicon (MPS) detected; Chatterbox Multilingual runs locally with MPS acceleration.",
        }

    return {
        "engine": "remote" if cfg.remote_url.strip() else "chatterbox",
        "reason": (
            "No local GPU detected. Connect a free/cheap Colab or RunPod GPU via Remote mode for fast synthesis, "
            "or use Chatterbox Multilingual on CPU for offline batch generation."
        ),
    }
