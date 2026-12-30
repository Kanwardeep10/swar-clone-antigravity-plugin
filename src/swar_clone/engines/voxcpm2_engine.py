"""VoxCPM2 engine adapter (Apache-2.0 license, 48 kHz + LoRA fine-tuning).

Supports:
  - Ultimate Hi-Fi Cloning (reference audio + exact transcript)
  - Controllable Voice Cloning (reference audio + optional style instruction)
  - Fine-tuned LoRA weights (`lora_weights_path`) for ~98% speaker similarity
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

from ..config import SwarConfig
from .base import SynthesisRequest, TTSEngine


def _should_enable_compile() -> bool:
    """Disable torch.compile on older GPUs (e.g. Colab T4 sm_75) where Triton stalls."""
    env_flag = os.environ.get("SWAR_VOXCPM_OPTIMIZE", "").strip().lower()
    if env_flag in ("0", "false", "no"):
        return False
    if env_flag in ("1", "true", "yes"):
        return True
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            return major >= 8  # Ampere (A100/L4/RTX 30xx+) only; T4 is 7.5
    except Exception:
        pass
    return False


class VoxCPM2Engine(TTSEngine):
    """Adapter around OpenBMB's Apache-2.0 VoxCPM2 (`pip install voxcpm`)."""

    name = "voxcpm2"

    def __init__(self, config: SwarConfig) -> None:
        self.config = config
        self._models: dict[str, Any] = {}

    def is_available(self) -> bool:
        return importlib.util.find_spec("voxcpm") is not None

    def warmup(self) -> None:
        """Eagerly load base VoxCPM2 weights into GPU memory at server startup."""
        self._load(lora_path=None)

    def _load(self, lora_path: Path | None = None) -> Any:
        cache_key = str(lora_path.resolve()) if lora_path else "__base__"
        if cache_key in self._models:
            return self._models[cache_key]

        try:
            import gc
            import torch  # type: ignore
            from voxcpm import VoxCPM  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "VoxCPM2 is not installed. Run:\n"
                "  python scripts/install_engine.py --engine voxcpm2"
            ) from exc

        kwargs: dict[str, Any] = {
            "load_denoiser": bool(self.config.voxcpm2_load_denoiser),
            "optimize": _should_enable_compile(),
        }
        if lora_path is not None:
            kwargs["lora_weights_path"] = str(lora_path)

        def _do_load() -> Any:
            try:
                return VoxCPM.from_pretrained(self.config.voxcpm2_model_id, **kwargs)
            except TypeError:
                fallback_kwargs = dict(kwargs)
                fallback_kwargs.pop("optimize", None)
                return VoxCPM.from_pretrained(self.config.voxcpm2_model_id, **fallback_kwargs)

        # VoxCPM2 (2.3B params) allocates ~9.2 GB in default FP32 on CPU and then
        # casts to BF16 (+4.6 GB = ~13.8 GB peak), which triggers Linux OOM (-9) on
        # 12.7 GB free Google Colab T4 VMs. Creating the skeleton directly in bfloat16
        # cuts peak CPU RAM in half (~4.6 GB) before weights move to GPU VRAM.
        prev_dtype = torch.get_default_dtype()
        use_bf16_init = torch.cuda.is_available() and prev_dtype == torch.float32
        if use_bf16_init:
            torch.set_default_dtype(torch.bfloat16)
        try:
            try:
                model = _do_load()
            except (RuntimeError, TypeError):
                if not use_bf16_init:
                    raise
                torch.set_default_dtype(prev_dtype)
                use_bf16_init = False
                gc.collect()
                model = _do_load()
        finally:
            if use_bf16_init:
                torch.set_default_dtype(prev_dtype)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self._models[cache_key] = model
        return model

    def synthesize_chunk(self, req: SynthesisRequest, out_wav: Path) -> tuple[Path, int]:
        import time
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore

        model = self._load(lora_path=req.lora_path)

        # Map 0..1 cfg_weight into VoxCPM2's typical 1.5..3.0 cfg_value range
        cfg_value = round(1.5 + max(0.0, min(1.0, float(req.cfg_weight))) * 1.5, 2)
        text = req.text
        if req.style_prompt.strip() and not text.startswith("("):
            text = f"({req.style_prompt.strip()}){text}"

        # Bound max_len tightly to text length (6.25 tokens/sec; avoids 4096-token ~11 min stalls)
        bounded_max_len = min(240, max(50, int(len(req.text) * 1.4)))
        steps = 10 if _should_enable_compile() else 6

        kwargs: dict[str, Any] = {
            "text": text,
            "cfg_value": cfg_value,
            "inference_timesteps": steps,
            "max_len": bounded_max_len,
            "retry_badcase": True,
            "retry_badcase_max_times": 1,
        }
        if req.seed is not None:
            kwargs["seed"] = int(req.seed)

        if req.lora_path is None:
            ref_str = str(req.ref_audio_path)
            if req.ref_text.strip():
                # Ultimate Hi-Fi cloning: pass same clip to both reference & prompt
                kwargs["reference_wav_path"] = ref_str
                kwargs["prompt_wav_path"] = ref_str
                kwargs["prompt_text"] = req.ref_text.strip()
            else:
                # Controllable isolated reference cloning (no transcript required)
                kwargs["reference_wav_path"] = ref_str

        t0 = time.monotonic()
        print(
            f"[voxcpm2] Generating chunk ({len(req.text)} chars, steps={steps}, max_len={bounded_max_len})...",
            flush=True,
        )
        wav = model.generate(**kwargs)
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        wav_arr = np.asarray(wav, dtype=np.float32).squeeze()

        sr = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000))
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), wav_arr, sr, subtype="PCM_16")
        print(
            f"[voxcpm2] Chunk ready ({len(wav_arr) / max(sr, 1):.1f}s audio) in {time.monotonic() - t0:.1f}s",
            flush=True,
        )
        return out_wav, sr
