"""Tests for bilingual voice profile storage and LoRA dataset preparation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from swar_clone.audio_utils import write_wav_mono_float
from swar_clone.lora_helper import prepare_lora_dataset
from swar_clone.voice_store import VoiceStore


def _make_wav(path: Path, duration_sec: float = 5.0, sr: int = 24000) -> Path:
    samples = [0.3 * math.sin(2.0 * math.pi * 240.0 * (i / sr)) for i in range(int(duration_sec * sr))]
    return write_wav_mono_float(path, samples, sr)


def test_bilingual_enrollment_and_clip_routing(tmp_path: Path) -> None:
    store = VoiceStore(data_dir=tmp_path / "data")
    hi_wav = _make_wav(tmp_path / "sample_hi.wav", 6.0)
    en_wav = _make_wav(tmp_path / "sample_en.wav", 5.5)

    with pytest.raises(PermissionError):
        store.enroll_voice("kanwar", hi_wav, language="hi", consent_confirmed=False)

    prof, clip_hi = store.enroll_voice(
        voice_id="Kanwar Voice",
        audio_path=hi_wav,
        language="hi",
        transcript="नमस्ते, यह मेरी हिंदी आवाज़ का नमूना है।",
        auto_transcribe=False,
    )
    assert prof.voice_id == "kanwar_voice"
    assert clip_hi.language == "hi"
    assert clip_hi.transcript.startswith("नमस्ते")

    # Cross-lingual fallback when only Hindi is enrolled
    assert prof.select_clip_for_language("en").language == "hi"

    # Now enroll English clip under the same profile
    prof2, clip_en = store.enroll_voice(
        voice_id="kanwar_voice",
        audio_path=en_wav,
        language="en",
        transcript="Hello, this is my English voice reference clip.",
        auto_transcribe=False,
    )
    assert clip_en.language == "en"
    assert prof2.select_clip_for_language("en").language == "en"
    assert prof2.select_clip_for_language("hi").language == "hi"
    assert prof2.select_clip_for_language("hinglish").language == "hi"

    # Attach LoRA checkpoint
    lora_dir = tmp_path / "my_lora"
    lora_dir.mkdir()
    prof3 = store.attach_lora("kanwar_voice", "voxcpm2", lora_dir)
    assert prof3.lora_checkpoints["voxcpm2"] == str(lora_dir.resolve())

    assert len(store.list_voices()) == 1
    assert store.delete_voice("kanwar_voice") is True
    assert len(store.list_voices()) == 0


def test_prepare_lora_dataset_generates_manifests(tmp_path: Path) -> None:
    sr = 16000
    seg = [0.28 * math.sin(2.0 * math.pi * 210.0 * (i / sr)) for i in range(int(3.5 * sr))]
    gap = [0.0] * int(0.8 * sr)
    session = tmp_path / "recording.wav"
    write_wav_mono_float(session, gap + seg + gap + seg + gap, sr)

    res = prepare_lora_dataset(
        voice_id="kanwar",
        input_paths=[session],
        target_engine="voxcpm2",
        language="hi",
        auto_transcribe=False,
        data_dir=tmp_path / "data",
    )
    assert res["usable_clips"] == 2
    assert res["total_duration_sec"] > 6.0

    jsonl_path = Path(res["manifests"]["voxcpm2_jsonl"])
    yaml_path = Path(res["manifests"]["voxcpm2_config"])
    csv_path = Path(res["manifests"]["chatterbox_csv"])
    script_path = Path(res["manifests"]["train_script"])

    assert jsonl_path.exists()
    assert yaml_path.exists()
    assert csv_path.exists()
    assert script_path.exists()

    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert all(Path(row["audio"]).exists() for row in lines)
