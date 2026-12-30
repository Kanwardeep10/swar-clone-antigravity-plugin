"""Tests for WAV preprocessing, quality auditing, stitching, and silence splitting."""

from __future__ import annotations

import math
from pathlib import Path

from swar_clone.audio_utils import (
    analyze_audio_quality,
    convert_and_clean_reference,
    read_wav_mono_float,
    split_audio_by_silence,
    stitch_wav_files,
    write_wav_mono_float,
)


def make_tone_samples(duration_sec: float, sr: int = 24000, freq: float = 220.0, amp: float = 0.25) -> list[float]:
    n = int(duration_sec * sr)
    return [amp * math.sin(2.0 * math.pi * freq * (i / sr)) for i in range(n)]


def test_convert_trim_normalize_and_quality(tmp_path: Path) -> None:
    sr = 16000
    silence = [0.0] * int(1.5 * sr)
    speech = make_tone_samples(6.0, sr=sr, amp=0.05)  # quiet audio
    raw_wav = tmp_path / "raw.wav"
    write_wav_mono_float(raw_wav, silence + speech + silence, sr)

    cleaned = tmp_path / "clean.wav"
    convert_and_clean_reference(raw_wav, cleaned, target_sr=24000, trim=True, normalize=True)

    report = analyze_audio_quality(cleaned)
    assert report.sample_rate == 24000
    assert report.channels == 1
    assert 5.8 <= report.duration_sec <= 6.5
    assert report.peak_dbfs > -3.0
    assert report.passed is True


def test_short_and_clipped_audio_warnings(tmp_path: Path) -> None:
    sr = 24000
    short_clipped = [1.0 if i % 2 == 0 else -1.0 for i in range(int(1.2 * sr))]
    wav = tmp_path / "bad.wav"
    write_wav_mono_float(wav, short_clipped, sr)

    report = analyze_audio_quality(wav)
    assert report.passed is False
    assert any("short" in w.lower() for w in report.warnings)
    assert any("clipping" in w.lower() for w in report.warnings)


def test_stitch_wav_files(tmp_path: Path) -> None:
    c1 = tmp_path / "c1.wav"
    c2 = tmp_path / "c2.wav"
    write_wav_mono_float(c1, make_tone_samples(1.0, sr=24000), 24000)
    write_wav_mono_float(c2, make_tone_samples(1.0, sr=24000, freq=330.0), 24000)

    out = tmp_path / "stitched.wav"
    _, sr, dur = stitch_wav_files([c1, c2], out, pause_sec=0.2)
    assert sr == 24000
    assert 2.1 <= dur <= 2.35
    samples, read_sr = read_wav_mono_float(out)
    assert read_sr == 24000
    assert len(samples) > 48000


def test_split_audio_by_silence(tmp_path: Path) -> None:
    sr = 16000
    seg = make_tone_samples(3.2, sr=sr, amp=0.3)
    gap = [0.0] * int(0.8 * sr)
    long_wav = tmp_path / "session.wav"
    write_wav_mono_float(long_wav, gap + seg + gap + seg + gap + seg + gap, sr)

    clips = split_audio_by_silence(long_wav, tmp_path / "splits", target_sr=16000)
    assert len(clips) == 3
    for clip in clips:
        assert Path(clip["audio_path"]).exists()
        assert 2.8 <= clip["duration_sec"] <= 3.6
