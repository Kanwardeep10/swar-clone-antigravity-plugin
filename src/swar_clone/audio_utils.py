"""Audio preprocessing, quality diagnostics, and WAV stitching utilities.

Uses Python's built-in `wave` + `array` modules for zero-dependency PCM WAV
processing, and automatically uses `ffmpeg` when converting compressed formats
(MP3, M4A, OGG, FLAC, WebM) or resampling.
"""

from __future__ import annotations

import array
import math
import shutil
import subprocess
import tempfile
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class AudioQualityReport:
    """Diagnostics for a voice-cloning reference audio clip."""

    path: str
    sample_rate: int
    channels: int
    duration_sec: float
    rms_dbfs: float
    peak_dbfs: float
    clipping_ratio: float
    silence_ratio: float
    passed: bool
    warnings: list[str]
    recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_wav_mono_float(path: Path) -> tuple[list[float], int]:
    """Read a 16-bit PCM WAV file into mono float samples in [-1.0, 1.0]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth != 2:
        raise ValueError(
            f"Unsupported WAV sample width ({sampwidth * 8}-bit) for pure-Python reader; "
            "install ffmpeg to convert arbitrary audio formats."
        )

    samples = array.array("h")
    samples.frombytes(raw)
    if channels == 1:
        floats = [s / 32768.0 for s in samples]
    else:
        floats = []
        for idx in range(0, len(samples), channels):
            frame_avg = sum(samples[idx : idx + channels]) / channels
            floats.append(frame_avg / 32768.0)
    return floats, sample_rate


def write_wav_mono_float(path: Path, samples: list[float], sample_rate: int) -> Path:
    """Write mono float samples in [-1.0, 1.0] to a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array(
        "h",
        (max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples),
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _linear_resample(samples: list[float], src_sr: int, dst_sr: int) -> list[float]:
    if src_sr == dst_sr or not samples:
        return samples
    ratio = dst_sr / src_sr
    out_len = max(1, int(round(len(samples) * ratio)))
    out: list[float] = []
    last_idx = len(samples) - 1
    for i in range(out_len):
        src_pos = i / ratio
        lo = int(src_pos)
        hi = min(lo + 1, last_idx)
        frac = src_pos - lo
        out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return out


def trim_silence(
    samples: list[float],
    sample_rate: int,
    threshold_db: float = -40.0,
    pad_ms: int = 120,
) -> list[float]:
    """Trim leading and trailing silence, keeping a short clean pad (<0.2s)."""
    if not samples:
        return samples
    threshold = 10.0 ** (threshold_db / 20.0)
    win = max(1, int(sample_rate * 0.02))  # 20ms frame
    first_active = None
    last_active = None

    for start in range(0, len(samples), win):
        frame = samples[start : start + win]
        rms = math.sqrt(sum(x * x for x in frame) / len(frame))
        if rms >= threshold:
            if first_active is None:
                first_active = start
            last_active = min(len(samples), start + win)

    if first_active is None or last_active is None:
        return samples

    pad_samples = int(sample_rate * pad_ms / 1000.0)
    s0 = max(0, first_active - pad_samples)
    s1 = min(len(samples), last_active + pad_samples)
    return samples[s0:s1]


def peak_normalize(samples: list[float], target_dbfs: float = -1.5) -> list[float]:
    """Scale audio so its peak matches target_dbfs without clipping."""
    if not samples:
        return samples
    peak = max(abs(x) for x in samples)
    if peak < 1e-6:
        return samples
    target_amp = 10.0 ** (target_dbfs / 20.0)
    gain = target_amp / peak
    return [max(-1.0, min(1.0, x * gain)) for x in samples]


def convert_and_clean_reference(
    src_path: Path,
    dst_path: Path,
    target_sr: int = 24000,
    trim: bool = True,
    normalize: bool = True,
) -> Path:
    """Convert any supported audio file into a clean mono 16-bit WAV reference clip."""
    src = Path(src_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Reference audio not found: {src}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "-c:a",
                "pcm_s16le",
                str(tmp_wav),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            samples, sr = read_wav_mono_float(tmp_wav)
        finally:
            tmp_wav.unlink(missing_ok=True)
    else:
        if src.suffix.lower() != ".wav":
            raise RuntimeError(
                f"Cannot convert '{src.name}' without ffmpeg installed. "
                "Install ffmpeg or pass a 16-bit PCM .wav file."
            )
        samples, sr = read_wav_mono_float(src)
        if sr != target_sr:
            samples = _linear_resample(samples, sr, target_sr)
            sr = target_sr

    if trim:
        samples = trim_silence(samples, sr, threshold_db=-40.0, pad_ms=120)
    if normalize:
        samples = peak_normalize(samples, target_dbfs=-1.5)

    return write_wav_mono_float(dst_path, samples, sr)


def analyze_audio_quality(path: Path) -> AudioQualityReport:
    """Run voice-cloning suitability diagnostics on a 16-bit PCM WAV clip."""
    p = Path(path).expanduser().resolve()
    with wave.open(str(p), "rb") as wf:
        channels = wf.getnchannels()
        sr = wf.getframerate()
    samples, sr = read_wav_mono_float(p)
    duration = len(samples) / float(sr) if sr > 0 else 0.0

    if not samples:
        return AudioQualityReport(
            path=str(p),
            sample_rate=sr,
            channels=channels,
            duration_sec=0.0,
            rms_dbfs=-120.0,
            peak_dbfs=-120.0,
            clipping_ratio=0.0,
            silence_ratio=1.0,
            passed=False,
            warnings=["Audio file contains zero samples."],
            recommendations=["Record 6–15 seconds of clear speech in a quiet room."],
        )

    rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    peak = max(abs(x) for x in samples)
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-9))
    clipping_ratio = sum(1 for x in samples if abs(x) >= 0.99) / len(samples)

    win = max(1, int(sr * 0.02))
    silent_frames = 0
    total_frames = 0
    silence_thresh = 10.0 ** (-42.0 / 20.0)
    for start in range(0, len(samples), win):
        frame = samples[start : start + win]
        frame_rms = math.sqrt(sum(x * x for x in frame) / len(frame))
        total_frames += 1
        if frame_rms < silence_thresh:
            silent_frames += 1
    silence_ratio = silent_frames / max(1, total_frames)

    warnings: list[str] = []
    recommendations: list[str] = []

    if duration < 3.0:
        warnings.append(f"Clip is very short ({duration:.1f}s); cloning fidelity may suffer.")
        recommendations.append("Use a 6–15 second clip of natural continuous speech.")
    elif duration > 30.0:
        warnings.append(f"Clip is long ({duration:.1f}s); some zero-shot engines truncate or slow down.")
        recommendations.append("Keep zero-shot reference clips between 6–20s; use longer clips for LoRA training.")

    if rms_dbfs < -35.0:
        warnings.append(f"Audio level is very quiet ({rms_dbfs:.1f} dBFS).")
        recommendations.append("Record closer to the microphone and enable normalization.")
    if clipping_ratio > 0.01:
        warnings.append(f"Detected clipping on {clipping_ratio * 100:.1f}% of samples.")
        recommendations.append("Lower microphone gain slightly to avoid distortion.")
    if silence_ratio > 0.55:
        warnings.append(f"Over {silence_ratio * 100:.0f}% of the clip is silence.")
        recommendations.append("Trim long pauses so the model sees denser voice timbre.")
    if sr < 16000:
        warnings.append(f"Low sample rate ({sr} Hz); >=16 kHz (ideally 24–48 kHz) is recommended.")

    passed = duration >= 2.5 and rms_dbfs >= -45.0 and clipping_ratio < 0.05
    return AudioQualityReport(
        path=str(p),
        sample_rate=sr,
        channels=channels,
        duration_sec=round(duration, 2),
        rms_dbfs=round(rms_dbfs, 2),
        peak_dbfs=round(peak_dbfs, 2),
        clipping_ratio=round(clipping_ratio, 4),
        silence_ratio=round(silence_ratio, 4),
        passed=passed,
        warnings=warnings,
        recommendations=recommendations,
    )


def stitch_wav_files(
    wav_paths: list[Path],
    output_path: Path,
    pause_sec: float = 0.18,
    fade_ms: int = 10,
) -> tuple[Path, int, float]:
    """Concatenate multiple mono WAV chunks cleanly with fades and short pauses."""
    if not wav_paths:
        raise ValueError("No WAV chunks provided to stitch.")

    first_samples, target_sr = read_wav_mono_float(wav_paths[0])
    combined: list[float] = []
    pause_samples = [0.0] * int(target_sr * max(0.0, pause_sec))
    fade_len = int(target_sr * fade_ms / 1000.0)

    def _apply_fade(buf: list[float]) -> list[float]:
        if not buf or fade_len <= 0:
            return buf
        n = min(fade_len, len(buf) // 2)
        out = list(buf)
        for i in range(n):
            gain = i / float(max(1, n))
            out[i] *= gain
            out[-(i + 1)] *= gain
        return out

    for idx, wav_path in enumerate(wav_paths):
        samples, sr = (first_samples, target_sr) if idx == 0 else read_wav_mono_float(wav_path)
        if sr != target_sr:
            samples = _linear_resample(samples, sr, target_sr)
        samples = trim_silence(samples, target_sr, threshold_db=-45.0, pad_ms=60)
        samples = _apply_fade(samples)
        if idx > 0 and pause_samples:
            combined.extend(pause_samples)
        combined.extend(samples)

    write_wav_mono_float(output_path, combined, target_sr)
    duration = len(combined) / float(target_sr) if target_sr > 0 else 0.0
    return output_path, target_sr, round(duration, 2)


def export_audio_format(wav_path: Path, output_path: Path, audio_format: str = "wav") -> Path:
    """Convert a generated WAV file to mp3/flac/ogg via ffmpeg if requested."""
    fmt = audio_format.lower().lstrip(".")
    if fmt == "wav":
        if wav_path.resolve() != output_path.resolve():
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(wav_path, output_path)
        return output_path

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"Requested output format '{fmt}' requires ffmpeg. Use 'wav' or install ffmpeg."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-i", str(wav_path), str(output_path)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_path


def split_audio_by_silence(
    src_path: Path,
    out_dir: Path,
    min_silence_sec: float = 0.45,
    silence_thresh_db: float = -36.0,
    min_clip_sec: float = 2.5,
    max_clip_sec: float = 15.0,
    target_sr: int = 24000,
) -> list[dict[str, Any]]:
    """Split a long voice recording into clean utterances for LoRA fine-tuning."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        cleaned_full = Path(tmp.name)
    try:
        convert_and_clean_reference(
            src_path,
            cleaned_full,
            target_sr=target_sr,
            trim=True,
            normalize=True,
        )
        samples, sr = read_wav_mono_float(cleaned_full)
    finally:
        cleaned_full.unlink(missing_ok=True)

    win = max(1, int(sr * 0.02))  # 20ms window
    thresh = 10.0 ** (silence_thresh_db / 20.0)
    min_sil_windows = max(1, int(round(min_silence_sec / 0.02)))

    # Mark speech windows
    is_speech: list[bool] = []
    for start in range(0, len(samples), win):
        frame = samples[start : start + win]
        rms = math.sqrt(sum(x * x for x in frame) / len(frame))
        is_speech.append(rms >= thresh)

    # Group contiguous speech spans bridged by short silences (< min_sil_windows)
    spans: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    sil_run = 0

    for idx, active in enumerate(is_speech):
        if active:
            if not in_seg:
                in_seg = True
                seg_start = idx * win
            sil_run = 0
        else:
            if in_seg:
                sil_run += 1
                if sil_run >= min_sil_windows:
                    seg_end = min(len(samples), (idx - sil_run + 1) * win)
                    spans.append((seg_start, seg_end))
                    in_seg = False
                    sil_run = 0
    if in_seg:
        spans.append((seg_start, len(samples)))

    # Enforce max_clip_sec by splitting overly long spans evenly
    max_samples = int(max_clip_sec * sr)
    min_samples = int(min_clip_sec * sr)
    pad = int(0.10 * sr)

    final_clips: list[dict[str, Any]] = []
    clip_idx = 1
    for s0, s1 in spans:
        sub_start = max(0, s0 - pad)
        sub_end = min(len(samples), s1 + pad)
        while sub_end - sub_start > max_samples:
            cut = sub_start + max_samples
            chunk = trim_silence(samples[sub_start:cut], sr, pad_ms=100)
            if len(chunk) >= min_samples:
                clip_path = out_dir / f"utt_{clip_idx:04d}.wav"
                write_wav_mono_float(clip_path, peak_normalize(chunk), sr)
                final_clips.append(
                    {
                        "id": f"utt_{clip_idx:04d}",
                        "audio_path": str(clip_path),
                        "duration_sec": round(len(chunk) / float(sr), 2),
                        "sample_rate": sr,
                    }
                )
                clip_idx += 1
            sub_start = cut

        chunk = trim_silence(samples[sub_start:sub_end], sr, pad_ms=100)
        if len(chunk) >= min_samples:
            clip_path = out_dir / f"utt_{clip_idx:04d}.wav"
            write_wav_mono_float(clip_path, peak_normalize(chunk), sr)
            final_clips.append(
                {
                    "id": f"utt_{clip_idx:04d}",
                    "audio_path": str(clip_path),
                    "duration_sec": round(len(chunk) / float(sr), 2),
                    "sample_rate": sr,
                }
            )
            clip_idx += 1

    return final_clips
