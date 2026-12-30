"""LoRA fine-tuning dataset preparation helper for near-exact voice matching.

Prepares clean 3–15 second utterance clips, runs audio quality checks, writes
manifests for VoxCPM2 (JSONL + YAML config) and Chatterbox Multilingual (CSV),
and emits ready-to-run training scripts for local or cloud GPUs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .audio_utils import analyze_audio_quality, convert_and_clean_reference, split_audio_by_silence
from .config import get_data_dir
from .voice_store import sanitize_voice_id, try_auto_transcribe

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


def prepare_lora_dataset(
    voice_id: str,
    input_paths: list[Path],
    target_engine: str = "voxcpm2",
    language: str = "auto",
    transcripts_map: dict[str, str] | None = None,
    auto_transcribe: bool = True,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a clean, segmented LoRA training dataset for a voice profile."""
    slug = sanitize_voice_id(voice_id)
    base = data_dir or get_data_dir()
    dataset_dir = base / "datasets" / slug
    wavs_dir = dataset_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    engine = target_engine.lower().strip()
    if engine not in ("voxcpm2", "chatterbox"):
        raise ValueError("LoRA dataset target_engine must be 'voxcpm2' or 'chatterbox'.")

    # VoxCPM2 encoder uses 16 kHz input (AudioVAE V2); Chatterbox uses 24 kHz.
    target_sr = 16000 if engine == "voxcpm2" else 24000
    t_map = transcripts_map or {}

    expanded_files: list[Path] = []
    for raw_p in input_paths:
        p = Path(raw_p).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input audio path not found: {p}")
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in AUDIO_EXTENSIONS:
                    expanded_files.append(child)
        else:
            expanded_files.append(p)

    if not expanded_files:
        raise ValueError("No supported audio files found in input_paths.")

    segments: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    utt_counter = 1

    for src_file in expanded_files:
        # Check sidecar .txt transcript if file is already a short clip
        sidecar_txt = src_file.with_suffix(".txt")
        known_text = t_map.get(src_file.name) or t_map.get(src_file.stem) or ""
        if not known_text and sidecar_txt.is_file():
            known_text = sidecar_txt.read_text(encoding="utf-8").strip()

        if known_text:
            # Keep single pre-segmented clip intact
            dst_wav = wavs_dir / f"utt_{utt_counter:04d}.wav"
            convert_and_clean_reference(
                src_file, dst_wav, target_sr=target_sr, trim=True, normalize=True
            )
            report = analyze_audio_quality(dst_wav)
            if report.passed and 1.5 <= report.duration_sec <= 28.0:
                segments.append(
                    {
                        "id": f"utt_{utt_counter:04d}",
                        "audio": str(dst_wav),
                        "text": known_text,
                        "duration_sec": report.duration_sec,
                        "language": language,
                    }
                )
                utt_counter += 1
            else:
                dst_wav.unlink(missing_ok=True)
                skipped.append(
                    {
                        "source": str(src_file),
                        "reason": "; ".join(report.warnings) or "Duration outside 1.5–28s window",
                    }
                )
        else:
            # Long unsegmented recording: split cleanly on natural silences
            temp_split_dir = dataset_dir / f"_tmp_split_{utt_counter}"
            try:
                split_items = split_audio_by_silence(
                    src_file,
                    temp_split_dir,
                    min_silence_sec=0.45,
                    silence_thresh_db=-36.0,
                    min_clip_sec=2.5,
                    max_clip_sec=15.0,
                    target_sr=target_sr,
                )
                for item in split_items:
                    seg_src = Path(item["audio_path"])
                    report = analyze_audio_quality(seg_src)
                    if not report.passed:
                        skipped.append(
                            {
                                "source": str(src_file),
                                "segment": item["id"],
                                "reason": "; ".join(report.warnings),
                            }
                        )
                        continue
                    dst_wav = wavs_dir / f"utt_{utt_counter:04d}.wav"
                    seg_src.replace(dst_wav)
                    text = ""
                    if auto_transcribe:
                        lang_hint = language if language in ("hi", "en") else None
                        text = try_auto_transcribe(dst_wav, language=lang_hint)
                    segments.append(
                        {
                            "id": f"utt_{utt_counter:04d}",
                            "audio": str(dst_wav),
                            "text": text,
                            "duration_sec": report.duration_sec,
                            "language": language,
                        }
                    )
                    utt_counter += 1
            finally:
                if temp_split_dir.exists():
                    import shutil

                    shutil.rmtree(temp_split_dir, ignore_errors=True)

    total_sec = round(sum(s["duration_sec"] for s in segments), 2)
    missing_transcripts = sum(1 for s in segments if not s["text"].strip())

    # Write universal JSONL manifest (VoxCPM2 compatible)
    voxcpm_jsonl = dataset_dir / "train_voxcpm2.jsonl"
    with voxcpm_jsonl.open("w", encoding="utf-8") as fh:
        for seg in segments:
            fh.write(
                json.dumps(
                    {
                        "audio": seg["audio"],
                        "text": seg["text"],
                        "duration": seg["duration_sec"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Write Chatterbox-compatible pipe-separated metadata.csv
    chatterbox_csv = dataset_dir / "metadata_chatterbox.csv"
    with chatterbox_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="|")
        writer.writerow(["audio_path", "text", "language"])
        for seg in segments:
            writer.writerow([seg["audio"], seg["text"], seg["language"]])

    # Write VoxCPM2 LoRA config YAML & launch script
    lora_out_dir = base / "voices" / slug / f"lora_{engine}"
    voxcpm_yaml = dataset_dir / "voxcpm2_lora_config.yaml"
    voxcpm_yaml.write_text(
        f"""# VoxCPM2 LoRA fine-tuning config for voice '{slug}'
# Official docs: https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html
pretrained_path: "openbmb/VoxCPM2"
train_manifest: "{voxcpm_jsonl}"
save_path: "{lora_out_dir}"
sample_rate: 16000
batch_size: 2
grad_accum_steps: 4
num_iters: 1500
learning_rate: 0.0001
save_interval: 500
lora:
  enable_lm: true
  enable_dit: true
  r: 32
  alpha: 16
  dropout: 0.05
""",
        encoding="utf-8",
    )

    train_script = dataset_dir / f"train_{engine}_lora.sh"
    if engine == "voxcpm2":
        script_body = f"""#!/usr/bin/env bash
set -euo pipefail
# Train a VoxCPM2 LoRA adapter (~98% full fine-tune speaker similarity)
# Requires an NVIDIA GPU with >=8 GB VRAM (RTX 3060/4070/4090 or Colab T4/L4)
# 1. Verify all transcripts in: {voxcpm_jsonl}
# 2. Clone VoxCPM repo if needed: git clone https://github.com/OpenBMB/VoxCPM
# 3. Run LoRA training:
python scripts/train_voxcpm_finetune.py --config_path "{voxcpm_yaml}"
echo "After training, attach the LoRA checkpoint to your profile:"
echo "  swar-clone attach-lora --voice {slug} --engine voxcpm2 --checkpoint {lora_out_dir}"
"""
    else:
        script_body = f"""#!/usr/bin/env bash
set -euo pipefail
# Train a Chatterbox Multilingual LoRA adapter for voice '{slug}'
# Community toolkit: https://github.com/Ahmed-Ezzat20/chatterbox-finetuning-multilingual
# 1. Verify all transcripts in: {chatterbox_csv}
# 2. Run LoRA training pointing at {dataset_dir} -> output {lora_out_dir}
echo "Dataset ready at: {chatterbox_csv}"
echo "After training, attach the LoRA checkpoint:"
echo "  swar-clone attach-lora --voice {slug} --engine chatterbox --checkpoint {lora_out_dir}"
"""
    train_script.write_text(script_body, encoding="utf-8")
    try:
        train_script.chmod(0o755)
    except OSError:
        pass

    guidance: list[str] = []
    if total_sec < 300:
        guidance.append(
            f"You have {total_sec / 60.0:.1f} min of usable speech. For a near-exact LoRA match, "
            "5–15 minutes of clean Hindi + English recordings is ideal."
        )
    else:
        guidance.append(
            f"Great! {total_sec / 60.0:.1f} min of clean audio ({len(segments)} clips) is ready for LoRA training."
        )
    if missing_transcripts > 0:
        guidance.append(
            f"{missing_transcripts} clips need transcripts. Install faster-whisper (`pip install faster-whisper`) "
            f"or fill in the 'text' field in {voxcpm_jsonl} before training."
        )

    return {
        "voice_id": slug,
        "target_engine": engine,
        "dataset_dir": str(dataset_dir),
        "usable_clips": len(segments),
        "skipped_clips": len(skipped),
        "total_duration_sec": total_sec,
        "total_duration_min": round(total_sec / 60.0, 2),
        "missing_transcripts": missing_transcripts,
        "manifests": {
            "voxcpm2_jsonl": str(voxcpm_jsonl),
            "voxcpm2_config": str(voxcpm_yaml),
            "chatterbox_csv": str(chatterbox_csv),
            "train_script": str(train_script),
        },
        "skipped_details": skipped[:10],
        "guidance": guidance,
    }
