"""Direct command-line interface for Swar Clone."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import (
    SUPPORTED_ENGINES,
    SwarConfig,
    detect_hardware,
    detect_installed_engines,
    get_data_dir,
    recommend_engine,
)
from .lora_helper import prepare_lora_dataset
from .synthesizer import VoiceSynthesizer
from .text_normalizer import normalize_text
from .voice_store import VoiceStore


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swar-clone",
        description="Open-source Hindi & English voice cloning CLI and Antigravity plugin helper.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect hardware, installed engines, and active config.")

    p_cfg = sub.add_parser("config", help="Update default engine, device, or remote GPU server.")
    p_cfg.add_argument("--engine", choices=SUPPORTED_ENGINES)
    p_cfg.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"))
    p_cfg.add_argument("--remote-url")
    p_cfg.add_argument("--remote-token")
    p_cfg.add_argument("--remote-engine", choices=("auto", "chatterbox", "maya2", "voxcpm2"))
    p_cfg.add_argument("--language", choices=("auto", "hi", "en", "hinglish"))

    p_enroll = sub.add_parser("enroll", help="Enroll a Hindi or English voice reference clip.")
    p_enroll.add_argument("--voice", required=True, help="Voice profile ID (e.g., my_voice)")
    p_enroll.add_argument("--audio", required=True, help="Path to reference audio file")
    p_enroll.add_argument("--lang", required=True, choices=("hi", "en"), help="Clip language")
    p_enroll.add_argument("--transcript", default="", help="Exact transcript of the clip")
    p_enroll.add_argument("--name", default="", help="Display name")
    p_enroll.add_argument("--engine", default="auto", choices=SUPPORTED_ENGINES)

    sub.add_parser("voices", help="List all enrolled voice profiles.")

    p_norm = sub.add_parser("normalize", help="Preview Hindi/English/Hinglish text normalization.")
    p_norm.add_argument("text", help="Text to normalize")
    p_norm.add_argument("--lang", default="auto", choices=("auto", "hi", "en", "hinglish"))

    p_speak = sub.add_parser("speak", help="Synthesize Hindi/English/Hinglish text in a cloned voice.")
    p_speak.add_argument("--voice", required=True, help="Enrolled voice ID")
    p_speak.add_argument("--text", required=True, help="Text to speak")
    p_speak.add_argument("--lang", default="auto", choices=("auto", "hi", "en", "hinglish"))
    p_speak.add_argument("--engine", default="auto", choices=SUPPORTED_ENGINES)
    p_speak.add_argument("--output", "-o", default="", help="Output audio path (.wav / .mp3)")
    p_speak.add_argument("--exaggeration", type=float, default=0.5)
    p_speak.add_argument("--cfg-weight", type=float, default=0.5)
    p_speak.add_argument("--style", default="", help="Optional style hint (VoxCPM2)")
    p_speak.add_argument("--seed", type=int, default=None)

    p_lora = sub.add_parser("prepare-lora", help="Segment recordings & generate LoRA training kit.")
    p_lora.add_argument("--voice", required=True, help="Voice profile ID")
    p_lora.add_argument("--inputs", nargs="+", required=True, help="Audio files or folders")
    p_lora.add_argument("--engine", default="voxcpm2", choices=("voxcpm2", "chatterbox"))
    p_lora.add_argument("--lang", default="auto", choices=("auto", "hi", "en", "hinglish"))

    p_att = sub.add_parser("attach-lora", help="Attach a trained LoRA checkpoint to a voice profile.")
    p_att.add_argument("--voice", required=True)
    p_att.add_argument("--engine", required=True, choices=("voxcpm2", "chatterbox"))
    p_att.add_argument("--checkpoint", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    data_dir = get_data_dir()

    if args.cmd == "doctor":
        cfg = SwarConfig.load(data_dir)
        hw = detect_hardware()
        eng = detect_installed_engines(cfg)
        _print_json(
            {
                "data_dir": str(data_dir),
                "hardware": hw,
                "engines": eng,
                "config": cfg.to_safe_dict(),
                "recommendation": recommend_engine(hw, eng, cfg),
            }
        )
        return 0

    if args.cmd == "config":
        cfg = SwarConfig.load(data_dir)
        if args.engine:
            cfg.default_engine = args.engine
        if args.device:
            cfg.device = args.device
        if args.remote_url is not None:
            cfg.remote_url = args.remote_url.strip()
        if args.remote_token is not None:
            cfg.remote_token = args.remote_token.strip()
        if args.remote_engine:
            cfg.remote_engine = args.remote_engine
        if args.language:
            cfg.default_language = args.language
        path = cfg.save(data_dir)
        _print_json({"saved": str(path), "config": cfg.to_safe_dict()})
        return 0

    if args.cmd == "enroll":
        store = VoiceStore(data_dir)
        profile, clip = store.enroll_voice(
            voice_id=args.voice,
            audio_path=Path(args.audio),
            language=args.lang,
            transcript=args.transcript,
            display_name=args.name,
            preferred_engine=args.engine,
        )
        _print_json({"status": "enrolled", "profile": profile.to_dict(), "quality": clip.quality})
        return 0

    if args.cmd == "voices":
        store = VoiceStore(data_dir)
        _print_json([v.to_dict() for v in store.list_voices()])
        return 0

    if args.cmd == "normalize":
        res = normalize_text(args.text, language=args.lang)
        _print_json(
            {
                "detected_language": res.detected_language,
                "target_language": res.target_language,
                "normalized_text": res.normalized_text,
                "chunks": res.chunks,
            }
        )
        return 0

    if args.cmd == "speak":
        synth = VoiceSynthesizer(data_dir=data_dir)
        out_p = Path(args.output) if args.output else None
        res = synth.synthesize(
            text=args.text,
            voice_id=args.voice,
            language=args.lang,
            engine=args.engine,
            output_path=out_p,
            exaggeration=args.exaggeration,
            cfg_weight=args.cfg_weight,
            style_prompt=args.style,
            seed=args.seed,
        )
        _print_json(
            {
                "audio_path": str(res.audio_path),
                "sample_rate": res.sample_rate,
                "duration_sec": res.duration_sec,
                "engine": res.engine_name,
                "language": res.language,
                "metadata": res.metadata,
            }
        )
        return 0

    if args.cmd == "prepare-lora":
        out = prepare_lora_dataset(
            voice_id=args.voice,
            input_paths=[Path(p) for p in args.inputs],
            target_engine=args.engine,
            language=args.lang,
            data_dir=data_dir,
        )
        _print_json(out)
        return 0

    if args.cmd == "attach-lora":
        store = VoiceStore(data_dir)
        profile = store.attach_lora(args.voice, args.engine, Path(args.checkpoint))
        _print_json({"status": "attached", "profile": profile.to_dict()})
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
