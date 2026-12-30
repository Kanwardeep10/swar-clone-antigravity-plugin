#!/usr/bin/env python3
"""One-command isolated engine installer for the Swar Clone Antigravity plugin.

Creates a dedicated virtual environment inside PLUGIN_DATA/.venv (default:
~/.swar-clone/.venv) so heavy PyTorch / TTS dependencies never conflict with
your system Python, and installs the selected voice-cloning engine.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import venv
from pathlib import Path

PLUGIN_ROOT = Path(os.environ.get("PLUGIN_ROOT") or Path(__file__).resolve().parents[1]).resolve()
PLUGIN_DATA = Path(os.environ.get("PLUGIN_DATA") or (Path.home() / ".swar-clone")).resolve()


def venv_python(venv_dir: Path) -> Path:
    if platform.system() == "Windows":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def run(cmd: list[str], dry_run: bool = False) -> None:
    print("+", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Install a Swar Clone TTS engine into an isolated virtual environment."
    )
    parser.add_argument(
        "--engine",
        required=True,
        choices=("chatterbox", "maya2", "voxcpm2", "server", "asr"),
        help="Engine or component to install.",
    )
    parser.add_argument(
        "--venv-dir",
        default=str(PLUGIN_DATA / ".venv"),
        help="Target virtual environment directory (default: PLUGIN_DATA/.venv).",
    )
    parser.add_argument(
        "--cuda",
        default="auto",
        choices=("auto", "cu128", "cu124", "cu121", "cpu"),
        help="PyTorch CUDA wheel variant (default: auto).",
    )
    parser.add_argument(
        "--with-asr",
        action="store_true",
        help="Also install faster-whisper for automatic clip transcription.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print installation commands without executing them.",
    )
    args = parser.parse_args()

    venv_dir = Path(args.venv_dir).expanduser().resolve()
    py = venv_python(venv_dir)

    if not py.exists():
        print(f"Creating isolated virtual environment at {venv_dir} ...")
        if not args.dry_run:
            venv_dir.parent.mkdir(parents=True, exist_ok=True)
            venv.create(venv_dir, with_pip=True)

    pip = [str(py), "-m", "pip"]
    run(pip + ["install", "--upgrade", "pip", "setuptools", "wheel"], dry_run=args.dry_run)
    run(pip + ["install", "-e", str(PLUGIN_ROOT)], dry_run=args.dry_run)

    if args.engine == "chatterbox":
        if args.cuda in ("cu124", "cu121", "cu128"):
            run(
                pip
                + [
                    "install",
                    "torch",
                    "torchaudio",
                    "--index-url",
                    f"https://download.pytorch.org/whl/{args.cuda}",
                ],
                dry_run=args.dry_run,
            )
        run(pip + ["install", "-e", f"{PLUGIN_ROOT}[chatterbox]"], dry_run=args.dry_run)
        print(
            "\nTip: For Chatterbox Multilingual V3 (best Hindi + English cloning), you can "
            "optionally install latest upstream source with:\n"
            f"  {py} -m pip install git+https://github.com/resemble-ai/chatterbox.git"
        )

    elif args.engine == "maya2":
        if platform.system() != "Linux":
            print(
                "WARNING: Official Maya 2 Native (`maya3`) requires Linux + NVIDIA GPU (CUDA 12.8).\n"
                "On macOS/Windows, use `--engine chatterbox` locally or run Maya 2 Native on a remote GPU."
            )
        run(
            pip
            + [
                "install",
                "maya3[server] @ git+https://github.com/MayaResearch/maya2-native",
                "--extra-index-url",
                "https://download.pytorch.org/whl/cu128",
            ],
            dry_run=args.dry_run,
        )
        run(pip + ["install", "-e", f"{PLUGIN_ROOT}[maya2]"], dry_run=args.dry_run)

    elif args.engine == "voxcpm2":
        if args.cuda in ("cu124", "cu121", "cu128"):
            run(
                pip
                + [
                    "install",
                    "torch",
                    "torchaudio",
                    "--index-url",
                    f"https://download.pytorch.org/whl/{args.cuda}",
                ],
                dry_run=args.dry_run,
            )
        run(pip + ["install", "-e", f"{PLUGIN_ROOT}[voxcpm2]"], dry_run=args.dry_run)

    elif args.engine == "server":
        run(pip + ["install", "-e", f"{PLUGIN_ROOT}[server]"], dry_run=args.dry_run)

    elif args.engine == "asr":
        run(pip + ["install", "-e", f"{PLUGIN_ROOT}[asr]"], dry_run=args.dry_run)

    if args.with_asr and args.engine != "asr":
        run(pip + ["install", "-e", f"{PLUGIN_ROOT}[asr]"], dry_run=args.dry_run)

    print(f"\nDone! Restart or reconnect the Swar Clone plugin to use {py}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
