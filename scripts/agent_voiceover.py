#!/usr/bin/env python3
"""Zero-dependency CLI for Antigravity to control Swar Clone Studio + Colab GPU.

Reads SWAR_STUDIO_API_KEY from the environment (works seamlessly with Antigravity
http_secret proxy-swapped credentials) and communicates directly with Swar Clone
Studio over HTTPS to:
  1. Check live Colab GPU & enrolled voices (`status`)
  2. Generate Hindi / English / Hinglish voiceovers and download 48 kHz WAV/MP3 (`speak`)
  3. Automatically shut down the Colab GPU runtime to protect Compute Units (`disconnect` or `--disconnect`)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_STUDIO_URL = "https://swar-clone-studio-690968536957.asia-south1.run.app"


def _get_config(args: argparse.Namespace) -> tuple[str, str]:
    base = (args.studio_url or os.environ.get("SWAR_STUDIO_URL") or DEFAULT_STUDIO_URL).rstrip("/")
    api_key = (
        os.environ.get("SWAR_STUDIO_RAW_KEY", "").strip()
        or os.environ.get("SWAR_STUDIO_API_KEY", "").strip()
    )
    if not api_key:
        print(
            "ERROR: SWAR_STUDIO_RAW_KEY / SWAR_STUDIO_API_KEY environment variable is not set.\n"
            "Generate a personal Agent API Key in Swar Clone Studio -> Connect GPU & Plugin.",
            file=sys.stderr,
        )
        sys.exit(2)
    return base, api_key


def _req_json(
    base: str,
    api_key: str,
    path: str,
    payload: dict | None = None,
    method: str | None = None,
    timeout: int = 30,
) -> dict:
    headers = {
        "Accept": "application/json",
        "X-Studio-Api-Key": api_key,
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        f"{base}{path}",
        data=data,
        headers=headers,
        method=method or ("POST" if payload is not None else "GET"),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        body = he.read().decode("utf-8", errors="ignore")
        try:
            detail = json.loads(body).get("error", body)
        except Exception:
            detail = body
        print(f"ERROR (HTTP {he.code}): {detail}", file=sys.stderr)
        sys.exit(1)


def _download_bytes(base: str, api_key: str, path: str, timeout: int = 60) -> tuple[bytes, dict]:
    req = urllib.request.Request(
        f"{base}{path}",
        headers={
            "Accept": "audio/wav, audio/mpeg, */*",
            "X-Studio-Api-Key": api_key,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(), dict(resp.headers.items())
    except urllib.error.HTTPError as he:
        body = he.read().decode("utf-8", errors="ignore")
        print(f"ERROR downloading audio (HTTP {he.code}): {body}", file=sys.stderr)
        sys.exit(1)


def cmd_status(args: argparse.Namespace) -> None:
    base, api_key = _get_config(args)
    data = _req_json(base, api_key, "/api/agent/status")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def cmd_disconnect(args: argparse.Namespace) -> None:
    base, api_key = _get_config(args)
    data = _req_json(
        base,
        api_key,
        "/api/agent/disconnect",
        {"reason": args.reason or "Disconnected via Swar Clone agent CLI"},
    )
    print(json.dumps(data, indent=2, ensure_ascii=False))


def cmd_speak(args: argparse.Namespace) -> None:
    base, api_key = _get_config(args)
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").strip()
    else:
        text = (args.text or "").strip()

    if not text:
        print("ERROR: Provide --text or --text-file.", file=sys.stderr)
        sys.exit(2)

    if args.wait_for_gpu > 0:
        deadline = time.monotonic() + args.wait_for_gpu
        while True:
            st = _req_json(base, api_key, "/api/agent/status")
            if st.get("connected"):
                break
            if time.monotonic() >= deadline:
                print(
                    "ERROR: Colab GPU worker did not come online within the wait window. "
                    "Open the Colab notebook and click Runtime -> Run all.",
                    file=sys.stderr,
                )
                sys.exit(1)
            print("Waiting for Colab GPU worker to connect...", file=sys.stderr, flush=True)
            time.sleep(3)

    payload: dict = {
        "text": text,
        "language": args.language,
        "engine": args.engine,
        "exaggeration": args.exaggeration,
        "cfgWeight": args.cfg_weight,
        "stylePrompt": args.style_prompt,
        "disconnectAfter": bool(args.disconnect),
    }
    if args.profile_id:
        payload["profileId"] = args.profile_id
    if args.voice:
        payload["voiceName"] = args.voice

    submitted = _req_json(base, api_key, "/api/agent/voiceover", payload)
    job_id = submitted["jobId"]
    print(
        f"Queued job {job_id} ({submitted.get('totalChunks', 1)} chunk(s), "
        f"voice='{submitted.get('voiceName')}', ref={submitted.get('referenceClipLanguage')})",
        file=sys.stderr,
        flush=True,
    )

    poll_deadline = time.monotonic() + args.timeout
    final_job = None
    last_stage = ""
    while time.monotonic() < poll_deadline:
        time.sleep(1.5)
        info = _req_json(base, api_key, f"/api/agent/jobs/{job_id}")
        stage = str(info.get("stage") or "")
        if stage != last_stage:
            print(f"[{info.get('elapsedSec', 0)}s] {stage}", file=sys.stderr, flush=True)
            last_stage = stage
        if info.get("status") == "completed":
            final_job = info
            break
        if info.get("status") == "failed":
            print(f"ERROR: {info.get('error') or 'Synthesis failed on GPU'}", file=sys.stderr)
            sys.exit(1)

    if not final_job:
        print(f"ERROR: Timed out after {args.timeout}s waiting for Colab GPU.", file=sys.stderr)
        sys.exit(1)

    audio_bytes, _ = _download_bytes(base, api_key, f"/api/agent/jobs/{job_id}/audio")
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.suffix.lower() == ".mp3":
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            print("WARNING: ffmpeg not found; saving as .wav instead.", file=sys.stderr)
            out_path = out_path.with_suffix(".wav")
            out_path.write_bytes(audio_bytes)
        else:
            tmp_wav = out_path.with_suffix(".tmp.wav")
            tmp_wav.write_bytes(audio_bytes)
            try:
                subprocess.run(
                    [ffmpeg, "-y", "-i", str(tmp_wav), "-b:a", "192k", str(out_path)],
                    check=True,
                    capture_output=True,
                )
            finally:
                tmp_wav.unlink(missing_ok=True)
    else:
        out_path.write_bytes(audio_bytes)

    result = {
        "ok": True,
        "output_path": str(out_path),
        "bytes": out_path.stat().st_size,
        "duration_sec": final_job.get("durationSec"),
        "sample_rate": final_job.get("sampleRate"),
        "engine": final_job.get("engineUsed"),
        "reference_clip_language": final_job.get("referenceClipLanguage"),
        "colab_disconnected": bool(args.disconnect),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Control Swar Clone Studio & Colab GPU from Antigravity")
    parser.add_argument("--studio-url", default="", help="Override Studio base URL")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Check live Colab GPU status and enrolled voice profiles")

    p_speak = sub.add_parser("speak", help="Generate cloned voiceover audio")
    p_speak.add_argument("--text", default="", help="Script text to synthesize")
    p_speak.add_argument("--text-file", default="", help="Read script text from a UTF-8 file")
    p_speak.add_argument("--language", default="auto", choices=["auto", "hi", "en", "hinglish"])
    p_speak.add_argument("--voice", default="", help="Voice profile name or slug (defaults to primary voice)")
    p_speak.add_argument("--profile-id", default="", help="Explicit voice profile ID")
    p_speak.add_argument("--engine", default="auto", choices=["auto", "voxcpm2", "chatterbox", "maya2"])
    p_speak.add_argument("--exaggeration", type=float, default=0.5)
    p_speak.add_argument("--cfg-weight", type=float, default=0.45)
    p_speak.add_argument("--style-prompt", default="")
    p_speak.add_argument("--out", default="voiceover.wav", help="Output .wav or .mp3 path")
    p_speak.add_argument("--disconnect", action="store_true", help="Auto-disconnect Colab GPU right after generating")
    p_speak.add_argument("--wait-for-gpu", type=int, default=0, help="Wait up to N seconds for Colab GPU to come online")
    p_speak.add_argument("--timeout", type=int, default=240, help="Max synthesis timeout in seconds")

    p_disc = sub.add_parser("disconnect", help="Shut down connected Colab GPU runtime immediately")
    p_disc.add_argument("--reason", default="", help="Optional shutdown reason logged in Colab")

    args = parser.parse_args()
    if args.command == "status":
        cmd_status(args)
    elif args.command == "speak":
        cmd_speak(args)
    elif args.command == "disconnect":
        cmd_disconnect(args)


if __name__ == "__main__":
    main()
