#!/usr/bin/env python3
"""Zero-click headless Google Colab voiceover runner using official `google-colab-cli`.

Uses your existing Google AI Pro (200 CCU/month) or Colab Pro quota with ZERO browser tabs:
  1. `colab new -s <session> --gpu T4`  (boots a GPU VM in ~4 seconds)
  2. Synthesizes your Hindi / English / Hinglish script via VoxCPM2 (48 kHz) or Chatterbox
  3. Downloads the finished .wav (or converts to .mp3 with ffmpeg)
  4. `colab stop -s <session>` in a `finally:` block — guaranteed GPU teardown!

Supports two voice sources:
  - Studio voices (uses your already-enrolled Studio voices like "My Voice v2"):
      python3 scripts/colab_cli_voiceover.py speak \\
        --studio-voice "My Voice v2" --language en --text "Hello!" --out out.wav
  - Local reference audio file (100% standalone, no Studio needed):
      python3 scripts/colab_cli_voiceover.py speak \\
        --ref-audio ./my_voice.wav --ref-text "Exact transcript..." --text "Hello!" --out out.wav
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_STUDIO_URL = "https://swar-clone-studio-690968536957.asia-south1.run.app"
REPO_URL = "https://github.com/Kanwardeep10/swar-clone-antigravity-plugin.git"
ENV_FILE = Path.home() / ".swar-clone" / "studio.env"


def _load_local_env() -> None:
    """Load optional ~/.swar-clone/studio.env (chmod 600) without overriding existing env vars."""
    if not ENV_FILE.is_file():
        return
    for raw_line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _find_colab_bin() -> str:
    colab_bin = shutil.which("colab")
    if not colab_bin:
        print(
            "ERROR: `colab` CLI not found on PATH.\n"
            "Install it with:\n"
            "  uv tool install --with keyrings.alt google-colab-cli\n"
            "  # or: pip install google-colab-cli keyrings.alt\n"
            "Then sign in once with: colab usage",
            file=sys.stderr,
        )
        sys.exit(2)
    return colab_bin


def _colab_base_cmd(colab_bin: str, auth_mode: str) -> list[str]:
    cmd = [colab_bin]
    if auth_mode and auth_mode != "default":
        cmd.extend(["--auth", auth_mode])
    return cmd


def _run_colab(
    colab_bin: str,
    auth_mode: str,
    args: list[str],
    check: bool = True,
    capture: bool = False,
) -> subprocess.CompletedProcess:
    cmd = _colab_base_cmd(colab_bin, auth_mode) + args
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        capture_output=capture,
    )


def _get_studio_key() -> str:
    _load_local_env()
    return (
        os.environ.get("SWAR_STUDIO_RAW_KEY", "").strip()
        or os.environ.get("SWAR_STUDIO_API_KEY", "").strip()
    )


def _studio_json(
    base: str,
    api_key: str,
    path: str,
    payload: dict | None = None,
    timeout: int = 30,
) -> dict:
    headers = {"Accept": "application/json", "X-Studio-Api-Key": api_key}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        f"{base}{path}",
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _studio_bytes(base: str, api_key: str, path: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(
        f"{base}{path}",
        headers={"Accept": "audio/wav, */*", "X-Studio-Api-Key": api_key},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _save_audio_bytes(wav_bytes: bytes, out_path: Path) -> Path:
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".mp3":
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            print("WARNING: ffmpeg not found; saving as .wav instead.", file=sys.stderr)
            out_path = out_path.with_suffix(".wav")
            out_path.write_bytes(wav_bytes)
            return out_path
        tmp_wav = out_path.with_suffix(".tmp.wav")
        tmp_wav.write_bytes(wav_bytes)
        try:
            subprocess.run(
                [ffmpeg, "-y", "-i", str(tmp_wav), "-b:a", "192k", str(out_path)],
                check=True,
                capture_output=True,
            )
        finally:
            tmp_wav.unlink(missing_ok=True)
        return out_path
    out_path.write_bytes(wav_bytes)
    return out_path


def _build_remote_direct_script(engine: str) -> str:
    """Python script executed on the Colab GPU VM for standalone local-reference synthesis."""
    return f"""
import gc, json, os, subprocess, sys, tempfile, time
from pathlib import Path

ENGINE = {engine!r}
REPO_URL = {REPO_URL!r}

if not Path("/content/swar-clone/src").is_dir():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/swar-clone"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/content/swar-clone[server]", "soundfile"], check=True)
    if ENGINE == "voxcpm2":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "voxcpm"], check=True)
    elif ENGINE == "chatterbox":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "librosa>=0.11.0", "s3tokenizer", "transformers>=4.46.3", "diffusers>=0.29.0", "conformer>=0.3.2", "safetensors>=0.5.3", "pyloudnorm", "omegaconf", "huggingface_hub", "pydub", "einops"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/resemble-ai/Perth.git@master"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/resemble-ai/chatterbox.git"], check=True)
    elif ENGINE == "maya2":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "maya3[server] @ git+https://github.com/MayaResearch/maya2-native", "--extra-index-url", "https://download.pytorch.org/whl/cu128"], check=True)

if "/content/swar-clone/src" not in sys.path:
    sys.path.insert(0, "/content/swar-clone/src")

import torch
from swar_clone.audio_utils import stitch_wav_files
from swar_clone.config import SwarConfig
from swar_clone.engines import SynthesisRequest, create_engine
from swar_clone.text_normalizer import normalize_text

os.environ["SWAR_ENGINE"] = ENGINE
if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
    os.environ["SWAR_VOXCPM_OPTIMIZE"] = "0"
os.environ["SWAR_CHATTERBOX_SINGLE_MODEL"] = "1"

job = json.loads(Path("/content/swar_job.json").read_text(encoding="utf-8"))
ref_path = Path("/content/swar_ref.wav")

if globals().get("_SWAR_ENGINE_NAME") == ENGINE and globals().get("_SWAR_ENGINE_OBJ") is not None:
    eng = globals()["_SWAR_ENGINE_OBJ"]
    print(f"[colab] Reusing warm {{ENGINE}} engine", flush=True)
else:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[colab] Loading {{ENGINE}} onto GPU...", flush=True)
    cfg = SwarConfig.load()
    eng = create_engine(ENGINE, cfg)
    if hasattr(eng, "warmup"):
        eng.warmup()
    globals()["_SWAR_ENGINE_NAME"] = ENGINE
    globals()["_SWAR_ENGINE_OBJ"] = eng
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

norm = normalize_text(job["text"], language=job.get("language", "auto"), max_chunk_chars=240)
chunks = norm.chunks
print(f"[colab] Synthesizing {{len(chunks)}} chunk(s) ({{norm.target_language}})...", flush=True)
t0 = time.monotonic()

with tempfile.TemporaryDirectory(prefix="swar_cli_") as tmp_str:
    tmp_dir = Path(tmp_str)
    chunk_wavs = []
    sr = 48000
    for idx, ch in enumerate(chunks, start=1):
        print(f"[colab] Chunk {{idx}}/{{len(chunks)}}...", flush=True)
        out_p = tmp_dir / f"c_{{idx:04d}}.wav"
        req = SynthesisRequest(
            text=ch,
            language=norm.target_language,
            voice_id=job.get("voice_id", "voice"),
            ref_audio_path=ref_path,
            ref_text=job.get("ref_text", ""),
            ref_language=job.get("ref_language", norm.target_language if norm.target_language in ("hi", "en") else "en"),
            exaggeration=float(job.get("exaggeration", 0.5)),
            cfg_weight=float(job.get("cfg_weight", 0.55)),
            style_prompt=job.get("style_prompt", ""),
        )
        wav_p, sr = eng.synthesize_chunk(req, out_p)
        chunk_wavs.append(wav_p)

    out_wav = Path("/content/swar_out.wav")
    _, sr, duration_sec = stitch_wav_files(chunk_wavs, out_wav)
    meta = {{
        "duration_sec": duration_sec,
        "sample_rate": sr,
        "engine": eng.name,
        "chunks": len(chunks),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }}
    Path("/content/swar_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print("[colab] Done:", json.dumps(meta), flush=True)
"""


def _build_remote_studio_oneshot_script(
    engine: str,
    studio_url: str,
    worker_id: str,
    worker_secret: str,
) -> str:
    """One-shot headless worker that pulls 1 job from Swar Clone Studio, uploads WAV, and exits."""
    return f"""
import base64, gc, json, os, subprocess, sys, tempfile, time, traceback, urllib.error, urllib.request
from pathlib import Path

ENGINE = {engine!r}
REPO_URL = {REPO_URL!r}
BASE = {studio_url.rstrip("/")!r}
WORKER_ID = {worker_id!r}
WORKER_SECRET = {worker_secret!r}
STUDIO_API_KEY = Path("/content/.swar_studio_key").read_text(encoding="utf-8").strip()
Path("/content/.swar_studio_key").unlink(missing_ok=True)

if not Path("/content/swar-clone/src").is_dir():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/swar-clone"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/content/swar-clone[server]", "soundfile"], check=True)
    if ENGINE == "voxcpm2":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "voxcpm"], check=True)
    elif ENGINE == "chatterbox":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "librosa>=0.11.0", "s3tokenizer", "transformers>=4.46.3", "diffusers>=0.29.0", "conformer>=0.3.2", "safetensors>=0.5.3", "pyloudnorm", "omegaconf", "huggingface_hub", "pydub", "einops"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/resemble-ai/Perth.git@master"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/resemble-ai/chatterbox.git"], check=True)
    elif ENGINE == "maya2":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "maya3[server] @ git+https://github.com/MayaResearch/maya2-native", "--extra-index-url", "https://download.pytorch.org/whl/cu128"], check=True)

if "/content/swar-clone/src" not in sys.path:
    sys.path.insert(0, "/content/swar-clone/src")

import torch
from swar_clone.audio_utils import stitch_wav_files
from swar_clone.config import SwarConfig
from swar_clone.engines import SynthesisRequest, create_engine
from swar_clone.text_normalizer import chunk_text

os.environ["SWAR_ENGINE"] = ENGINE
if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
    os.environ["SWAR_VOXCPM_OPTIMIZE"] = "0"
os.environ["SWAR_CHATTERBOX_SINGLE_MODEL"] = "1"

gpu_name = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
if globals().get("_SWAR_ENGINE_NAME") == ENGINE and globals().get("_SWAR_ENGINE_OBJ") is not None:
    eng = globals()["_SWAR_ENGINE_OBJ"]
else:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[colab] Loading {{ENGINE}} on {{gpu_name}}...", flush=True)
    cfg = SwarConfig.load()
    eng = create_engine(ENGINE, cfg)
    if hasattr(eng, "warmup"):
        eng.warmup()
    globals()["_SWAR_ENGINE_NAME"] = ENGINE
    globals()["_SWAR_ENGINE_OBJ"] = eng
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

vram_now = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], text=True).strip()

def _api_json(path, payload, timeout=25, with_key=False):
    headers = {{
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Worker-Id": WORKER_ID,
        "X-Worker-Secret": WORKER_SECRET,
    }}
    if with_key:
        headers["X-Studio-Api-Key"] = STUDIO_API_KEY
    req = urllib.request.Request(f"{{BASE}}{{path}}", data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

reg = _api_json("/api/worker/register", {{"gpuName": gpu_name, "engine": ENGINE, "vram": vram_now}}, with_key=True)
print("[colab] Registered with Studio:", reg, flush=True)

deadline = time.monotonic() + 180
while time.monotonic() < deadline:
    resp = _api_json("/api/worker/poll", {{"waitMs": 10000}}, timeout=25)
    if resp.get("shutdown"):
        print("[colab] Shutdown received.", flush=True)
        break
    job = resp.get("job")
    if not job:
        continue
    job_id = job["jobId"]
    t0 = time.monotonic()
    try:
        chunks = job.get("chunks") or chunk_text(job.get("text", ""), max_chars=240)
        total = len(chunks)
        with tempfile.TemporaryDirectory(prefix="swar_job_") as tmp_str:
            tmp_dir = Path(tmp_str)
            ref_path = tmp_dir / "ref.wav"
            ref_path.write_bytes(base64.b64decode(job["ref_audio_b64"]))
            chunk_wavs = []
            sr = 48000
            for idx, ch in enumerate(chunks, start=1):
                try:
                    _api_json(f"/api/worker/jobs/{{job_id}}/progress", {{"stage": f"Synthesizing chunk {{idx}}/{{total}}", "currentChunk": idx, "totalChunks": total}}, timeout=10)
                except Exception:
                    pass
                out_p = tmp_dir / f"c_{{idx:04d}}.wav"
                req_obj = SynthesisRequest(
                    text=ch,
                    language=str(job.get("language", "en")),
                    voice_id=str(job.get("voice_id", "voice")),
                    ref_audio_path=ref_path,
                    ref_text=str(job.get("ref_text", "")),
                    ref_language=str(job.get("ref_language", "en")),
                    exaggeration=float(job.get("exaggeration", 0.5)),
                    cfg_weight=float(job.get("cfg_weight", 0.55)),
                    style_prompt=str(job.get("style_prompt", "")),
                )
                wav_p, sr = eng.synthesize_chunk(req_obj, out_p)
                chunk_wavs.append(wav_p)
            stitched = tmp_dir / "stitched.wav"
            _, sr, duration_sec = stitch_wav_files(chunk_wavs, stitched)
            wav_bytes = stitched.read_bytes()
            req = urllib.request.Request(
                f"{{BASE}}/api/worker/jobs/{{job_id}}/complete",
                data=wav_bytes,
                headers={{
                    "Content-Type": "audio/wav",
                    "X-Worker-Id": WORKER_ID,
                    "X-Worker-Secret": WORKER_SECRET,
                    "X-Sample-Rate": str(sr),
                    "X-Duration-Sec": str(duration_sec),
                    "X-Engine": str(eng.name),
                    "X-Mime-Type": "audio/wav",
                }},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                r.read()
            print(f"[colab] Uploaded {{duration_sec}}s @ {{sr}} Hz in {{time.monotonic() - t0:.1f}}s", flush=True)
    except Exception as exc:
        traceback.print_exc()
        try:
            _api_json(f"/api/worker/jobs/{{job_id}}/fail", {{"error": f"{{eng.name}}: {{exc}}"}}, timeout=10)
        except Exception:
            pass
        raise
    break
"""


def cmd_check(args: argparse.Namespace) -> None:
    colab_bin = _find_colab_bin()
    print("=== 1. Colab CLI Version ===")
    _run_colab(colab_bin, args.auth, ["version"], check=False)
    print("\n=== 2. Google AI Pro / Colab Compute Units ===")
    _run_colab(colab_bin, args.auth, ["usage"], check=False)
    print("\n=== 3. Active Colab Sessions ===")
    _run_colab(colab_bin, args.auth, ["sessions"], check=False)
    api_key = _get_studio_key()
    print("\n=== 4. Studio API Key ===")
    if api_key:
        base = (args.studio_url or os.environ.get("SWAR_STUDIO_URL") or DEFAULT_STUDIO_URL).rstrip("/")
        try:
            st = _studio_json(base, api_key, "/api/agent/status")
            voices = [v["displayName"] for v in st.get("voices", [])]
            print(f"Studio key VALID. Enrolled voices: {voices}")
        except Exception as exc:
            print(f"Studio key check failed: {exc}")
    else:
        print(f"Not configured (optional for --studio-voice; run `python3 scripts/colab_cli_voiceover.py save-key`).")


def cmd_save_key(_args: argparse.Namespace) -> None:
    key = getpass.getpass("Paste your Swar Clone Studio API Key (swar_live_...): ").strip()
    if not key.startswith("swar_live_"):
        print("ERROR: Key must start with 'swar_live_'.", file=sys.stderr)
        sys.exit(2)
    ENV_FILE.parent.mkdir(parents=True, exist_ok=True)
    ENV_FILE.write_text(f"SWAR_STUDIO_RAW_KEY={key}\n", encoding="utf-8")
    os.chmod(ENV_FILE, 0o600)
    print(f"Saved securely to {ENV_FILE} (chmod 600).")


def cmd_stop(args: argparse.Namespace) -> None:
    colab_bin = _find_colab_bin()
    _run_colab(colab_bin, args.auth, ["stop", "-s", args.session], check=False)
    _run_colab(colab_bin, args.auth, ["sessions"], check=False)


def cmd_speak(args: argparse.Namespace) -> None:
    colab_bin = _find_colab_bin()
    text = Path(args.text_file).read_text(encoding="utf-8").strip() if args.text_file else (args.text or "").strip()
    if not text:
        print("ERROR: Provide --text or --text-file.", file=sys.stderr)
        sys.exit(2)

    use_studio = bool(args.studio_voice or args.profile_id)
    if not use_studio and not args.ref_audio:
        # Default to Studio primary voice if Studio API key is configured
        if _get_studio_key():
            use_studio = True
        else:
            print(
                "ERROR: Provide either --studio-voice \"My Voice v2\" (with Studio API key) "
                "or --ref-audio /path/to/voice.wav.",
                file=sys.stderr,
            )
            sys.exit(2)

    session = args.session
    created_session = False

    if not args.reuse_session:
        print(f"[local] Provisioning Colab {args.gpu} GPU session '{session}'...", file=sys.stderr, flush=True)
        new_args = ["new", "-s", session, "--gpu", args.gpu]
        if args.high_mem:
            new_args.append("--high-mem")
        _run_colab(colab_bin, args.auth, new_args, check=True)
        created_session = True

    try:
        if use_studio:
            api_key = _get_studio_key()
            if not api_key:
                print(
                    "ERROR: Studio API key required for --studio-voice.\n"
                    "Run: python3 scripts/colab_cli_voiceover.py save-key",
                    file=sys.stderr,
                )
                sys.exit(2)
            base = (args.studio_url or os.environ.get("SWAR_STUDIO_URL") or DEFAULT_STUDIO_URL).rstrip("/")
            worker_id = secrets.token_hex(12)
            worker_secret = secrets.token_urlsafe(24)

            with tempfile.TemporaryDirectory(prefix="swar_colab_studio_") as tmp_str:
                tmp_dir = Path(tmp_str)
                key_file = tmp_dir / "studio_key.txt"
                key_file.write_text(api_key, encoding="utf-8")
                os.chmod(key_file, 0o600)
                _run_colab(colab_bin, args.auth, ["upload", "-s", session, str(key_file), "/content/.swar_studio_key"])

                worker_script = tmp_dir / "oneshot_worker.py"
                worker_script.write_text(
                    _build_remote_studio_oneshot_script(args.engine, base, worker_id, worker_secret),
                    encoding="utf-8",
                )

                exec_cmd = _colab_base_cmd(colab_bin, args.auth) + ["exec", "-s", session, "--timeout", str(max(args.timeout, 600)), "-f", str(worker_script)]
                print("[local] Booting VoxCPM2 one-shot worker on Colab GPU...", file=sys.stderr, flush=True)
                worker_proc = subprocess.Popen(exec_cmd, stdout=sys.stderr, stderr=sys.stderr)

                try:
                    # Wait for our specific worker_id to register with Studio
                    wait_deadline = time.monotonic() + 300
                    while time.monotonic() < wait_deadline:
                        if worker_proc.poll() is not None:
                            raise RuntimeError(f"Colab worker exited early with code {worker_proc.returncode}")
                        st = _studio_json(base, api_key, "/api/agent/status")
                        if st.get("connected") and (st.get("worker") or {}).get("workerId") == worker_id:
                            break
                        time.sleep(2.5)
                    else:
                        raise TimeoutError("Timed out waiting for Colab GPU worker to load model and register.")

                    payload: dict = {
                        "text": text,
                        "language": args.language,
                        "engine": args.engine,
                        "exaggeration": args.exaggeration,
                        "cfgWeight": args.cfg_weight,
                        "stylePrompt": args.style_prompt,
                        "disconnectAfter": True,
                    }
                    if args.profile_id:
                        payload["profileId"] = args.profile_id
                    if args.studio_voice:
                        payload["voiceName"] = args.studio_voice

                    submitted = _studio_json(base, api_key, "/api/agent/voiceover", payload)
                    job_id = submitted["jobId"]
                    print(
                        f"[local] Queued Studio job {job_id} ({submitted.get('totalChunks', 1)} chunk(s), voice='{submitted.get('voiceName')}')",
                        file=sys.stderr,
                        flush=True,
                    )

                    poll_deadline = time.monotonic() + args.timeout
                    final_job = None
                    last_stage = ""
                    while time.monotonic() < poll_deadline:
                        time.sleep(1.5)
                        info = _studio_json(base, api_key, f"/api/agent/jobs/{job_id}")
                        stage = str(info.get("stage") or "")
                        if stage != last_stage:
                            print(f"[{info.get('elapsedSec', 0)}s] {stage}", file=sys.stderr, flush=True)
                            last_stage = stage
                        if info.get("status") == "completed":
                            final_job = info
                            break
                        if info.get("status") == "failed":
                            raise RuntimeError(info.get("error") or "Synthesis failed on Colab GPU.")

                    if not final_job:
                        raise TimeoutError(f"Synthesis timed out after {args.timeout}s.")

                    wav_bytes = _studio_bytes(base, api_key, f"/api/agent/jobs/{job_id}/audio")
                    saved_path = _save_audio_bytes(wav_bytes, Path(args.out))
                    result = {
                        "ok": True,
                        "mode": "studio_voice",
                        "gpu": args.gpu,
                        "output_path": str(saved_path),
                        "bytes": saved_path.stat().st_size,
                        "duration_sec": final_job.get("durationSec"),
                        "sample_rate": final_job.get("sampleRate"),
                        "engine": final_job.get("engineUsed"),
                        "colab_stopped": not args.keep,
                    }
                    print(json.dumps(result, indent=2, ensure_ascii=False))
                finally:
                    try:
                        worker_proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        worker_proc.terminate()
        else:
            ref_file = Path(args.ref_audio).expanduser().resolve()
            if not ref_file.is_file():
                print(f"ERROR: Reference audio file not found: {ref_file}", file=sys.stderr)
                sys.exit(2)

            with tempfile.TemporaryDirectory(prefix="swar_colab_direct_") as tmp_str:
                tmp_dir = Path(tmp_str)
                job_file = tmp_dir / "swar_job.json"
                job_file.write_text(
                    json.dumps(
                        {
                            "text": text,
                            "language": args.language,
                            "ref_text": args.ref_text,
                            "ref_language": args.ref_language,
                            "exaggeration": args.exaggeration,
                            "cfg_weight": args.cfg_weight,
                            "style_prompt": args.style_prompt,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                synth_script = tmp_dir / "direct_synth.py"
                synth_script.write_text(_build_remote_direct_script(args.engine), encoding="utf-8")

                print("[local] Uploading reference clip & job to Colab GPU...", file=sys.stderr, flush=True)
                _run_colab(colab_bin, args.auth, ["upload", "-s", session, str(ref_file), "/content/swar_ref.wav"])
                _run_colab(colab_bin, args.auth, ["upload", "-s", session, str(job_file), "/content/swar_job.json"])

                print(f"[local] Running {args.engine} synthesis on Colab {args.gpu}...", file=sys.stderr, flush=True)
                _run_colab(colab_bin, args.auth, ["exec", "-s", session, "--timeout", str(max(args.timeout, 600)), "-f", str(synth_script)])

                dl_wav = tmp_dir / "swar_out.wav"
                dl_meta = tmp_dir / "swar_meta.json"
                _run_colab(colab_bin, args.auth, ["download", "-s", session, "/content/swar_out.wav", str(dl_wav)])
                _run_colab(colab_bin, args.auth, ["download", "-s", session, "/content/swar_meta.json", str(dl_meta)], check=False)

                saved_path = _save_audio_bytes(dl_wav.read_bytes(), Path(args.out))
                meta = json.loads(dl_meta.read_text(encoding="utf-8")) if dl_meta.is_file() else {}
                result = {
                    "ok": True,
                    "mode": "local_reference",
                    "gpu": args.gpu,
                    "output_path": str(saved_path),
                    "bytes": saved_path.stat().st_size,
                    "duration_sec": meta.get("duration_sec"),
                    "sample_rate": meta.get("sample_rate", 48000),
                    "engine": meta.get("engine", args.engine),
                    "colab_stopped": not args.keep,
                }
                print(json.dumps(result, indent=2, ensure_ascii=False))
    finally:
        if not args.keep and (created_session or args.reuse_session):
            print(f"[local] Tearing down Colab GPU session '{session}' to protect Compute Units...", file=sys.stderr, flush=True)
            _run_colab(colab_bin, args.auth, ["stop", "-s", session], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-click headless Google Colab voiceover runner (google-colab-cli)"
    )
    parser.add_argument("--auth", default="default", choices=["default", "oauth2", "adc"], help="Colab CLI auth provider")
    parser.add_argument("--studio-url", default="", help="Override Swar Clone Studio URL")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="Check colab-cli install, AI Pro Compute Units, active sessions & Studio key")
    sub.add_parser("save-key", help="Securely save your Swar Clone Studio API key to ~/.swar-clone/studio.env")

    p_stop = sub.add_parser("stop", help="Stop an active Colab session and list remaining sessions")
    p_stop.add_argument("-s", "--session", default="swar_vo", help="Session name (default: swar_vo)")

    p_speak = sub.add_parser("speak", help="Provision Colab GPU -> generate cloned audio -> download -> stop GPU")
    p_speak.add_argument("--text", default="", help="Script text to synthesize")
    p_speak.add_argument("--text-file", default="", help="UTF-8 file containing script text")
    p_speak.add_argument("--language", default="auto", choices=["auto", "hi", "en", "hinglish"])
    p_speak.add_argument("--studio-voice", default="", help="Enrolled Studio voice display name (e.g., 'My Voice v2')")
    p_speak.add_argument("--profile-id", default="", help="Explicit Studio voice profile ID")
    p_speak.add_argument("--ref-audio", default="", help="Local reference audio WAV/MP3 path (standalone mode)")
    p_speak.add_argument("--ref-text", default="", help="Exact transcript of --ref-audio")
    p_speak.add_argument("--ref-language", default="en", choices=["hi", "en"])
    p_speak.add_argument("--engine", default="voxcpm2", choices=["voxcpm2", "chatterbox", "maya2"])
    p_speak.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100"], help="Colab GPU type (T4 recommended for reliability)")
    p_speak.add_argument("--high-mem", action="store_true", help="Request high-RAM machine shape")
    p_speak.add_argument("--exaggeration", type=float, default=0.5)
    p_speak.add_argument("--cfg-weight", type=float, default=0.55)
    p_speak.add_argument("--style-prompt", default="")
    p_speak.add_argument("--out", default="voiceover.wav", help="Output .wav or .mp3 file path")
    p_speak.add_argument("-s", "--session", default="swar_vo", help="Colab CLI session name")
    p_speak.add_argument("--keep", action="store_true", help="Keep Colab GPU alive after generating (for back-to-back clips)")
    p_speak.add_argument("--reuse-session", action="store_true", help="Reuse an already-warm Colab session")
    p_speak.add_argument("--timeout", type=int, default=360, help="Max synthesis timeout in seconds")

    args = parser.parse_args()
    if args.command == "check":
        cmd_check(args)
    elif args.command == "save-key":
        cmd_save_key(args)
    elif args.command == "stop":
        cmd_stop(args)
    elif args.command == "speak":
        cmd_speak(args)


if __name__ == "__main__":
    main()
