"""Hybrid Remote GPU Server for Swar Clone (FastAPI).

Run this on a Google Colab GPU, RunPod, Lambda, or home NVIDIA Linux PC to expose:
  1. GET  /health           -> GPU & engine status
  2. POST /v1/clone/speak   -> Clone-and-speak endpoint used by RemoteGPUEngine
  3. POST /v1/audio/speech  -> OpenAI-compatible TTS endpoint for any client
  4. GET/POST/DELETE /v1/voices -> Manage server-side voice profiles
  5. POST /mcp              -> Native Streamable HTTP MCP endpoint for Antigravity
                               Web / Mobile / Remote Agents!
"""

from __future__ import annotations

import argparse
import base64
import hmac
import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

from . import __version__
from .audio_utils import export_audio_format, stitch_wav_files
from .config import SwarConfig, detect_hardware, detect_installed_engines, get_data_dir
from .engines import SynthesisRequest, TTSEngine, create_engine, resolve_engine_name
from .mcp_server import MCPToolRegistry
from .synthesizer import VoiceSynthesizer
from .text_normalizer import chunk_text, detect_language, normalize_text
from .voice_store import VoiceStore


def create_app(
    data_dir: Path | None = None,
    api_token: str | None = None,
    custom_engine: TTSEngine | None = None,
    preload_engine: str = "",
) -> Any:
    """Create and configure the FastAPI application."""
    try:
        from fastapi import Body, Depends, FastAPI, Header, HTTPException, Response
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI / Uvicorn are required to run the remote GPU server.\n"
            "Install with: pip install 'swar-clone[server]'"
        ) from exc

    base_dir = data_dir or get_data_dir()
    expected_token = (
        api_token if api_token is not None else os.environ.get("SWAR_SERVER_TOKEN", "")
    ).strip()

    app = FastAPI(
        title="Swar Clone Remote GPU Server",
        version=__version__,
        description="Hindi & English Voice Cloning REST + OpenAI TTS + Streamable HTTP MCP server.",
    )

    cors_origins = [
        "https://swar-clone-studio-690968536957.asia-south1.run.app",
        "https://swar-clone-studio-xbgskr26wq-el.a.run.app",
        "http://localhost:5173",
        "http://localhost:8080",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8080",
    ]
    extra_origins = os.environ.get("SWAR_CORS_ORIGINS", "").strip()
    if extra_origins:
        cors_origins.extend([o.strip() for o in extra_origins.split(",") if o.strip()])

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_origin_regex=r"^https://(swar-clone-studio-[a-z0-9-]+\.a\.run\.app|swar-clone-studio-[a-z0-9-]+\.[a-z0-9-]+\.run\.app|[a-z0-9-]+\.cloud\.run)$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept"],
        expose_headers=["X-Sample-Rate", "X-Duration-Sec", "X-Engine"],
    )

    import secrets
    import threading
    import time

    cfg = SwarConfig.load(base_dir)
    store = VoiceStore(base_dir)
    synth = VoiceSynthesizer(config=cfg, store=store, data_dir=base_dir)
    mcp_registry = MCPToolRegistry(data_dir=base_dir, custom_engine=custom_engine)
    engine_cache: dict[str, TTSEngine] = {}
    synth_lock = threading.Lock()
    jobs_lock = threading.Lock()
    jobs: dict[str, dict[str, Any]] = {}

    def verify_auth(authorization: str | None = Header(default=None)) -> None:
        if not expected_token:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        provided = authorization[len("Bearer ") :].strip()
        if not hmac.compare_digest(provided, expected_token):
            raise HTTPException(status_code=403, detail="Invalid Bearer token")

    def _get_engine(requested: str, language: str) -> TTSEngine:
        if custom_engine is not None:
            return custom_engine
        name = resolve_engine_name(requested=requested, config=cfg, language=language)
        if name == "remote":
            raise HTTPException(
                status_code=400,
                detail="Remote GPU server cannot proxy to 'remote'; install chatterbox, maya2, or voxcpm2.",
            )
        if name not in engine_cache:
            engine_cache[name] = create_engine(name, cfg)
        eng = engine_cache[name]
        if not eng.is_available():
            raise HTTPException(
                status_code=503,
                detail=f"Engine '{name}' is not installed on this GPU server.",
            )
        return eng

    if preload_engine and custom_engine is None:
        try:
            eng = _get_engine(preload_engine, "en")
            if hasattr(eng, "warmup"):
                print(f"[swar-clone-server] Preloading {eng.name} onto GPU...", flush=True)
                eng.warmup()
                print(f"[swar-clone-server] {eng.name} preloaded and ready!", flush=True)
        except Exception as exc:
            print(f"[swar-clone-server] Warning during preload: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()

    def _prune_jobs() -> None:
        now = time.monotonic()
        with jobs_lock:
            expired = [jid for jid, j in jobs.items() if now - j["created_at"] > 900]
            for jid in expired:
                jobs.pop(jid, None)
            if len(jobs) > 20:
                oldest = sorted(jobs.items(), key=lambda kv: kv[1]["created_at"])[: len(jobs) - 20]
                for jid, _ in oldest:
                    jobs.pop(jid, None)

    def _prepare_clone_inputs(payload: dict[str, Any]) -> tuple[list[str], str, TTSEngine]:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise HTTPException(status_code=400, detail="'text' is required.")

        lang_req = str(payload.get("language", "auto")).lower()
        do_norm = bool(payload.get("normalize", True))
        if do_norm:
            norm = normalize_text(text, language=lang_req, max_chunk_chars=cfg.max_chunk_chars)
            chunks = norm.chunks
            target_lang = norm.target_language
        else:
            target_lang = detect_language(text) if lang_req == "auto" else lang_req
            chunks = chunk_text(text, max_chars=cfg.max_chunk_chars)

        engine = _get_engine(str(payload.get("engine", "auto")), target_lang)
        return chunks, target_lang, engine

    def _execute_clone_synthesis(
        payload: dict[str, Any],
        chunks: list[str],
        target_lang: str,
        engine: TTSEngine,
        progress_cb: Any = None,
    ) -> dict[str, Any]:
        voice_id = str(payload.get("voice_id", "ephemeral"))
        ref_b64 = str(payload.get("ref_audio_b64", "")).strip()
        ref_text = str(payload.get("ref_text", ""))
        ref_lang = str(payload.get("ref_language", target_lang))
        fmt = str(payload.get("response_format", "wav")).lower()

        with synth_lock:
            with tempfile.TemporaryDirectory(prefix="swar_remote_") as tmp_str:
                tmp_dir = Path(tmp_str)
                if ref_b64:
                    ref_path = tmp_dir / "ref.wav"
                    ref_path.write_bytes(base64.b64decode(ref_b64))
                else:
                    try:
                        profile = store.get_voice(voice_id)
                    except FileNotFoundError as exc:
                        raise HTTPException(status_code=404, detail=str(exc)) from exc
                    clip = profile.select_clip_for_language(target_lang)
                    ref_path = Path(clip.audio_path)
                    if not ref_text:
                        ref_text = clip.transcript
                    ref_lang = clip.language

                chunk_wavs: list[Path] = []
                sr = 24000
                total_chunks = len(chunks)
                for idx, chunk in enumerate(chunks):
                    if progress_cb:
                        progress_cb(idx + 1, total_chunks, f"Synthesizing chunk {idx + 1}/{total_chunks}")
                    chunk_out = tmp_dir / f"c_{idx:04d}.wav"
                    req = SynthesisRequest(
                        text=chunk,
                        language=target_lang,
                        voice_id=voice_id,
                        ref_audio_path=ref_path,
                        ref_text=ref_text,
                        ref_language=ref_lang,
                        exaggeration=float(payload.get("exaggeration", 0.5)),
                        cfg_weight=float(payload.get("cfg_weight", 0.5)),
                        style_prompt=str(payload.get("style_prompt", "")),
                        seed=int(payload["seed"]) if payload.get("seed") is not None else None,
                    )
                    wav_p, sr = engine.synthesize_chunk(req, chunk_out)
                    chunk_wavs.append(wav_p)

                if progress_cb:
                    progress_cb(total_chunks, total_chunks, "Stitching audio")
                stitched = tmp_dir / "stitched.wav"
                _, sr, duration_sec = stitch_wav_files(chunk_wavs, stitched)
                final_file = tmp_dir / f"final.{fmt}"
                export_audio_format(stitched, final_file, audio_format=fmt)
                audio_bytes = final_file.read_bytes()

        return {
            "audio_bytes": audio_bytes,
            "media_type": "audio/mpeg" if fmt == "mp3" else "audio/wav",
            "sample_rate": sr,
            "duration_sec": duration_sec,
            "engine": engine.name,
            "language": target_lang,
            "ref_language": ref_lang,
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "hardware": detect_hardware(),
            "engines": detect_installed_engines(cfg),
            "loaded_engines": list(engine_cache.keys()),
            "auth_enabled": bool(expected_token),
            "async_jobs": True,
        }

    @app.get("/v1/voices", dependencies=[Depends(verify_auth)])
    def list_voices() -> dict[str, Any]:
        voices = [v.to_dict() for v in store.list_voices()]
        return {"count": len(voices), "voices": voices}

    @app.post("/v1/voices", dependencies=[Depends(verify_auth)])
    def enroll_voice_api(payload: dict[str, Any]) -> dict[str, Any]:
        voice_id = str(payload.get("voice_id", "")).strip()
        audio_b64 = str(payload.get("audio_b64", "")).strip()
        language = str(payload.get("language", "hi")).strip().lower()
        if not voice_id or not audio_b64:
            raise HTTPException(status_code=400, detail="'voice_id' and 'audio_b64' are required.")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(base64.b64decode(audio_b64))
            tmp_path = Path(tmp.name)
        try:
            profile, clip = store.enroll_voice(
                voice_id=voice_id,
                audio_path=tmp_path,
                language=language,
                transcript=str(payload.get("transcript", "")),
                display_name=str(payload.get("display_name", "")),
                consent_confirmed=bool(payload.get("consent_confirmed", True)),
                preferred_engine=str(payload.get("preferred_engine", "auto")),
                style_notes=str(payload.get("style_notes", "")),
                auto_transcribe=bool(payload.get("auto_transcribe", True)),
            )
            return {"status": "enrolled", "profile": profile.to_dict(), "clip": clip.audio_path}
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.delete("/v1/voices/{voice_id}", dependencies=[Depends(verify_auth)])
    def delete_voice_api(voice_id: str) -> dict[str, Any]:
        return {"voice_id": voice_id, "deleted": store.delete_voice(voice_id)}

    @app.post("/v1/clone/jobs", dependencies=[Depends(verify_auth)], response_model=None)
    def create_clone_job(payload: dict[str, Any]) -> Any:
        """Start an async voice-cloning job (instant 202 response; immune to 30s tunnel timeouts)."""
        _prune_jobs()
        chunks, target_lang, engine = _prepare_clone_inputs(payload)
        job_id = secrets.token_hex(12)
        job_state: dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "stage": f"Queued ({len(chunks)} chunk{'s' if len(chunks) != 1 else ''})",
            "current_chunk": 0,
            "total_chunks": len(chunks),
            "engine": engine.name,
            "language": target_lang,
            "created_at": time.monotonic(),
            "finished_at": None,
            "result": None,
            "error": None,
        }
        with jobs_lock:
            jobs[job_id] = job_state

        def _worker() -> None:
            def _on_progress(cur: int, tot: int, stage: str) -> None:
                with jobs_lock:
                    job_state["status"] = "running"
                    job_state["current_chunk"] = cur
                    job_state["total_chunks"] = tot
                    job_state["stage"] = stage

            try:
                with jobs_lock:
                    job_state["status"] = "running"
                    job_state["stage"] = f"Synthesizing chunk 1/{len(chunks)}"
                res = _execute_clone_synthesis(
                    payload=payload,
                    chunks=chunks,
                    target_lang=target_lang,
                    engine=engine,
                    progress_cb=_on_progress,
                )
                with jobs_lock:
                    job_state["status"] = "completed"
                    job_state["stage"] = "Completed"
                    job_state["result"] = res
                    job_state["finished_at"] = time.monotonic()
            except HTTPException as exc:
                with jobs_lock:
                    job_state["status"] = "failed"
                    job_state["error"] = str(exc.detail)
                    job_state["finished_at"] = time.monotonic()
            except Exception as exc:
                traceback.print_exc()
                with jobs_lock:
                    job_state["status"] = "failed"
                    job_state["error"] = f"{engine.name} synthesis error: {exc}"
                    job_state["finished_at"] = time.monotonic()

        threading.Thread(target=_worker, daemon=True).start()
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job_id,
                "status": "queued",
                "total_chunks": len(chunks),
                "engine": engine.name,
                "language": target_lang,
            },
        )

    @app.get("/v1/clone/jobs/{job_id}", dependencies=[Depends(verify_auth)])
    def get_clone_job_status(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Synthesis job not found or expired.")
            elapsed = round((job["finished_at"] or time.monotonic()) - job["created_at"], 1)
            out: dict[str, Any] = {
                "job_id": job_id,
                "status": job["status"],
                "stage": job["stage"],
                "current_chunk": job["current_chunk"],
                "total_chunks": job["total_chunks"],
                "elapsed_sec": elapsed,
                "engine": job["engine"],
                "language": job["language"],
                "error": job["error"],
            }
            if job["status"] == "completed" and job["result"]:
                res = job["result"]
                out["sample_rate"] = res["sample_rate"]
                out["duration_sec"] = res["duration_sec"]
                out["engine"] = res["engine"]
                out["reference_clip_language"] = res["ref_language"]
                out["mime_type"] = res["media_type"]
            return out

    @app.get("/v1/clone/jobs/{job_id}/audio", dependencies=[Depends(verify_auth)], response_model=None)
    def get_clone_job_audio(job_id: str) -> Any:
        with jobs_lock:
            job = jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Synthesis job not found or expired.")
            if job["status"] != "completed" or not job["result"]:
                raise HTTPException(status_code=409, detail=f"Job status is '{job['status']}', audio not ready.")
            res = job["result"]
        return Response(
            content=res["audio_bytes"],
            media_type=res["media_type"],
            headers={
                "X-Sample-Rate": str(res["sample_rate"]),
                "X-Duration-Sec": str(res["duration_sec"]),
                "X-Engine": str(res["engine"]),
            },
        )

    @app.post("/v1/clone/speak", dependencies=[Depends(verify_auth)], response_model=None)
    def clone_speak(payload: dict[str, Any]) -> Any:
        chunks, target_lang, engine = _prepare_clone_inputs(payload)
        try:
            res = _execute_clone_synthesis(payload, chunks, target_lang, engine)
        except HTTPException:
            raise
        except Exception as exc:
            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"{engine.name} synthesis error: {exc}",
            ) from exc

        if payload.get("return_json"):
            return JSONResponse(
                {
                    "audio_b64": base64.b64encode(res["audio_bytes"]).decode("ascii"),
                    "sample_rate": res["sample_rate"],
                    "duration_sec": res["duration_sec"],
                    "engine": res["engine"],
                    "language": res["language"],
                }
            )
        return Response(
            content=res["audio_bytes"],
            media_type=res["media_type"],
            headers={
                "X-Sample-Rate": str(res["sample_rate"]),
                "X-Duration-Sec": str(res["duration_sec"]),
                "X-Engine": str(res["engine"]),
            },
        )

    @app.post("/v1/audio/speech", dependencies=[Depends(verify_auth)], response_model=None)
    def openai_compatible_speech(payload: dict[str, Any]) -> Any:
        """OpenAI-compatible /v1/audio/speech endpoint for drop-in client integration."""
        voice = str(payload.get("voice", "")).strip()
        text = str(payload.get("input", "")).strip()
        fmt = str(payload.get("response_format", "wav")).lower()
        lang = str(payload.get("language", "auto")).lower()
        eng = str(payload.get("model", "auto")).lower()
        if eng in ("tts-1", "tts-1-hd", "gpt-4o-mini-tts", "swar-clone"):
            eng = "auto"
        if not voice or not text:
            raise HTTPException(status_code=400, detail="'voice' and 'input' are required.")

        with tempfile.TemporaryDirectory(prefix="swar_oai_") as tmp_str:
            out_file = Path(tmp_str) / f"speech.{fmt}"
            try:
                res = synth.synthesize(
                    text=text,
                    voice_id=voice,
                    language=lang,
                    engine=eng,
                    output_path=out_file,
                    output_format=fmt,
                    custom_engine=custom_engine,
                )
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            data = res.audio_path.read_bytes()
        media = "audio/mpeg" if fmt == "mp3" else "audio/wav"
        return Response(
            content=data,
            media_type=media,
            headers={"X-Sample-Rate": str(res.sample_rate), "X-Engine": res.engine_name},
        )

    @app.post("/mcp", dependencies=[Depends(verify_auth)], response_model=None)
    def streamable_http_mcp(body: Any = Body(...)) -> Any:
        """Streamable HTTP MCP endpoint (MCP 2025-03-26) for remote Antigravity sessions."""
        if isinstance(body, list):
            responses = []
            for item in body:
                resp = mcp_registry.handle_jsonrpc(item)
                if resp is not None:
                    responses.append(resp)
            if not responses:
                return Response(status_code=202)
            return JSONResponse(responses)
        resp = mcp_registry.handle_jsonrpc(body)
        if resp is None:
            return Response(status_code=202)
        return JSONResponse(resp)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Swar Clone Remote GPU Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--token",
        default=os.environ.get("SWAR_SERVER_TOKEN", ""),
        help="Optional Bearer token (or set SWAR_SERVER_TOKEN env var)",
    )
    parser.add_argument("--data-dir", default="", help="Optional data directory override")
    parser.add_argument(
        "--preload",
        default="",
        help="Optional engine name to eagerly load into GPU memory at startup (e.g., voxcpm2).",
    )
    args = parser.parse_args()

    import uvicorn  # type: ignore

    data_dir = Path(args.data_dir).expanduser().resolve() if args.data_dir else None
    app = create_app(
        data_dir=data_dir,
        api_token=args.token,
        preload_engine=args.preload,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
