"""Zero-dependency Model Context Protocol (MCP) server for Swar Clone.

Implements JSON-RPC 2.0 over stdio (MCP 2024-11-05 / 2025-03-26) using only the
Python standard library so the Antigravity plugin connects immediately upon
installation, even before heavy ML dependencies (PyTorch / TTS models) are installed.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

from . import __version__
from .audio_utils import analyze_audio_quality, convert_and_clean_reference
from .config import (
    SUPPORTED_ENGINES,
    SwarConfig,
    detect_hardware,
    detect_installed_engines,
    get_data_dir,
    get_plugin_root,
    recommend_engine,
)
from .engines import TTSEngine
from .lora_helper import prepare_lora_dataset
from .synthesizer import VoiceSynthesizer
from .text_normalizer import normalize_text
from .voice_store import VoiceStore

PROTOCOL_VERSION = "2025-03-26"


class MCPToolRegistry:
    """Shared MCP tool dispatcher used by both stdio MCP and Streamable HTTP /mcp."""

    def __init__(
        self,
        data_dir: Path | None = None,
        custom_engine: TTSEngine | None = None,
    ) -> None:
        self.data_dir = data_dir or get_data_dir()
        self.custom_engine = custom_engine

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "check_environment",
                "description": (
                    "Inspect local hardware (NVIDIA CUDA GPU/VRAM, Apple Silicon MPS, CPU), "
                    "ffmpeg, installed voice-cloning engines (chatterbox, maya2, voxcpm2), "
                    "active backend configuration, and get a tailored engine recommendation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "language": {
                            "type": "string",
                            "enum": ["auto", "hi", "en", "hinglish"],
                            "description": "Primary language you plan to synthesize (default: auto).",
                        }
                    },
                },
            },
            {
                "name": "configure_backend",
                "description": (
                    "Configure Swar Clone's default engine (auto, chatterbox, maya2, voxcpm2, or remote), "
                    "compute device (auto/cuda/mps/cpu), or remote GPU server URL and bearer token."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "engine": {
                            "type": "string",
                            "enum": list(SUPPORTED_ENGINES),
                            "description": "Default TTS backend engine.",
                        },
                        "device": {
                            "type": "string",
                            "enum": ["auto", "cuda", "mps", "cpu"],
                            "description": "Local compute device preference.",
                        },
                        "remote_url": {
                            "type": "string",
                            "description": "HTTPS base URL of a remote Swar Clone GPU server (e.g., Colab/RunPod tunnel).",
                        },
                        "remote_token": {
                            "type": "string",
                            "description": "Optional Bearer token for authenticating to the remote GPU server.",
                        },
                        "remote_engine": {
                            "type": "string",
                            "enum": ["auto", "chatterbox", "maya2", "voxcpm2"],
                            "description": "Preferred engine to run on the remote GPU server.",
                        },
                        "default_language": {
                            "type": "string",
                            "enum": ["auto", "hi", "en", "hinglish"],
                            "description": "Default synthesis language.",
                        },
                        "output_format": {
                            "type": "string",
                            "enum": ["wav", "mp3", "flac", "ogg"],
                            "description": "Default output audio format (mp3/flac/ogg require ffmpeg).",
                        },
                    },
                },
            },
            {
                "name": "analyze_reference_audio",
                "description": (
                    "Audit a voice recording (WAV/MP3/M4A/FLAC) for voice-cloning quality: "
                    "duration, loudness (dBFS), clipping, silence ratio, and actionable recording tips."
                ),
                "inputSchema": {
                    "type": "object",
                    "required": ["audio_path"],
                    "properties": {
                        "audio_path": {
                            "type": "string",
                            "description": "Absolute or relative path to the speaker's reference audio file.",
                        }
                    },
                },
            },
            {
                "name": "enroll_voice",
                "description": (
                    "Enroll or update a speaker's Hindi ('hi') or English ('en') voice profile from a "
                    "clean 5–20 second recording. Call twice with the same voice_id (once for 'hi', once "
                    "for 'en') for optimal bilingual Hindi + English cloning."
                ),
                "inputSchema": {
                    "type": "object",
                    "required": ["voice_id", "audio_path", "language"],
                    "properties": {
                        "voice_id": {
                            "type": "string",
                            "description": "Short slug identifier for the voice (e.g., 'my_voice').",
                        },
                        "audio_path": {
                            "type": "string",
                            "description": "Path to the speaker's reference audio file (WAV/MP3/M4A/FLAC).",
                        },
                        "language": {
                            "type": "string",
                            "enum": ["hi", "en"],
                            "description": "Language spoken in this reference clip ('hi' or 'en').",
                        },
                        "transcript": {
                            "type": "string",
                            "description": (
                                "Exact transcript of what is spoken in the reference clip. Strongly "
                                "recommended for Maya 2 Native and VoxCPM2 Hi-Fi cloning."
                            ),
                        },
                        "display_name": {
                            "type": "string",
                            "description": "Human-friendly name for the voice profile.",
                        },
                        "consent_confirmed": {
                            "type": "boolean",
                            "description": "Confirm this is your own voice or you have explicit speaker consent (default: true).",
                        },
                        "preferred_engine": {
                            "type": "string",
                            "enum": list(SUPPORTED_ENGINES),
                            "description": "Optional preferred TTS engine for this voice.",
                        },
                        "style_notes": {
                            "type": "string",
                            "description": "Optional speaking style guidance (e.g., 'warm, conversational, clear pace').",
                        },
                    },
                },
            },
            {
                "name": "list_voices",
                "description": "List all enrolled voice profiles, their Hindi/English reference clips, and any attached LoRA checkpoints.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "delete_voice",
                "description": "Delete an enrolled voice profile and its stored reference clips.",
                "inputSchema": {
                    "type": "object",
                    "required": ["voice_id"],
                    "properties": {
                        "voice_id": {
                            "type": "string",
                            "description": "Voice ID to delete.",
                        }
                    },
                },
            },
            {
                "name": "normalize_hindi_english_text",
                "description": (
                    "Preview how Hindi, English, or Hinglish text (including ₹ currency, lakh/crore, "
                    "OTPs, dates, times, percentages, and Devanagari digits) will be normalized and chunked."
                ),
                "inputSchema": {
                    "type": "object",
                    "required": ["text"],
                    "properties": {
                        "text": {"type": "string", "description": "Input text to normalize."},
                        "language": {
                            "type": "string",
                            "enum": ["auto", "hi", "en", "hinglish"],
                            "description": "Language hint (default: auto).",
                        },
                        "max_chunk_chars": {
                            "type": "integer",
                            "description": "Maximum characters per synthesis chunk (default: 240).",
                        },
                    },
                },
            },
            {
                "name": "speak",
                "description": (
                    "Generate speech audio of Hindi, English, or Hinglish text in an enrolled speaker's "
                    "cloned voice using Chatterbox Multilingual, Maya 2 Native, VoxCPM2, or a remote GPU server."
                ),
                "inputSchema": {
                    "type": "object",
                    "required": ["voice_id", "text"],
                    "properties": {
                        "voice_id": {
                            "type": "string",
                            "description": "Enrolled voice profile ID (from enroll_voice / list_voices).",
                        },
                        "text": {
                            "type": "string",
                            "description": "Text to synthesize in Hindi (Devanagari), English, or Hinglish.",
                        },
                        "language": {
                            "type": "string",
                            "enum": ["auto", "hi", "en", "hinglish"],
                            "description": "Target speech language (default: auto-detected from text).",
                        },
                        "engine": {
                            "type": "string",
                            "enum": list(SUPPORTED_ENGINES),
                            "description": "Engine override (default: auto).",
                        },
                        "output_path": {
                            "type": "string",
                            "description": "Optional output file path (.wav or .mp3). Defaults to plugin outputs folder.",
                        },
                        "output_format": {
                            "type": "string",
                            "enum": ["wav", "mp3", "flac", "ogg"],
                            "description": "Output audio format (default: wav).",
                        },
                        "normalize": {
                            "type": "boolean",
                            "description": "Normalize Indian currency, numbers, dates, and OTPs before synthesis (default: true).",
                        },
                        "exaggeration": {
                            "type": "number",
                            "description": "Emotion intensity 0.0–1.0 (used by Chatterbox, default: 0.5).",
                        },
                        "cfg_weight": {
                            "type": "number",
                            "description": "Guidance adherence 0.0–1.0 (default: 0.5; lower = slower, steadier pacing).",
                        },
                        "style_prompt": {
                            "type": "string",
                            "description": "Optional natural-language style hint for VoxCPM2 (e.g., 'calm, warm tone').",
                        },
                        "seed": {
                            "type": "integer",
                            "description": "Optional random seed for reproducible output.",
                        },
                    },
                },
            },
            {
                "name": "prepare_lora_dataset",
                "description": (
                    "Prepare a clean 5–15 minute voice dataset for near-exact (~98%) LoRA fine-tuning on "
                    "VoxCPM2 or Chatterbox Multilingual. Automatically splits long recordings by silence, "
                    "audits quality, and generates training manifests and launch scripts."
                ),
                "inputSchema": {
                    "type": "object",
                    "required": ["voice_id", "input_paths"],
                    "properties": {
                        "voice_id": {"type": "string", "description": "Target voice ID."},
                        "input_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of audio files or directories containing the speaker's clean recordings.",
                        },
                        "target_engine": {
                            "type": "string",
                            "enum": ["voxcpm2", "chatterbox"],
                            "description": "Model family to prepare LoRA manifests for (default: voxcpm2).",
                        },
                        "language": {
                            "type": "string",
                            "enum": ["auto", "hi", "en", "hinglish"],
                            "description": "Language of the recordings (default: auto).",
                        },
                        "auto_transcribe": {
                            "type": "boolean",
                            "description": "Auto-transcribe clips using faster-whisper if installed (default: true).",
                        },
                    },
                },
            },
            {
                "name": "attach_lora_checkpoint",
                "description": "Attach a fine-tuned LoRA checkpoint directory to an existing voice profile for exact-match synthesis.",
                "inputSchema": {
                    "type": "object",
                    "required": ["voice_id", "engine", "checkpoint_path"],
                    "properties": {
                        "voice_id": {"type": "string", "description": "Voice profile ID."},
                        "engine": {
                            "type": "string",
                            "enum": ["voxcpm2", "chatterbox"],
                            "description": "Engine that this LoRA adapter was trained for.",
                        },
                        "checkpoint_path": {
                            "type": "string",
                            "description": "Path to the trained LoRA checkpoint directory.",
                        },
                    },
                },
            },
        ]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        if name == "check_environment":
            cfg = SwarConfig.load(self.data_dir)
            hw = detect_hardware()
            engines = detect_installed_engines(cfg)
            rec = recommend_engine(
                hardware=hw,
                engines=engines,
                config=cfg,
                language=str(args.get("language", "auto")),
            )
            store = VoiceStore(self.data_dir)
            return {
                "version": __version__,
                "plugin_root": str(get_plugin_root()),
                "data_dir": str(self.data_dir),
                "hardware": hw,
                "engines": engines,
                "active_config": cfg.to_safe_dict(),
                "enrolled_voices_count": len(store.list_voices()),
                "recommendation": rec,
            }

        if name == "configure_backend":
            cfg = SwarConfig.load(self.data_dir)
            if "engine" in args and args["engine"]:
                if args["engine"] not in SUPPORTED_ENGINES:
                    raise ValueError(f"Unsupported engine: {args['engine']}")
                cfg.default_engine = str(args["engine"])
            if "device" in args and args["device"]:
                cfg.device = str(args["device"])
            if "remote_url" in args and args["remote_url"] is not None:
                cfg.remote_url = str(args["remote_url"]).strip()
            if "remote_token" in args and args["remote_token"] is not None:
                cfg.remote_token = str(args["remote_token"]).strip()
            if "remote_engine" in args and args["remote_engine"]:
                cfg.remote_engine = str(args["remote_engine"])
            if "default_language" in args and args["default_language"]:
                cfg.default_language = str(args["default_language"])
            if "output_format" in args and args["output_format"]:
                cfg.output_format = str(args["output_format"])
            saved = cfg.save(self.data_dir)
            return {"status": "saved", "config_path": str(saved), "config": cfg.to_safe_dict()}

        if name == "analyze_reference_audio":
            import tempfile

            src = Path(str(args["audio_path"])).expanduser().resolve()
            if not src.exists():
                raise FileNotFoundError(f"Audio file not found: {src}")
            if src.suffix.lower() == ".wav":
                report = analyze_audio_quality(src)
                return report.to_dict()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_wav = Path(tmp.name)
            try:
                convert_and_clean_reference(src, tmp_wav, target_sr=24000, trim=False, normalize=False)
                report = analyze_audio_quality(tmp_wav)
                out = report.to_dict()
                out["path"] = str(src)
                return out
            finally:
                tmp_wav.unlink(missing_ok=True)

        if name == "enroll_voice":
            store = VoiceStore(self.data_dir)
            profile, clip = store.enroll_voice(
                voice_id=str(args["voice_id"]),
                audio_path=Path(str(args["audio_path"])),
                language=str(args["language"]),
                transcript=str(args.get("transcript", "")),
                display_name=str(args.get("display_name", "")),
                consent_confirmed=bool(args.get("consent_confirmed", True)),
                preferred_engine=str(args.get("preferred_engine", "auto")),
                style_notes=str(args.get("style_notes", "")),
                auto_transcribe=True,
            )
            return {
                "status": "enrolled",
                "voice_id": profile.voice_id,
                "enrolled_language": clip.language,
                "clip_duration_sec": clip.duration_sec,
                "transcript_present": bool(clip.transcript.strip()),
                "quality": clip.quality,
                "profile": profile.to_dict(),
            }

        if name == "list_voices":
            store = VoiceStore(self.data_dir)
            voices = [v.to_dict() for v in store.list_voices()]
            return {"count": len(voices), "voices": voices}

        if name == "delete_voice":
            store = VoiceStore(self.data_dir)
            deleted = store.delete_voice(str(args["voice_id"]))
            return {"voice_id": str(args["voice_id"]), "deleted": deleted}

        if name == "normalize_hindi_english_text":
            res = normalize_text(
                text=str(args["text"]),
                language=str(args.get("language", "auto")),
                max_chunk_chars=int(args.get("max_chunk_chars", 240)),
            )
            return {
                "original_text": res.original_text,
                "normalized_text": res.normalized_text,
                "detected_language": res.detected_language,
                "target_language": res.target_language,
                "chunks": res.chunks,
            }

        if name == "speak":
            cfg = SwarConfig.load(self.data_dir)
            synth = VoiceSynthesizer(config=cfg, data_dir=self.data_dir)
            out_path = Path(str(args["output_path"])) if args.get("output_path") else None
            result = synth.synthesize(
                text=str(args["text"]),
                voice_id=str(args["voice_id"]),
                language=str(args.get("language", cfg.default_language or "auto")),
                engine=str(args.get("engine", "auto")),
                output_path=out_path,
                output_format=str(args["output_format"]) if args.get("output_format") else None,
                normalize=args.get("normalize"),
                exaggeration=float(args.get("exaggeration", 0.5)),
                cfg_weight=float(args.get("cfg_weight", 0.5)),
                style_prompt=str(args.get("style_prompt", "")),
                seed=int(args["seed"]) if args.get("seed") is not None else None,
                custom_engine=self.custom_engine,
            )
            return {
                "status": "ok",
                "audio_path": str(result.audio_path),
                "sample_rate": result.sample_rate,
                "duration_sec": result.duration_sec,
                "engine": result.engine_name,
                "language": result.language,
                "metadata": result.metadata,
            }

        if name == "prepare_lora_dataset":
            paths = [Path(p) for p in args["input_paths"]]
            return prepare_lora_dataset(
                voice_id=str(args["voice_id"]),
                input_paths=paths,
                target_engine=str(args.get("target_engine", "voxcpm2")),
                language=str(args.get("language", "auto")),
                auto_transcribe=bool(args.get("auto_transcribe", True)),
                data_dir=self.data_dir,
            )

        if name == "attach_lora_checkpoint":
            store = VoiceStore(self.data_dir)
            profile = store.attach_lora(
                voice_id=str(args["voice_id"]),
                engine=str(args["engine"]),
                checkpoint_path=Path(str(args["checkpoint_path"])),
            )
            return {"status": "attached", "profile": profile.to_dict()}

        raise KeyError(f"Unknown tool: {name}")

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single MCP JSON-RPC 2.0 request/notification."""
        method = request.get("method", "")
        req_id = request.get("id")
        params = request.get("params") or {}

        # Notifications (no id) require no response
        if req_id is None and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                client_proto = params.get("protocolVersion") or PROTOCOL_VERSION
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": client_proto,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {
                            "name": "swar-clone",
                            "version": __version__,
                        },
                    },
                }

            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}

            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": self.list_tools()},
                }

            if method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                try:
                    payload = self.call_tool(tool_name, tool_args)
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(payload, indent=2, ensure_ascii=False),
                                }
                            ],
                            "isError": False,
                        },
                    }
                except Exception as exc:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        {"error": str(exc), "tool": tool_name},
                                        indent=2,
                                        ensure_ascii=False,
                                    ),
                                }
                            ],
                            "isError": True,
                        },
                    }

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            sys.stderr.write(f"[swar-clone-mcp] Internal error: {exc}\n{traceback.format_exc()}\n")
            sys.stderr.flush()
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }


def serve_stdio(data_dir: Path | None = None) -> None:
    """Run the MCP server loop over stdin/stdout using newline-delimited JSON-RPC."""
    registry = MCPToolRegistry(data_dir=data_dir)
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        line = stdin.readline()
        if not line:
            break
        raw = line.strip()
        if not raw:
            continue

        # Support optional LSP-style Content-Length framing as well as newline JSON-RPC
        if raw.lower().startswith(b"content-length:"):
            try:
                length = int(raw.split(b":", 1)[1].strip())
            except ValueError:
                continue
            # Consume remaining headers until blank line
            while True:
                hdr = stdin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stdin.read(length)
            try:
                req = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                continue
            resp = registry.handle_jsonrpc(req)
            if resp is not None:
                encoded = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                stdout.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded)
                stdout.flush()
            continue

        try:
            req = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            stdout.write((json.dumps(err) + "\n").encode("utf-8"))
            stdout.flush()
            continue

        resp = registry.handle_jsonrpc(req)
        if resp is not None:
            stdout.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
            stdout.flush()


def main() -> None:
    serve_stdio()


if __name__ == "__main__":
    main()
