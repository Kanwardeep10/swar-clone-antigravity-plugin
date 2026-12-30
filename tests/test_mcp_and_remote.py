"""End-to-end tests for the MCP stdio server (via Node launcher), Remote GPU server, and Plugin manifest."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

from swar_clone.audio_utils import read_wav_mono_float, write_wav_mono_float
from swar_clone.config import SwarConfig
from swar_clone.engines.base import SynthesisRequest, TTSEngine
from swar_clone.engines.remote_engine import RemoteGPUEngine
from swar_clone.synthesizer import VoiceSynthesizer
from swar_clone.voice_store import VoiceStore

PLUGIN_ROOT = Path(__file__).resolve().parents[1]


class MockTTSEngine(TTSEngine):
    """Deterministic synthetic TTS engine for offline end-to-end tests."""

    name = "mock"

    def is_available(self) -> bool:
        return True

    def synthesize_chunk(self, req: SynthesisRequest, out_wav: Path) -> tuple[Path, int]:
        sr = 24000
        dur = max(0.3, min(1.5, len(req.text) * 0.02))
        freq = 300.0 if req.language == "hi" else 440.0
        samples = [0.25 * math.sin(2.0 * math.pi * freq * (i / sr)) for i in range(int(dur * sr))]
        write_wav_mono_float(out_wav, samples, sr)
        return out_wav, sr


def _make_ref_wav(path: Path, dur: float = 5.0) -> Path:
    sr = 24000
    samples = [0.25 * math.sin(2.0 * math.pi * 220.0 * (i / sr)) for i in range(int(dur * sr))]
    return write_wav_mono_float(path, samples, sr)


def test_mcp_server_end_to_end_via_node_launcher(tmp_path: Path) -> None:
    """Launch `node scripts/launch_mcp.mjs` exactly as Antigravity does and run MCP JSON-RPC calls."""
    data_dir = tmp_path / "plugin_data"
    ref_wav = _make_ref_wav(tmp_path / "my_hindi.wav", 6.0)

    env = os.environ.copy()
    env["PLUGIN_ROOT"] = str(PLUGIN_ROOT)
    env["PLUGIN_DATA"] = str(data_dir)

    proc = subprocess.Popen(
        ["node", str(PLUGIN_ROOT / "scripts" / "launch_mcp.mjs")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def rpc(msg: dict) -> dict:
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, f"MCP server exited early. stderr={proc.stderr.read() if proc.stderr else ''}"
        return json.loads(line)

    try:
        # 1. Initialize handshake
        init_resp = rpc(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
            }
        )
        assert init_resp["result"]["serverInfo"]["name"] == "swar-clone"

        # Notification (no response expected)
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        # 2. List tools
        tools_resp = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert {
            "check_environment",
            "configure_backend",
            "enroll_voice",
            "list_voices",
            "normalize_hindi_english_text",
            "speak",
            "prepare_lora_dataset",
        }.issubset(tool_names)

        # 3. Call check_environment
        env_resp = rpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "check_environment", "arguments": {"language": "hi"}},
            }
        )
        assert env_resp["result"]["isError"] is False
        env_payload = json.loads(env_resp["result"]["content"][0]["text"])
        assert env_payload["data_dir"] == str(data_dir.resolve())
        assert "recommendation" in env_payload

        # 4. Call enroll_voice
        enroll_resp = rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "enroll_voice",
                    "arguments": {
                        "voice_id": "kanwar",
                        "audio_path": str(ref_wav),
                        "language": "hi",
                        "transcript": "नमस्ते दोस्तों!",
                    },
                },
            }
        )
        assert enroll_resp["result"]["isError"] is False
        enroll_payload = json.loads(enroll_resp["result"]["content"][0]["text"])
        assert enroll_payload["status"] == "enrolled"
        assert enroll_payload["voice_id"] == "kanwar"

        # 5. Call normalize_hindi_english_text
        norm_resp = rpc(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "normalize_hindi_english_text",
                    "arguments": {"text": "आज का ऑफर ₹1,499 का है।", "language": "hi"},
                },
            }
        )
        assert norm_resp["result"]["isError"] is False
        norm_payload = json.loads(norm_resp["result"]["content"][0]["text"])
        assert "एक हज़ार चार सौ निन्यानबे रुपये" in norm_payload["normalized_text"]
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_synthesizer_and_remote_gpu_roundtrip(tmp_path: Path) -> None:
    """Test FastAPI remote server + RemoteGPUEngine client + Streamable HTTP /mcp + Bearer auth."""
    import uvicorn
    from swar_clone.remote_server import create_app

    server_data = tmp_path / "server_data"
    client_data = tmp_path / "client_data"
    token = "test-secret-token-123"
    mock_eng = MockTTSEngine()

    app = create_app(data_dir=server_data, api_token=token, custom_engine=mock_eng)

    # Pick an available ephemeral port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    # Wait for server startup
    cfg = SwarConfig(default_engine="remote", remote_url=base_url, remote_token=token)
    remote = RemoteGPUEngine(cfg)
    for _ in range(40):
        try:
            health = remote.check_health()
            if health.get("status") == "ok":
                break
        except Exception:
            time.sleep(0.1)
    else:
        raise AssertionError("Remote GPU server failed to start in time")

    try:
        assert health["auth_enabled"] is True

        # Enroll voice locally on client and synthesize via RemoteGPUEngine
        store = VoiceStore(data_dir=client_data)
        ref_wav = _make_ref_wav(tmp_path / "client_ref_hi.wav", 5.0)
        store.enroll_voice("kanwar", ref_wav, language="hi", transcript="नमस्ते", auto_transcribe=False)

        synth = VoiceSynthesizer(config=cfg, store=store, data_dir=client_data)
        out_wav = tmp_path / "remote_out.wav"
        result = synth.synthesize(
            text="नमस्ते, आपका बिल ₹500 है। धन्यवाद!",
            voice_id="kanwar",
            language="hi",
            engine="remote",
            output_path=out_wav,
        )
        assert result.audio_path.exists()
        assert result.engine_name == "remote"
        assert result.duration_sec > 0.3
        samples, sr = read_wav_mono_float(result.audio_path)
        assert sr == 24000
        assert len(samples) > 0

        # Verify Streamable HTTP /mcp endpoint rejects unauthorized & works with Bearer token
        import urllib.error
        import urllib.request

        mcp_req_body = json.dumps(
            {"jsonrpc": "2.0", "id": 10, "method": "tools/list"}
        ).encode("utf-8")

        unauth = urllib.request.Request(
            f"{base_url}/mcp",
            data=mcp_req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(unauth, timeout=5)
            raise AssertionError("Expected 401 for missing Bearer token")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

        auth_req = urllib.request.Request(
            f"{base_url}/mcp",
            data=mcp_req_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(auth_req, timeout=5) as resp:
            mcp_data = json.loads(resp.read().decode("utf-8"))
        assert any(t["name"] == "speak" for t in mcp_data["result"]["tools"])

        # Verify CORS preflight allows direct browser calls from Swar Clone Studio
        studio_origin = "https://swar-clone-studio-690968536957.asia-south1.run.app"
        cors_req = urllib.request.Request(
            f"{base_url}/v1/clone/speak",
            headers={
                "Origin": studio_origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
            method="OPTIONS",
        )
        with urllib.request.urlopen(cors_req, timeout=5) as cors_resp:
            assert cors_resp.status == 200
            assert cors_resp.headers.get("access-control-allow-origin") == studio_origin

        # Verify async job queue (/v1/clone/jobs -> poll -> binary /audio)
        ref_b64 = base64.b64encode(ref_wav.read_bytes()).decode("ascii")
        job_req = urllib.request.Request(
            f"{base_url}/v1/clone/jobs",
            data=json.dumps(
                {
                    "text": "Hello from async job queue!",
                    "language": "en",
                    "voice_id": "kanwar",
                    "ref_audio_b64": ref_b64,
                    "ref_text": "Hello",
                    "ref_language": "en",
                    "normalize": False,
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(job_req, timeout=5) as jresp:
            assert jresp.status == 202
            job_info = json.loads(jresp.read().decode("utf-8"))
        job_id = job_info["job_id"]

        for _ in range(40):
            poll_req = urllib.request.Request(
                f"{base_url}/v1/clone/jobs/{job_id}",
                headers={"Authorization": f"Bearer {token}"},
                method="GET",
            )
            with urllib.request.urlopen(poll_req, timeout=5) as presp:
                status_data = json.loads(presp.read().decode("utf-8"))
            if status_data["status"] == "completed":
                break
            assert status_data["status"] != "failed", status_data.get("error")
            time.sleep(0.05)
        else:
            raise AssertionError("Async clone job did not complete in time")

        audio_req = urllib.request.Request(
            f"{base_url}/v1/clone/jobs/{job_id}/audio",
            headers={"Authorization": f"Bearer {token}"},
            method="GET",
        )
        with urllib.request.urlopen(audio_req, timeout=5) as aresp:
            assert aresp.status == 200
            wav_bytes = aresp.read()
            assert wav_bytes[:4] == b"RIFF"
            assert float(aresp.headers.get("x-duration-sec", "0")) > 0.1
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_antigravity_plugin_manifest_and_structure() -> None:
    """Strict validation of Antigravity plugin manifest, MCP config, Skill, and launcher."""
    manifest = json.loads((PLUGIN_ROOT / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["$schema"] == "https://antigravity.google/schemas/v1/plugin.json"
    assert re.match(r"^[a-z0-9-]+$", manifest["name"])
    assert manifest["version"]
    assert manifest["description"]
    assert len(manifest["suggestedPrompts"]) <= 3
    logo_path = PLUGIN_ROOT / manifest["logo"]
    assert logo_path.is_file()
    assert "<svg" in logo_path.read_text(encoding="utf-8")

    # MCP config rules: ${PLUGIN_ROOT} only in args, never duplicated in env
    mcp_cfg = json.loads((PLUGIN_ROOT / "mcp_config.json").read_text(encoding="utf-8"))
    srv = mcp_cfg["mcpServers"]["voice-clone"]
    assert srv["command"] == "node"
    assert any("${PLUGIN_ROOT}" in a for a in srv["args"])
    env_block = srv.get("env", {})
    assert "PLUGIN_ROOT" not in env_block
    assert "PLUGIN_DATA" not in env_block

    # Node launcher syntax check
    check = subprocess.run(
        ["node", "--check", str(PLUGIN_ROOT / "scripts" / "launch_mcp.mjs")],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr

    # Skill frontmatter & relative links
    skill_md = (PLUGIN_ROOT / "skills" / "voice-cloning" / "SKILL.md").read_text(encoding="utf-8")
    assert skill_md.startswith("---\n")
    assert "name: voice-cloning" in skill_md
    assert "description:" in skill_md
    assert (PLUGIN_ROOT / "skills" / "voice-cloning" / "references" / "engine-comparison.md").is_file()
    assert (PLUGIN_ROOT / "skills" / "voice-cloning" / "references" / "lora-finetuning.md").is_file()
    assert (PLUGIN_ROOT / "rules" / "AGENTS.md").is_file()

    # Valid Jupyter notebook JSON
    nb = json.loads((PLUGIN_ROOT / "notebooks" / "colab_gpu_server.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4
