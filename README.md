# Swar Clone — Hindi & English Voice Cloning Plugin for Google Antigravity

A free, open-source, self-hosted alternative to ElevenLabs and Fish Audio built natively as a **Google Antigravity Plugin** (MCP Server + Skill + Rules + Remote GPU Server + LoRA Fine-Tuning Helper) tailored for **Hindi, English, and Hinglish**.

---

## Features

- **Zero-crash Antigravity Plugin install**: The bundled stdio MCP server runs on pure Python standard library via a cross-platform Node launcher (`scripts/launch_mcp.mjs`) — works out of the box on macOS, Linux, and Windows.
- **Hybrid Local + Remote GPU Architecture**:
  - **Local mode**: Run completely offline on your NVIDIA GPU, Apple Silicon Mac (MPS), AMD ROCm, or CPU.
  - **Remote GPU mode**: Point the plugin at a free/cheap Google Colab (T4/L4) or RunPod GPU using the bundled `notebooks/colab_gpu_server.ipynb` — or plug `https://<your-gpu-url>/mcp` directly into **Antigravity Web / Mobile / Remote Agents** via Streamable HTTP MCP!
- **Multi-Engine Support** (all commercially permissive MIT / Apache 2.0):
  - **Chatterbox Multilingual V3** + dedicated Hindi checkpoint (`ResembleAI/Chatterbox-Multilingual-hi`, MIT) — lightest setup, works on CUDA, MPS, ROCm, and CPU.
  - **Maya 2 Native** (`maya-research/maya2-native`, Apache 2.0) — built specifically for Indian languages + Indian English + Hinglish (Linux + 12 GB+ NVIDIA CUDA 12.8).
  - **VoxCPM2** (`openbmb/VoxCPM2`, Apache 2.0) — 48 kHz studio output, style control, and official **LoRA fine-tuning** (~98% full fine-tune speaker match).
- **Bilingual Voice Profiles**: Enroll both a **Hindi** clip and an **English** clip under the same `voice_id`; Swar Clone automatically routes Hindi/Hinglish text to your Hindi reference clip and English text to your English clip.
- **Hindi / English / Hinglish Text Normalizer**: Expands Indian currency (`₹1,49,500`, `Rs. 500`), exact irregular Hindi numbers (`0–99`), lakhs/crores, Devanagari digits (`१२३४`), OTPs, dates, times, percentages, and splits long paragraphs along English punctuation and Hindi purna viram (`।`).
- **Exact-Match LoRA Helper**: Automatically segments 5–15 minutes of raw recordings into clean 3–15s utterances, audits audio quality, auto-transcribes (with `faster-whisper`), and generates ready-to-run VoxCPM2 / Chatterbox LoRA manifests and scripts.

---

## Quick Install in Google Antigravity

### Option A: Install from GitHub or Local Clone (Antigravity App / CLI)

```bash
git clone https://github.com/Kanwardeep10/swar-clone-antigravity-plugin.git
agy plugin validate ./swar-clone-antigravity-plugin --strict
agy plugin install ./swar-clone-antigravity-plugin
```

Or inside an active Antigravity session:

```text
/plugin install /path/to/swar-clone-antigravity-plugin
```

### Option B: Install a Local TTS Engine (Isolated `.venv`)

Pick the engine that matches your hardware (installed cleanly inside `~/.swar-clone/.venv`):

```bash
# Mac (Apple Silicon), Windows, Linux, or CPU — easiest & lightest (MIT)
python3 scripts/install_engine.py --engine chatterbox --with-asr

# NVIDIA GPU (8 GB+ VRAM) — 48 kHz studio output + LoRA fine-tuning (Apache 2.0)
python3 scripts/install_engine.py --engine voxcpm2 --with-asr

# Linux NVIDIA GPU (12 GB+ VRAM, CUDA 12.8) — best Hindi & Indian English (Apache 2.0)
python3 scripts/install_engine.py --engine maya2 --with-asr
```

### Option C: No Local GPU? Use Google Colab / RunPod in 2 Minutes

1. Open [`notebooks/colab_gpu_server.ipynb`](./notebooks/colab_gpu_server.ipynb) in Google Colab (select **Runtime -> Change runtime type -> T4 GPU**).
2. Run all cells — it prints your temporary HTTPS URL, `/mcp` endpoint, and a random Bearer token.
3. In Antigravity chat, say:
   > *"Configure swar-clone to use remote backend URL `https://...trycloudflare.com` with token `...`"*
4. **Using Antigravity Web/Mobile?** Add `https://...trycloudflare.com/mcp` directly under **Plugins -> MCP Servers -> + Custom** with `Authorization: Bearer <token>`.

---

## Example Prompts in Antigravity

Once installed, just talk naturally to Antigravity:

- *"Check my hardware and tell me which voice-cloning engine to install."*
- *"Audit `./voice_hindi.wav` and enroll it as my voice (`my_voice`) in Hindi with transcript: `नमस्ते, आज हम एक नया वीडियो बना रहे हैं।`"*
- *"Also enroll `./voice_english.wav` under `my_voice` in English."*
- *"Generate Hindi audio in `my_voice`: `नमस्ते दोस्तों! आज का प्लान सिर्फ ₹1,499 का है और आपका OTP 482910 है।`"*
- *"Prepare a VoxCPM2 LoRA fine-tuning dataset from `./recordings/` so my cloned voice is almost an exact match."*

---

## Bundled MCP Tools

| Tool | Purpose |
|---|---|
| `check_environment` | Inspects GPU/VRAM/MPS/CPU, ffmpeg, installed engines, and active config |
| `configure_backend` | Switches between `auto`, `chatterbox`, `maya2`, `voxcpm2`, and `remote` GPU |
| `analyze_reference_audio` | Audits duration, loudness (dBFS), clipping, and silence before enrollment |
| `enroll_voice` | Cleans, trims, normalizes, and enrolls a Hindi (`hi`) or English (`en`) voice clip |
| `list_voices` / `delete_voice` | Manages enrolled speaker profiles |
| `normalize_hindi_english_text` | Previews Indian currency, number, date, time, and OTP expansion + chunking |
| `speak` | Generates WAV/MP3 speech in Hindi, English, or Hinglish using your cloned voice |
| `prepare_lora_dataset` | Splits long recordings into LoRA-ready utterances, manifests, and training scripts |
| `attach_lora_checkpoint` | Links a fine-tuned LoRA checkpoint to a voice profile for ~98% speaker match |

---

## Direct CLI Usage

```bash
python3 scripts/swar_cli.py doctor
python3 scripts/swar_cli.py enroll --voice my_voice --audio ./hindi.wav --lang hi --transcript "..."
python3 scripts/swar_cli.py enroll --voice my_voice --audio ./english.wav --lang en --transcript "..."
python3 scripts/swar_cli.py speak --voice my_voice --text "नमस्ते! यह ₹2,500 का ऑर्डर है।" -o out.wav
```

---

## Responsible Use & Licensing

- **Consent**: Only enroll your own voice or voices for which you have explicit permission from the speaker.
- **Code License**: Apache-2.0.
- **Engine Weights**: Chatterbox Multilingual (`MIT`), Maya 2 Native (`Apache-2.0`), VoxCPM2 (`Apache-2.0`). Always verify the model card terms of the specific weights you download.
