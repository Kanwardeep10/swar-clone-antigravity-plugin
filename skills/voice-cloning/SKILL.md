---
name: voice-cloning
description: >-
  Clone the user's own voice and generate high-fidelity Hindi, English, and
  Hinglish speech audio using open-source models (Chatterbox Multilingual V3,
  Maya 2 Native, VoxCPM2) locally or on a remote GPU server. Use when the user
  wants to set up voice cloning, enroll voice samples, convert Hindi/English
  text into their cloned voice, normalize Indian numbers/currency for TTS, or
  prepare a LoRA fine-tuning dataset for a near-exact voice match.
---

# Swar Clone — Hindi & English Voice Cloning Skill

Use the `swar-clone` MCP tools (`check_environment`, `configure_backend`,
`analyze_reference_audio`, `enroll_voice`, `list_voices`, `normalize_hindi_english_text`,
`speak`, `prepare_lora_dataset`, `attach_lora_checkpoint`) to run the full
voice-cloning lifecycle.

## 1. Check Hardware & Backend First

Call `check_environment` (pass `language="hi"`, `"en"`, or `"hinglish"`).

- **Local NVIDIA GPU (>=12 GB VRAM, Linux CUDA 12.8):** Install `maya2` for the
  strongest Hindi + Indian English + Hinglish naturalness, or `voxcpm2` for
  48 kHz audio + LoRA fine-tuning.
- **Local NVIDIA GPU (6–10 GB) / Apple Silicon Mac (MPS) / CPU:** Install
  `chatterbox` (MIT license, 0.5B parameters + dedicated Hindi checkpoint).
- **No GPU / Laptop CPU / Remote Antigravity Session:** Use **Remote GPU mode**
  with [notebooks/colab_gpu_server.ipynb](../../notebooks/colab_gpu_server.ipynb)
  (Google Colab T4/L4 or RunPod) and call `configure_backend(engine="remote", remote_url="...", remote_token="...")`.

To install a local engine into the plugin's isolated virtual environment:

```bash
python3 "${PLUGIN_ROOT}/scripts/install_engine.py" --engine chatterbox --with-asr
# or --engine voxcpm2 | --engine maya2
```

For full engine tuning knobs and tradeoffs, read
[references/engine-comparison.md](./references/engine-comparison.md).

## 2. Enroll the Speaker's Voice (Bilingual Recommended)

1. Audit the user's recording first with `analyze_reference_audio`. Ideal clip:
   **6–15 seconds**, quiet room, no music/echo, single speaker, natural pace.
2. Call `enroll_voice` with `voice_id` (e.g., `"my_voice"`), `audio_path`,
   `language="hi"` (or `"en"`), and the exact `transcript` when available.
   - Supplying an **exact transcript** dramatically improves similarity on
     **Maya 2 Native** (`icl_spk` mode) and **VoxCPM2** (Ultimate Hi-Fi mode).
3. For the best bilingual Hindi + English quality, call `enroll_voice` a second
   time with the **same `voice_id`** and the other language (`"en"` / `"hi"`).
   Swar Clone automatically selects the matching language clip at synthesis time.

## 3. Generate Speech (`speak`)

1. If the script contains `₹`, `Rs.`, lakhs/crores, dates, times, or OTPs, you
   can preview the spoken expansion using `normalize_hindi_english_text`.
2. Call `speak`:
   - `voice_id`: enrolled speaker ID
   - `text`: Hindi (Devanagari), English, or Hinglish text
   - `language`: `"auto"` (or explicit `"hi"`, `"en"`, `"hinglish"`)
   - `normalize`: `true` (default)
   - `exaggeration` (0.3–0.7) & `cfg_weight` (0.3–0.6) for Chatterbox tuning
   - `style_prompt` (e.g., `"warm, conversational tone"`) for VoxCPM2
3. Report the generated audio path, duration, sample rate, engine used, and
   whether Hindi or English reference audio was routed.

## 4. Upgrade from Zero-Shot (~90%) to Near-Exact Match (~98%) with LoRA

When the user wants their voice clone to match their exact accent, pacing, and
micro-inflections:

1. Ask them to record **5–15 minutes** of clean speech (half Hindi, half English)
   in a quiet room. Read [references/lora-finetuning.md](./references/lora-finetuning.md)
   for recording scripts and tips.
2. Call `prepare_lora_dataset(voice_id="my_voice", input_paths=[...], target_engine="voxcpm2")`.
   This splits long recordings by silence into clean 3–15s clips, filters bad
   segments, auto-transcribes (when `faster-whisper` is installed), and outputs
   the training manifest, YAML config, and launch script.
3. Once trained on a local or Colab GPU, call
   `attach_lora_checkpoint(voice_id="my_voice", engine="voxcpm2", checkpoint_path="...")`.
   Subsequent `speak` calls automatically load the LoRA weights.

## 5. Zero-Click Headless Google Colab CLI Mode (Google AI Pro / Colab Pro)

If the user has official `google-colab-cli` (`command -v colab`) authenticated
locally on macOS, Linux, or Windows WSL2 and wants **zero browser clicks**
(`colab new` → synthesize → download → `colab stop`):

1. Verify with `python3 "${PLUGIN_ROOT}/scripts/colab_cli_voiceover.py" check`.
2. Run a one-shot generation using either their enrolled Studio voice or a local reference WAV:
   ```bash
   python3 "${PLUGIN_ROOT}/scripts/colab_cli_voiceover.py" speak \
     --studio-voice "My Voice v2" \
     --language en \
     --text "Your script here..." \
     --out voiceover.wav
   ```
   - Defaults to `--gpu T4` (boots in ~4s, ~1.1 CCU/hr, avoids CLI 30s timeout on paid GPUs).
   - Always tears down the Colab VM in a `finally:` block (`colab stop`) unless `--keep` is explicitly passed for multi-clip batches.
   - Always confirm `colab sessions` shows zero lingering VMs after batch runs.
3. For full one-time setup steps, refer to [docs/HEADLESS_COLAB_CLI_SETUP.md](../../docs/HEADLESS_COLAB_CLI_SETUP.md).

