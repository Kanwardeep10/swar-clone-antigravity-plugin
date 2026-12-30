# Open-Source Voice Cloning Engines — Hindi & English Guide

| Engine | License | Best Hardware | Output | Reference Input | Strengths & Caveats |
|---|---|---|---|---|---|
| **Chatterbox Multilingual V3** + `Chatterbox-Multilingual-hi` | MIT | NVIDIA (6+ GB), AMD ROCm, Apple Silicon (MPS), CPU | 24 kHz | 5–10s clip (no transcript required) | Easiest cross-platform install; dedicated Hindi checkpoint improves Devanagari pronunciation. Tune `exaggeration` (0.4–0.6) and lower `cfg_weight` (0.3–0.5) for calmer pacing. |
| **Maya 2 Native** (`maya3`) | Apache-2.0 | Linux NVIDIA GPU (12+ GB VRAM, CUDA 12.8) | 24 kHz | 3–10s clip + **exact transcript** (`icl_spk`) | Purpose-built for Indian languages + Indian English; handles Hindi, English, and cross-lingual cloning with top-tier Indic prosody. |
| **VoxCPM2** (`voxcpm`) | Apache-2.0 | NVIDIA GPU (8+ GB VRAM) or CPU (slow) | **48 kHz** | 5–15s clip (+ transcript for Hi-Fi) or **LoRA** | Studio 48 kHz output, style control via parenthesized prompts, and official LoRA fine-tuning (~98% full fine-tune speaker match). Enroll **both** a Hindi and English clip so Hindi text uses Hindi reference audio. |
| **Remote GPU Server** (`swar-clone-server`) | Apache-2.0 | Any client + Colab T4/L4/A100 or RunPod GPU | 24/48 kHz | Uses local enrolled clips automatically | Best when running Antigravity on a laptop without a GPU, or from Antigravity Web/Mobile via `/mcp`. |

## Recommended Engine Selection Strategy

1. **Mac (Apple Silicon) or Windows laptop without NVIDIA GPU:**
   - Start with `chatterbox` locally OR spin up `notebooks/colab_gpu_server.ipynb` on a free Colab T4 GPU.
2. **PC/Linux with 8–10 GB NVIDIA GPU:**
   - Use `voxcpm2` (for 48 kHz + LoRA exact match) and `chatterbox` (for quick emotion-controlled drafts).
3. **Linux / Cloud GPU with 12–24 GB NVIDIA GPU (RTX 3090/4090, L4, A100):**
   - Use `maya2` for the most natural Hindi/Indian-English voiceovers, and `voxcpm2` + LoRA when you want maximum voice identity fidelity.
