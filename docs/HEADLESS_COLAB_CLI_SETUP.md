# Zero-Click Headless Google Colab Voiceovers (Google AI Pro — $0 Extra)

Use Google's official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) with **Antigravity Desktop / CLI** on macOS, Linux, or Windows (native PowerShell or WSL2) so Antigravity can **automatically start a Colab GPU, generate your cloned voiceover, download the 48 kHz WAV/MP3, and immediately shut down the GPU** using your existing **200 CCU/month Google AI Pro** quota — with **zero browser tabs and zero clicks**.

---

## Step 1 — Prerequisites

- **macOS** (Terminal) or **Linux** (Terminal)
- **Windows (Native PowerShell — Recommended):**
  Install Python 3.12 (and optionally FFmpeg for `.mp3` export):
  ```powershell
  winget install -e --id Python.Python.3.12
  winget install -e --id Gyan.FFmpeg
  ```
  Open a fresh PowerShell window so `python` and `ffmpeg` are on `PATH`.
  *(Alternatively, you can also run everything inside WSL2 Ubuntu via `wsl --install -d Ubuntu`.)*
- **Antigravity Desktop or CLI (`agy`)** installed on your computer.

---

## Step 2 — Install `google-colab-cli` & the Swar Clone Plugin

### macOS / Linux / WSL2 (1-Command Setup)

```bash
git clone https://github.com/Kanwardeep10/swar-clone-antigravity-plugin.git
cd swar-clone-antigravity-plugin
bash scripts/setup_colab_cli.sh
```

This installs:
1. `uv` (if not already installed)
2. Official `google-colab-cli` **with `keyrings.alt`** (prevents re-login prompts on Linux/WSL2)
3. The **Swar Clone** Antigravity plugin (`agy plugin install`)

*(Prefer plain `pip` instead of `uv`? Run `pip install google-colab-cli keyrings.alt`.)*

### Windows (Native PowerShell)

```powershell
pip install --upgrade google-colab-cli keyrings.alt
git clone https://github.com/Kanwardeep10/swar-clone-antigravity-plugin.git "$env:USERPROFILE\.gemini\config\plugins\swar-clone"
```

After installing Python, `ffmpeg`, and `google-colab-cli`, **restart Antigravity once** so it picks up the updated Windows `PATH`.

---

## Step 3 — One-Time Google AI Pro Login

Run:

```bash
colab usage
```

1. Copy/open the Google OAuth URL printed in your terminal.
2. Sign in with the Google Account that holds your **Google AI Pro (200 CCU/mo)** subscription.
3. **Important:** Keep **all permission checkboxes checked** on Google's consent screen (unchecking scopes triggers a known `google-colab-cli` refresh bug).
4. Once complete, `colab usage` prints your live Compute Unit balance (e.g., `200.00 compute units`).

> **Alternative (ADC login if you already use `gcloud`):**
> ```bash
> gcloud auth application-default login \
>   --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
> colab --auth=adc usage
> ```
> Then pass `--auth adc` to `colab_cli_voiceover.py`.

---

## Step 4 — Link Your Enrolled Studio Voices (`My Voice v2`, `My Voice`, etc.)

Save your Personal Agent API Key (`swar_live_...`, from Swar Clone Studio → **Connect GPU & Plugin** → **Generate Key**) once to `~/.swar-clone/studio.env` (`chmod 600`):

```bash
python3 scripts/colab_cli_voiceover.py save-key
```

Verify everything is green:

```bash
python3 scripts/colab_cli_voiceover.py check
```

---

## Step 5 — Test Zero-Click Voiceover Generation!

Run one command — **no browser needed**:

```bash
python3 scripts/colab_cli_voiceover.py speak \
  --studio-voice "My Voice v2" \
  --language en \
  --text "Hello! This voiceover booted a Google Colab GPU, cloned my voice at 48 kilohertz, downloaded the file, and shut down Colab automatically." \
  --out ./test_voiceover.wav
```

What happens automatically:
1. `colab new -s swar_vo --gpu T4` (~4 seconds)
2. Loads `VoxCPM2` in low-RAM `bfloat16` mode (~30–45 seconds)
3. Synthesizes your script in **`My Voice v2`** and downloads `./test_voiceover.wav` (or `.mp3` if you pass `--out ./test_voiceover.mp3` with `ffmpeg` installed)
4. Runs `colab stop -s swar_vo` inside a `finally:` block — **guaranteed GPU teardown even on errors or `Ctrl+C`** so zero Compute Units are wasted!

### Generating Multiple Clips in One Batch (Saves Cold-Start Time)
Pass `--keep` on earlier clips, `--reuse-session` on middle clips, and omit `--keep` on the last clip (or run `python3 scripts/colab_cli_voiceover.py stop`):

```bash
python3 scripts/colab_cli_voiceover.py speak --studio-voice "My Voice v2" --text "Clip 1..." --out clip1.wav --keep
python3 scripts/colab_cli_voiceover.py speak --studio-voice "My Voice v2" --text "Clip 2..." --out clip2.wav --reuse-session
# Clip 2 automatically stops Colab when done!
```

### Standalone Mode (No Studio Needed — Local WAV Reference Clip)

```bash
python3 scripts/colab_cli_voiceover.py speak \
  --ref-audio ./my_clean_10s_clip.wav \
  --ref-text "Exact transcript of what I said in my clip." \
  --language hi \
  --text "नमस्ते दोस्तों! आज का खास ऑफर सिर्फ ₹1,499 का है।" \
  --out ./hindi_voiceover.wav
```

---

## Troubleshooting Tips
- **Stick with `--gpu T4` (default):** Standard T4 provisions via CLI in ~4 seconds and burns only ~1.1 CCU/hr (~180 hrs/month on AI Pro). Paid GPUs (`L4`/`A100`) occasionally hit Google's 30s assign timeout in `google-colab-cli` and can leave orphan sessions — if you ever test `--gpu L4`, always run `colab sessions` afterward to confirm zero active VMs.
- **Check no GPU is left running anytime:**
  ```bash
  colab sessions
  python3 scripts/colab_cli_voiceover.py stop
  ```
- **Inside Antigravity Desktop / CLI:** Just open Antigravity Desktop (on the same macOS/Linux/Windows machine) and say *"Generate a Hindi/English voiceover for this script in My Voice v2 and save it as `intro.wav`"* — Antigravity automatically detects `colab` on `PATH` and runs the entire zero-click pipeline for you!
