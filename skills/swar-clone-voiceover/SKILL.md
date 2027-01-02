---
name: swar-clone-voiceover
description: Generate Hindi, English, or Hinglish voiceovers in the user's cloned voice via Swar Clone Studio + Google Colab GPU, upload the finished WAV/MP3 to Google Drive, and automatically disconnect the Colab GPU runtime to save Compute Units. Use whenever the user asks to create a voiceover, narrate a script, or speak text in their own voice.
---

# Swar Clone Auto-Voiceover Workflow (Zero Cost)

Generate 48 kHz cloned voiceovers in the user's enrolled voice via **Swar Clone Studio** (`https://swar-clone-studio-690968536957.asia-south1.run.app`) and their Google Colab GPU, upload the finished WAV/MP3 to Google Drive (when requested or in remote chats), and automatically shut down Colab to save Compute Units.

## Mode Selection (Automatic)

1. **Check for local `google-colab-cli` first (Antigravity Desktop / CLI on macOS, Linux, or Windows — native PowerShell or WSL2):**
   - Check if `colab` is on `PATH` (`command -v colab` on macOS/Linux/WSL2, or `Get-Command colab` on Windows PowerShell).
   - If `colab` IS available and authenticated (`colab usage` succeeds), prefer **Zero-Click Headless Colab Mode**:
     - **macOS / Linux / WSL2:**
       ```bash
       python3 "${PLUGIN_ROOT:-.}/scripts/colab_cli_voiceover.py" speak \
         --studio-voice "My Voice v2" \
         --language auto \
         --text "..." \
         --out voiceover.wav
       ```
     - **Windows PowerShell (native):**
       ```powershell
       python "$env:USERPROFILE\.gemini\config\plugins\swar-clone\scripts\colab_cli_voiceover.py" speak `
         --studio-voice "My Voice v2" `
         --language auto `
         --text "..." `
         --out voiceover.wav
       ```
     This automatically runs `colab new -s swar_vo --gpu T4` → loads `VoxCPM2` (with `--timeout 600` on `colab exec` so cold starts never hit the 30s default timeout) → generates & downloads the WAV/MP3 → guarantees `colab stop -s swar_vo` in `finally:` with **zero browser clicks**. For multi-clip batches, pass `--keep` on earlier clips, `--reuse-session` on subsequent clips, and omit `--keep` on the final clip (then verify `colab sessions` is empty).
   - For first-time local setup instructions, read [docs/HEADLESS_COLAB_CLI_SETUP.md](../../docs/HEADLESS_COLAB_CLI_SETUP.md).
2. **Otherwise (Remote Web / Mobile Antigravity chat without local `colab` CLI):** Follow Steps 1–4 below using the Studio Relay API.

## 1. Check API Key Credential (Remote Mode)

Check whether `SWAR_STUDIO_RAW_KEY` is present in the environment (`test -n "${SWAR_STUDIO_RAW_KEY:-}"` — never print or echo its value!).

- If `SWAR_STUDIO_RAW_KEY` is **missing**, emit the following credential card on its own line (note: `raw_secret` is required because proxy-swapped `http_secret` is not rewritten for `*.run.app` hosts) and ask the user to paste their Personal Agent API Key (generated in Studio → **Connect GPU & Plugin** → **Generate Key**):

```xml
<credential-card kind="raw_secret" label="Swar Clone Studio API Key" env-var="SWAR_STUDIO_RAW_KEY" reason="Control your Swar Clone Studio voiceover queue and auto-disconnect Colab GPU"></credential-card>
```

Then stop and wait for the user to save it.

## 2. Check Live Colab GPU & Enrolled Voices (Remote Mode)

Call `GET https://swar-clone-studio-690968536957.asia-south1.run.app/api/agent/status` with header `X-Studio-Api-Key: $SWAR_STUDIO_RAW_KEY` (or run `python3 "${PLUGIN_ROOT:-.}/scripts/agent_voiceover.py" status`).

- If `connected` is `false`:
  - Tell the user their Colab GPU worker is currently offline and give them the 1-click Colab notebook link:
    `https://colab.research.google.com/github/Kanwardeep10/swar-clone-antigravity-plugin/blob/main/notebooks/colab_gpu_server.ipynb`
  - Remind them to confirm **T4 GPU** (or **L4 GPU** on AI Pro), ensure `SWAR_STUDIO_API_KEY` is enabled in Colab Secrets (🔑), and click **Runtime → Run all**, then let you know once Cell 3 says **LIVE**.

## 3. Generate Voiceover(s) & Auto-Disconnect Colab (Remote Mode)

Use `POST /api/agent/voiceover` with `X-Studio-Api-Key: $SWAR_STUDIO_RAW_KEY` (or `python3 "${PLUGIN_ROOT:-.}/scripts/agent_voiceover.py" speak`):
- JSON body:
  - `text` (string, max 4,000 chars per call; split longer scripts into multiple calls)
  - `language`: `"auto"` | `"hi"` | `"en"` | `"hinglish"`
  - `voiceName`: optional voice profile display name (e.g. `"My Voice v2"`) or `profileId`
  - `engine`: `"auto"` | `"voxcpm2"` | `"chatterbox"` | `"maya2"`
  - `exaggeration`: `0.5` (0..1)
  - `cfgWeight`: `0.55` (0..1; raise to `0.60–0.75` for tighter voice match)
  - `stylePrompt`: optional style note
  - `disconnectAfter`: set `true` on the **final** clip in a batch so Colab automatically calls `google.colab.runtime.unassign()` immediately after uploading the WAV!

Poll `GET /api/agent/jobs/<jobId>` every 1.5–2 seconds until `status == "completed"`, then download the raw binary WAV from `GET /api/agent/jobs/<jobId>/audio` to a local `.wav` file (convert to `.mp3` with `ffmpeg` if requested).

## 4. Save Finished Audio to Google Drive

If the `gdrive` plugin is connected and the user wants the file in Drive (default for remote chats):
1. Check `gdrive readonly search --name-contains "Swar Clone Voiceovers" --type folder` (create folder with `gdrive mutate mkdir "Swar Clone Voiceovers"` only if absent).
2. Upload the finished `.wav` or `.mp3` with `gdrive mutate upload <local_file> --parent <FOLDER_ID>`.
3. Fetch the shareable web URL with `gdrive readonly url <FILE_ID>`, share it with the user, and bookmark it as a `UserFacing: true` `.url.json` artifact.
