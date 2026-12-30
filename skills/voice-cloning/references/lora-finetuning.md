# Near-Exact Voice Match: LoRA Fine-Tuning Playbook

Zero-shot cloning from a 10-second clip typically captures **85–92%** of your voice
identity. To reach **95–99% ("almost an exact match")** — capturing your exact
Hindi & Indian-English pronunciation, cadence, and vocal timbre — fine-tune a
lightweight **LoRA adapter** on 5–15 minutes of your own recordings.

## Step 1: Record Clean Bilingual Audio (5–15 Minutes)

- **Environment:** Quiet room (turn off ceiling fan/AC if audible), sit ~15–20 cm
  from the mic, avoid room echo (closets or soft furnishings help enormously).
- **Content mix:** Aim for ~50% Hindi (Devanagari sentences), ~35% English, and
  ~15% natural Hinglish conversational lines.
- **Pacing:** Speak naturally with slight pauses (~0.5–1.0s) between sentences so
  automatic silence splitting cuts clean 4–12 second clips.
- **Avoid:** Background music, laughter mid-word, heavy microphone clipping, or
  long trailing silence (>0.5s at the end of clips).

## Step 2: Prepare the Dataset via Swar Clone

Run the MCP tool `prepare_lora_dataset` (or CLI `swar-clone prepare-lora`):

```bash
swar-clone prepare-lora \
  --voice my_voice \
  --inputs ./recordings/hindi_session.wav ./recordings/english_session.wav \
  --engine voxcpm2
```

Swar Clone will:
1. Convert audio to clean mono WAV (16 kHz for VoxCPM2 AudioVAE encoder; 24 kHz for Chatterbox).
2. Split long recordings at natural pauses into 2.5–15s utterances.
3. Trim leading/trailing silence (<0.12s pad) and normalize volume to -1.5 dBFS.
4. Filter out clipped or overly silent segments.
5. Auto-transcribe with `faster-whisper` (if installed) and write:
   - `train_voxcpm2.jsonl` + `voxcpm2_lora_config.yaml` + `train_voxcpm2_lora.sh`
   - `metadata_chatterbox.csv` + `train_chatterbox_lora.sh`

## Step 3: Verify Transcripts & Train (~15–30 min on 1 GPU)

Always skim `train_voxcpm2.jsonl` to verify Devanagari spellings and English words
match what you actually said — mismatched transcripts degrade pronunciation.

- **VoxCPM2 LoRA (`r=32`)** needs ~8–12 GB VRAM (fits an RTX 3060/4070/4090 or Colab T4/L4)
  and achieves ~98% of full fine-tuning speaker similarity with tiny adapter weights.

## Step 4: Attach the LoRA Checkpoint

```bash
swar-clone attach-lora \
  --voice my_voice \
  --engine voxcpm2 \
  --checkpoint ~/.swar-clone/voices/my_voice/lora_voxcpm2
```

Once attached, every `speak` call for `my_voice` on `voxcpm2` automatically loads
your custom LoRA adapter!
