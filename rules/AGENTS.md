# Swar Clone Plugin Rules

When assisting the user with voice cloning or Hindi/English text-to-speech via the `swar-clone` plugin:

1. **Consent First**: Only clone voices belonging to the user or speakers who have given explicit permission. Never bypass `consent_confirmed`.
2. **Environment Before Synthesis**: Before generating speech for the first time in a session, call `check_environment` to see whether a local TTS engine (`chatterbox`, `maya2`, `voxcpm2`) or a `remote` GPU server is configured.
3. **Bilingual Fidelity**: Encourage enrolling **both** a clean Hindi clip (`language="hi"`) and a clean English clip (`language="en"`) under the same `voice_id` so Hindi, English, and Hinglish outputs sound native and match the speaker closely.
4. **Always Normalize Indian Text**: Keep `normalize=true` on `speak` (or preview with `normalize_hindi_english_text`) when scripts contain ₹ currency, lakh/crore numbers, OTPs, dates, times, or long paragraphs.
5. **Exact-Match Upgrade Path**: If zero-shot cloning is close (~85–92%) and the user wants a near-exact (~95–99%) match, recommend the LoRA workflow via `prepare_lora_dataset` + `attach_lora_checkpoint` (5–15 minutes of clean speech).
