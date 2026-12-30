/**
 * Browser Web Audio API utilities for Swar Clone:
 * - Decodes uploaded or recorded audio (WAV/MP3/M4A/WebM/OGG)
 * - Resamples to 16 kHz mono PCM WAV (capped at 15s for fast zero-shot cloning)
 * - Trims leading/trailing silence and peak-normalizes to -1.5 dBFS
 * - Computes cloning quality diagnostics (duration, dBFS, clipping, silence)
 */

const TARGET_SR = 16000;
const MAX_CLIP_SECONDS = 15.0;

function trimSilence(samples, sampleRate, thresholdDb = -40, padMs = 120) {
  const threshold = Math.pow(10, thresholdDb / 20);
  const win = Math.max(1, Math.floor(sampleRate * 0.02));
  let first = -1;
  let last = -1;

  for (let i = 0; i < samples.length; i += win) {
    let sumSq = 0;
    const end = Math.min(samples.length, i + win);
    for (let j = i; j < end; j++) {
      sumSq += samples[j] * samples[j];
    }
    const rms = Math.sqrt(sumSq / Math.max(1, end - i));
    if (rms >= threshold) {
      if (first === -1) first = i;
      last = end;
    }
  }
  if (first === -1 || last === -1) return samples;
  const pad = Math.floor((sampleRate * padMs) / 1000);
  const s0 = Math.max(0, first - pad);
  const s1 = Math.min(samples.length, last + pad);
  return samples.slice(s0, s1);
}

function peakNormalize(samples, targetDbfs = -1.5) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  if (peak < 1e-6) return samples;
  const gain = Math.pow(10, targetDbfs / 20) / peak;
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    out[i] = Math.max(-1, Math.min(1, samples[i] * gain));
  }
  return out;
}

function resampleLinear(samples, srcRate, dstRate) {
  if (srcRate === dstRate) return samples;
  const ratio = dstRate / srcRate;
  const outLen = Math.max(1, Math.round(samples.length * ratio));
  const out = new Float32Array(outLen);
  const last = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i / ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, last);
    const frac = pos - lo;
    out[i] = samples[lo] * (1 - frac) + samples[hi] * frac;
  }
  return out;
}

function encodeMonoWav16(samples, sampleRate) {
  const byteLength = 44 + samples.length * 2;
  const buffer = new ArrayBuffer(byteLength);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, Math.round(clamped * 32767), true);
    offset += 2;
  }
  return new Uint8Array(buffer);
}

function uint8ToBase64(bytes) {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export function base64WavToObjectUrl(base64, mimeType = "audio/wav") {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  const blob = new Blob([bytes], { type: mimeType });
  return URL.createObjectURL(blob);
}

function computeWaveformBars(samples, barCount = 48) {
  if (!samples.length) return new Array(barCount).fill(0.1);
  const step = Math.max(1, Math.floor(samples.length / barCount));
  const bars = [];
  for (let i = 0; i < barCount; i++) {
    const start = i * step;
    const end = Math.min(samples.length, start + step);
    let maxVal = 0;
    for (let j = start; j < end; j++) {
      const a = Math.abs(samples[j]);
      if (a > maxVal) maxVal = a;
    }
    bars.push(Math.max(0.08, Math.min(1, maxVal)));
  }
  return bars;
}

export async function processReferenceBlob(blob) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const rawBuf = await blob.arrayBuffer();
    const decoded = await ctx.decodeAudioData(rawBuf.slice(0));

    // Downmix to mono
    const length = decoded.length;
    const mono = new Float32Array(length);
    const numCh = decoded.numberOfChannels;
    for (let ch = 0; ch < numCh; ch++) {
      const chData = decoded.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        mono[i] += chData[i] / numCh;
      }
    }

    // Resample -> trim silence -> cap at 15s -> peak normalize
    let resampled = resampleLinear(mono, decoded.sampleRate, TARGET_SR);
    let trimmed = trimSilence(resampled, TARGET_SR, -40, 120);
    const maxSamples = Math.floor(MAX_CLIP_SECONDS * TARGET_SR);
    let wasTruncated = false;
    if (trimmed.length > maxSamples) {
      trimmed = trimmed.slice(0, maxSamples);
      wasTruncated = true;
    }

    // Pre-normalization clipping & loudness metrics
    let sumSq = 0;
    let peak = 0;
    let clipped = 0;
    for (let i = 0; i < trimmed.length; i++) {
      const x = trimmed[i];
      sumSq += x * x;
      const a = Math.abs(x);
      if (a > peak) peak = a;
      if (a >= 0.99) clipped++;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, trimmed.length));
    const rmsDbfs = Number((20 * Math.log10(Math.max(rms, 1e-9))).toFixed(2));
    const peakDbfs = Number((20 * Math.log10(Math.max(peak, 1e-9))).toFixed(2));
    const clippingRatio = Number((clipped / Math.max(1, trimmed.length)).toFixed(4));

    const win = Math.floor(TARGET_SR * 0.02);
    const silThresh = Math.pow(10, -42 / 20);
    let silentFrames = 0;
    let totalFrames = 0;
    for (let i = 0; i < trimmed.length; i += win) {
      let sq = 0;
      const end = Math.min(trimmed.length, i + win);
      for (let j = i; j < end; j++) sq += trimmed[j] * trimmed[j];
      const fRms = Math.sqrt(sq / Math.max(1, end - i));
      totalFrames++;
      if (fRms < silThresh) silentFrames++;
    }
    const silenceRatio = Number((silentFrames / Math.max(1, totalFrames)).toFixed(4));
    const durationSec = Number((trimmed.length / TARGET_SR).toFixed(2));

    const normalized = peakNormalize(trimmed, -1.5);
    const wavBytes = encodeMonoWav16(normalized, TARGET_SR);
    const audioBase64 = uint8ToBase64(wavBytes);

    const warnings = [];
    if (durationSec < 3.0) {
      warnings.push(`Clip is short (${durationSec}s). Aim for 6–14 seconds of steady speech.`);
    }
    if (wasTruncated) {
      warnings.push("Trimmed to the first 15 seconds (optimal length for zero-shot voice cloning).");
    }
    if (rmsDbfs < -35) {
      warnings.push(`Recording was quiet (${rmsDbfs} dBFS). Auto-normalized volume.`);
    }
    if (clippingRatio > 0.01) {
      warnings.push(`Detected ${(clippingRatio * 100).toFixed(1)}% clipping. Move slightly back from the mic.`);
    }
    if (silenceRatio > 0.55) {
      warnings.push(`High silence ratio (${Math.round(silenceRatio * 100)}%). Read steadily without long pauses.`);
    }

    const qualityPassed = durationSec >= 2.5 && rmsDbfs >= -45 && clippingRatio < 0.05;
    return {
      audioBase64,
      mimeType: "audio/wav",
      sampleRate: TARGET_SR,
      durationSec,
      rmsDbfs,
      peakDbfs,
      clippingRatio,
      silenceRatio,
      qualityPassed,
      warnings,
      waveform: computeWaveformBars(normalized, 48),
      previewUrl: base64WavToObjectUrl(audioBase64, "audio/wav"),
    };
  } finally {
    await ctx.close();
  }
}
