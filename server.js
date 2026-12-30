import crypto from "node:crypto";
import dns from "node:dns/promises";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

import express from "express";
import { applicationDefault, getApps, initializeApp } from "firebase-admin/app";
import { getAuth } from "firebase-admin/auth";
import { getFirestore } from "firebase-admin/firestore";

import { normalizeText } from "./lib/normalizer.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const firebaseConfigPath = path.join(__dirname, "firebase-applet-config.json");
const firebaseConfig = JSON.parse(fs.readFileSync(firebaseConfigPath, "utf-8"));

const adminApp =
  getApps().length > 0
    ? getApps()[0]
    : initializeApp({
        credential: applicationDefault(),
        projectId: firebaseConfig.projectId,
      });

const adminAuth = getAuth(adminApp);
const adminDb = getFirestore(adminApp, firebaseConfig.firestoreDatabaseId);

const app = express();
app.use(express.json({ limit: "4mb" }));

// =========================================================================
// Zero-Tunnel Direct GPU Relay (Colab connects outbound over HTTPS -> zero
// Cloudflare / localhost.run tunnel issues or 30s proxy stalls!)
// =========================================================================
const relayWorkers = new Map(); // workerId -> { secretHash, gpuName, engine, lastSeenMs, queue: string[], waiters: Function[] }
const relayJobs = new Map(); // jobId -> { jobId, ownerId, workerId, status, stage, currentChunk, totalChunks, createdAtMs, finishedAtMs, payload, audioBuffer, mimeType, sampleRate, durationSec, engineUsed, referenceClipLanguage, error }

function hashSecret(secret) {
  return crypto.createHash("sha256").update(String(secret || "")).digest();
}

function secretsMatch(expectedHash, providedSecret) {
  if (!expectedHash || !providedSecret) return false;
  const candidate = hashSecret(providedSecret);
  if (candidate.length !== expectedHash.length) return false;
  return crypto.timingSafeEqual(expectedHash, candidate);
}

function pruneRelayState() {
  const now = Date.now();
  for (const [wid, w] of relayWorkers.entries()) {
    if (now - w.lastSeenMs > 20 * 60 * 1000) {
      relayWorkers.delete(wid);
    }
  }
  for (const [jid, j] of relayJobs.entries()) {
    if (now - j.createdAtMs > 15 * 60 * 1000) {
      relayJobs.delete(jid);
    }
  }
  if (relayJobs.size > 25) {
    const oldest = [...relayJobs.values()]
      .sort((a, b) => a.createdAtMs - b.createdAtMs)
      .slice(0, relayJobs.size - 25);
    for (const j of oldest) {
      relayJobs.delete(j.jobId);
    }
  }
}

function wakeWorkerWaiters(worker) {
  while (worker.waiters.length > 0) {
    const fn = worker.waiters.shift();
    try {
      fn();
    } catch {
      // Ignore already-settled waiter
    }
  }
}

function requireRelayWorkerAuth(req) {
  const workerId = String(req.headers["x-worker-id"] || req.body?.workerId || "").trim();
  const workerSecret = String(req.headers["x-worker-secret"] || req.body?.workerSecret || "").trim();
  if (!workerId || workerId.length < 8 || workerId.length > 80 || !workerSecret || workerSecret.length < 16) {
    const err = new Error("Valid workerId and workerSecret are required.");
    err.statusCode = 401;
    throw err;
  }
  const worker = relayWorkers.get(workerId);
  if (!worker) {
    const err = new Error("GPU worker session not registered or expired.");
    err.statusCode = 404;
    throw err;
  }
  if (!secretsMatch(worker.secretHash, workerSecret)) {
    const err = new Error("Invalid GPU worker secret.");
    err.statusCode = 403;
    throw err;
  }
  worker.lastSeenMs = Date.now();
  return { workerId, worker };
}

/**
 * Reject private/loopback/metadata IP ranges to prevent SSRF when proxying
 * requests to a user's external Colab/RunPod GPU server.
 */
function isPrivateOrReservedIp(ip) {
  if (net.isIPv4(ip)) {
    const [a, b] = ip.split(".").map(Number);
    if (a === 10 || a === 127 || a === 0) return true;
    if (a === 169 && b === 254) return true;
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a === 100 && b >= 64 && b <= 127) return true;
    return false;
  }
  if (net.isIPv6(ip)) {
    const low = ip.toLowerCase();
    return (
      low === "::1" ||
      low === "::" ||
      low.startsWith("fc") ||
      low.startsWith("fd") ||
      low.startsWith("fe80") ||
      low.startsWith("::ffff:127.") ||
      low.startsWith("::ffff:169.254.") ||
      low.startsWith("::ffff:10.") ||
      low.startsWith("::ffff:192.168.")
    );
  }
  return true;
}

async function validatePublicHttpsUrl(rawUrl) {
  let parsed;
  try {
    parsed = new URL(String(rawUrl || "").trim());
  } catch {
    throw new Error("Invalid GPU server URL.");
  }
  if (parsed.protocol !== "https:") {
    throw new Error("Remote GPU server URL must use https://");
  }
  const host = parsed.hostname.toLowerCase();
  if (
    host === "localhost" ||
    host.endsWith(".local") ||
    host.endsWith(".internal") ||
    host === "metadata.google.internal"
  ) {
    throw new Error("Private or internal hostnames are not permitted.");
  }
  if (net.isIP(host)) {
    if (isPrivateOrReservedIp(host)) {
      throw new Error("Private IP addresses are not permitted.");
    }
  } else {
    let resolved;
    try {
      resolved = await dns.lookup(host, { all: true });
    } catch {
      const err = new Error(
        `Could not resolve GPU server host (${host}). Check that your Colab GPU cell is still running (Wait for the green LIVE badge) and re-click its Connect button.`
      );
      err.statusCode = 502;
      throw err;
    }
    if (!resolved.length || resolved.some((r) => isPrivateOrReservedIp(r.address))) {
      throw new Error("GPU server hostname resolves to a restricted IP range.");
    }
  }
  return parsed.origin + parsed.pathname.replace(/\/+$/, "");
}

async function verifyBearerUser(req) {
  const authHeader = req.headers.authorization || "";
  if (!authHeader.startsWith("Bearer ")) {
    const err = new Error("Authentication required. Please sign in with Google.");
    err.statusCode = 401;
    throw err;
  }
  const idToken = authHeader.slice("Bearer ".length).trim();
  try {
    return await adminAuth.verifyIdToken(idToken);
  } catch {
    const err = new Error("Invalid or expired session token. Please sign in again.");
    err.statusCode = 401;
    throw err;
  }
}

app.get("/api/health", (_req, res) => {
  res.json({
    status: "ok",
    service: "swar-clone-studio",
    version: "0.3.0",
    relay: true,
    languages: ["hi", "en", "hinglish"],
    engines: ["voxcpm2", "chatterbox", "maya2"],
  });
});

app.post("/api/normalize", (req, res) => {
  const text = String(req.body?.text || "").trim();
  const language = String(req.body?.language || "auto");
  const maxChunkChars = Math.max(
    80,
    Math.min(500, Number(req.body?.maxChunkChars) || 240)
  );
  if (!text) {
    return res.status(400).json({ error: "Input text is required." });
  }
  if (text.length > 4000) {
    return res.status(400).json({ error: "Input text must be 4,000 characters or fewer." });
  }
  return res.json(normalizeText(text, language, maxChunkChars));
});

// ---- Colab Outbound GPU Worker Endpoints ----

app.post("/api/worker/register", (req, res) => {
  pruneRelayState();
  const workerId = String(req.headers["x-worker-id"] || req.body?.workerId || "").trim();
  const workerSecret = String(req.headers["x-worker-secret"] || req.body?.workerSecret || "").trim();
  if (!workerId || workerId.length < 8 || workerId.length > 80 || !workerSecret || workerSecret.length < 16) {
    return res.status(400).json({ error: "Valid workerId and workerSecret are required." });
  }
  const existing = relayWorkers.get(workerId);
  if (existing && !secretsMatch(existing.secretHash, workerSecret)) {
    return res.status(403).json({ error: "Worker ID already registered with a different secret." });
  }
  if (!existing && relayWorkers.size >= 50) {
    return res.status(503).json({ error: "Relay worker capacity reached. Try again shortly." });
  }
  const gpuName = String(req.body?.gpuName || "Colab GPU").slice(0, 120);
  const engine = String(req.body?.engine || "voxcpm2").slice(0, 40);
  const vram = String(req.body?.vram || "").slice(0, 60);

  if (existing) {
    existing.gpuName = gpuName;
    existing.engine = engine;
    existing.vram = vram;
    existing.lastSeenMs = Date.now();
  } else {
    relayWorkers.set(workerId, {
      secretHash: hashSecret(workerSecret),
      gpuName,
      engine,
      vram,
      lastSeenMs: Date.now(),
      queue: [],
      waiters: [],
    });
  }
  return res.json({ ok: true, workerId, gpuName, engine });
});

app.post("/api/worker/poll", async (req, res) => {
  try {
    pruneRelayState();
    const { worker } = requireRelayWorkerAuth(req);
    const waitMs = Math.max(0, Math.min(12000, Number(req.body?.waitMs ?? 10000)));

    const popNextJob = () => {
      while (worker.queue.length > 0) {
        const nextId = worker.queue.shift();
        const job = relayJobs.get(nextId);
        if (job && job.status === "queued") {
          job.status = "running";
          job.stage = `Synthesizing chunk 1/${job.totalChunks}`;
          return job;
        }
      }
      return null;
    };

    let job = popNextJob();
    if (!job && waitMs > 0) {
      await new Promise((resolve) => {
        let settled = false;
        const done = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          const idx = worker.waiters.indexOf(done);
          if (idx !== -1) worker.waiters.splice(idx, 1);
          res.off("close", done);
          resolve();
        };
        const timer = setTimeout(done, waitMs);
        worker.waiters.push(done);
        res.on("close", done);
      });
      if (res.writableEnded || res.destroyed) {
        return;
      }
      worker.lastSeenMs = Date.now();
      job = popNextJob();
    }

    if (!job) {
      return res.json({ job: null });
    }
    return res.json({
      job: {
        jobId: job.jobId,
        ...job.payload,
      },
    });
  } catch (err) {
    return res.status(err.statusCode || 400).json({ error: err.message });
  }
});

app.post("/api/worker/jobs/:jobId/progress", (req, res) => {
  try {
    const { workerId } = requireRelayWorkerAuth(req);
    const job = relayJobs.get(req.params.jobId);
    if (!job || job.workerId !== workerId) {
      return res.status(404).json({ error: "Job not found." });
    }
    if (job.status === "queued" || job.status === "running") {
      job.status = "running";
      if (req.body?.stage) job.stage = String(req.body.stage).slice(0, 140);
      if (req.body?.currentChunk !== undefined) job.currentChunk = Number(req.body.currentChunk);
      if (req.body?.totalChunks !== undefined) job.totalChunks = Number(req.body.totalChunks);
    }
    return res.json({ ok: true });
  } catch (err) {
    return res.status(err.statusCode || 400).json({ error: err.message });
  }
});

app.post(
  "/api/worker/jobs/:jobId/complete",
  express.raw({
    type: ["audio/wav", "audio/mpeg", "application/octet-stream"],
    limit: "25mb",
  }),
  (req, res) => {
    try {
      const { workerId } = requireRelayWorkerAuth(req);
      const job = relayJobs.get(req.params.jobId);
      if (!job || job.workerId !== workerId) {
        return res.status(404).json({ error: "Job not found." });
      }
      if (!Buffer.isBuffer(req.body) || req.body.length < 44) {
        return res.status(400).json({ error: "Valid binary WAV audio payload is required." });
      }
      job.audioBuffer = req.body;
      job.mimeType = String(req.headers["x-mime-type"] || req.headers["content-type"] || "audio/wav").split(";")[0];
      job.sampleRate = Number(req.headers["x-sample-rate"] || 48000);
      job.durationSec = Number(req.headers["x-duration-sec"] || 0);
      job.engineUsed = String(req.headers["x-engine"] || job.engineUsed || "voxcpm2");
      job.status = "completed";
      job.stage = "Completed";
      job.finishedAtMs = Date.now();
      // Free input reference audio from RAM once finished
      job.payload = null;
      return res.json({ ok: true, bytes: req.body.length });
    } catch (err) {
      return res.status(err.statusCode || 400).json({ error: err.message });
    }
  }
);

app.post("/api/worker/jobs/:jobId/fail", (req, res) => {
  try {
    const { workerId } = requireRelayWorkerAuth(req);
    const job = relayJobs.get(req.params.jobId);
    if (!job || job.workerId !== workerId) {
      return res.status(404).json({ error: "Job not found." });
    }
    job.status = "failed";
    job.stage = "Failed";
    job.error = String(req.body?.error || "GPU synthesis failed.").slice(0, 500);
    job.finishedAtMs = Date.now();
    job.payload = null;
    return res.json({ ok: true });
  } catch (err) {
    return res.status(err.statusCode || 400).json({ error: err.message });
  }
});

// ---- Browser Studio Relay Client Endpoints (Same-Origin HTTPS!) ----

app.post("/api/relay/status", async (req, res) => {
  try {
    await verifyBearerUser(req);
    pruneRelayState();
    const workerId = String(req.body?.workerId || "").trim();
    const workerSecret = String(req.body?.workerSecret || "").trim();
    const worker = relayWorkers.get(workerId);
    if (!worker || !secretsMatch(worker.secretHash, workerSecret)) {
      return res.json({ connected: false, reason: "GPU worker not connected." });
    }
    const ageMs = Date.now() - worker.lastSeenMs;
    const hasRunningJob = [...relayJobs.values()].some(
      (j) => j.workerId === workerId && (j.status === "running" || j.status === "queued")
    );
    const online = ageMs < 90000 || hasRunningJob;
    return res.json({
      connected: online,
      workerId,
      gpuName: worker.gpuName,
      engine: worker.engine,
      vram: worker.vram,
      lastSeenSecAgo: Math.round(ageMs / 1000),
      busy: hasRunningJob,
    });
  } catch (err) {
    return res.status(err.statusCode || 400).json({ error: err.message });
  }
});

app.post("/api/relay/jobs", async (req, res) => {
  try {
    const decoded = await verifyBearerUser(req);
    const uid = decoded.uid;
    pruneRelayState();

    const workerId = String(req.body?.workerId || "").trim();
    const workerSecret = String(req.body?.workerSecret || "").trim();
    const worker = relayWorkers.get(workerId);
    if (!worker || !secretsMatch(worker.secretHash, workerSecret)) {
      return res.status(404).json({
        error: "Colab GPU worker session expired or not found. Re-run Cell 3 in Colab and click its Connect button.",
      });
    }
    const hasRunningJob = [...relayJobs.values()].some(
      (j) => j.workerId === workerId && (j.status === "running" || j.status === "queued")
    );
    if (Date.now() - worker.lastSeenMs > 90000 && !hasRunningJob) {
      return res.status(503).json({
        error: "Colab GPU worker appears paused or disconnected. Check that Cell 3 is still running in Colab.",
      });
    }

    const profileId = String(req.body?.profileId || "").trim();
    const text = String(req.body?.text || "").trim();
    const language = String(req.body?.language || "auto");
    const engine = String(req.body?.engine || "auto");
    const exaggeration = Number(req.body?.exaggeration ?? 0.5);
    const cfgWeight = Number(req.body?.cfgWeight ?? 0.5);
    const stylePrompt = String(req.body?.stylePrompt || "").slice(0, 200);

    if (!profileId || !text) {
      return res.status(400).json({ error: "profileId and text are required." });
    }
    if (text.length > 4000) {
      return res.status(400).json({ error: "Text must be 4,000 characters or fewer." });
    }

    const profSnap = await adminDb.collection("voiceProfiles").doc(profileId).get();
    if (!profSnap.exists) {
      return res.status(404).json({ error: "Voice profile not found." });
    }
    const profile = profSnap.data();
    if (profile.ownerId !== uid) {
      return res.status(403).json({ error: "You do not have access to this voice profile." });
    }

    const norm = normalizeText(text, language, 240);
    const preferredClipLang = norm.targetLanguage === "en" ? "en" : "hi";

    const [hiSnap, enSnap] = await Promise.all([
      adminDb.collection("voiceClips").doc(`${profileId}_hi`).get(),
      adminDb.collection("voiceClips").doc(`${profileId}_en`).get(),
    ]);

    const hiClip =
      hiSnap.exists && hiSnap.data()?.ownerId === uid
        ? { id: hiSnap.id, ...hiSnap.data() }
        : null;
    const enClip =
      enSnap.exists && enSnap.data()?.ownerId === uid
        ? { id: enSnap.id, ...enSnap.data() }
        : null;

    const chosenClip =
      preferredClipLang === "en" ? enClip || hiClip : hiClip || enClip;

    if (!chosenClip) {
      return res.status(400).json({
        error: "Enroll at least one Hindi or English voice reference clip before generating audio.",
      });
    }

    const jobId = crypto.randomBytes(12).toString("hex");
    const job = {
      jobId,
      ownerId: uid,
      workerId,
      status: "queued",
      stage: `Queued on ${worker.gpuName} (${norm.chunks.length} chunk${norm.chunks.length === 1 ? "" : "s"})`,
      currentChunk: 0,
      totalChunks: norm.chunks.length,
      createdAtMs: Date.now(),
      finishedAtMs: null,
      payload: {
        text: norm.normalizedText,
        chunks: norm.chunks,
        language: norm.targetLanguage,
        voice_id: profile.voiceSlug || profileId,
        engine: engine === "auto" ? worker.engine || profile.preferredEngine || "auto" : engine,
        ref_audio_b64: chosenClip.audioBase64,
        ref_text: chosenClip.transcript || "",
        ref_language: chosenClip.language || preferredClipLang,
        exaggeration: Math.max(0, Math.min(1, exaggeration)),
        cfg_weight: Math.max(0, Math.min(1, cfgWeight)),
        style_prompt: stylePrompt || profile.styleNotes || "",
      },
      audioBuffer: null,
      mimeType: "audio/wav",
      sampleRate: 48000,
      durationSec: 0,
      engineUsed: worker.engine || engine,
      referenceClipLanguage: chosenClip.language || preferredClipLang,
      error: null,
    };

    relayJobs.set(jobId, job);
    worker.queue.push(jobId);
    wakeWorkerWaiters(worker);

    return res.status(202).json({
      jobId,
      status: "queued",
      totalChunks: norm.chunks.length,
      referenceClipLanguage: job.referenceClipLanguage,
      ...norm,
    });
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: err.message || "Failed to submit GPU job." });
  }
});

app.get("/api/relay/jobs/:jobId", async (req, res) => {
  try {
    const decoded = await verifyBearerUser(req);
    const job = relayJobs.get(req.params.jobId);
    if (!job) {
      return res.status(404).json({ error: "Synthesis job not found or expired." });
    }
    if (job.ownerId !== decoded.uid) {
      return res.status(403).json({ error: "Forbidden." });
    }
    const elapsedSec = Number(
      (((job.finishedAtMs || Date.now()) - job.createdAtMs) / 1000).toFixed(1)
    );
    return res.json({
      jobId: job.jobId,
      status: job.status,
      stage: job.stage,
      currentChunk: job.currentChunk,
      totalChunks: job.totalChunks,
      elapsedSec,
      sampleRate: job.sampleRate,
      durationSec: job.durationSec,
      engineUsed: job.engineUsed,
      referenceClipLanguage: job.referenceClipLanguage,
      mimeType: job.mimeType,
      error: job.error,
    });
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: err.message });
  }
});

app.get("/api/relay/jobs/:jobId/audio", async (req, res) => {
  try {
    const decoded = await verifyBearerUser(req);
    const job = relayJobs.get(req.params.jobId);
    if (!job) {
      return res.status(404).json({ error: "Synthesis job not found or expired." });
    }
    if (job.ownerId !== decoded.uid) {
      return res.status(403).json({ error: "Forbidden." });
    }
    if (job.status !== "completed" || !job.audioBuffer) {
      return res.status(409).json({ error: `Job is '${job.status}', audio not ready.` });
    }
    res.setHeader("Content-Type", job.mimeType || "audio/wav");
    res.setHeader("X-Sample-Rate", String(job.sampleRate));
    res.setHeader("X-Duration-Sec", String(job.durationSec));
    res.setHeader("X-Engine", String(job.engineUsed));
    return res.send(job.audioBuffer);
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: err.message });
  }
});

app.post("/api/gpu/health", async (req, res) => {
  try {
    await verifyBearerUser(req);
    const baseUrl = await validatePublicHttpsUrl(req.body?.gpuUrl);
    const gpuToken = String(req.headers["x-gpu-token"] || "").trim();
    const headers = { Accept: "application/json" };
    if (gpuToken) headers.Authorization = `Bearer ${gpuToken}`;

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 12000);
    try {
      const upstream = await fetch(`${baseUrl}/health`, {
        method: "GET",
        headers,
        signal: controller.signal,
      });
      if (!upstream.ok) {
        return res.status(502).json({
          error: `GPU server returned HTTP ${upstream.status}`,
        });
      }
      const info = await upstream.json();
      return res.json({ connected: true, gpuUrl: baseUrl, info });
    } finally {
      clearTimeout(timer);
    }
  } catch (err) {
    const status = err.statusCode || 400;
    return res.status(status).json({ error: err.message || "GPU health check failed." });
  }
});

app.post("/api/synthesize", async (req, res) => {
  try {
    const decoded = await verifyBearerUser(req);
    const uid = decoded.uid;

    const profileId = String(req.body?.profileId || "").trim();
    const text = String(req.body?.text || "").trim();
    const language = String(req.body?.language || "auto");
    const engine = String(req.body?.engine || "auto");
    const exaggeration = Number(req.body?.exaggeration ?? 0.5);
    const cfgWeight = Number(req.body?.cfgWeight ?? 0.5);
    const stylePrompt = String(req.body?.stylePrompt || "").slice(0, 200);
    const overrideGpuUrl = String(req.body?.gpuUrl || "").trim();
    const gpuToken = String(req.headers["x-gpu-token"] || "").trim();

    if (!profileId || !text) {
      return res.status(400).json({ error: "profileId and text are required." });
    }
    if (text.length > 4000) {
      return res.status(400).json({ error: "Text must be 4,000 characters or fewer." });
    }

    const profSnap = await adminDb.collection("voiceProfiles").doc(profileId).get();
    if (!profSnap.exists) {
      return res.status(404).json({ error: "Voice profile not found." });
    }
    const profile = profSnap.data();
    if (profile.ownerId !== uid) {
      return res.status(403).json({ error: "You do not have access to this voice profile." });
    }

    const norm = normalizeText(text, language, 240);
    const preferredClipLang = norm.targetLanguage === "en" ? "en" : "hi";

    // Fetch clips directly by deterministic doc IDs (no composite index required)
    const [hiSnap, enSnap] = await Promise.all([
      adminDb.collection("voiceClips").doc(`${profileId}_hi`).get(),
      adminDb.collection("voiceClips").doc(`${profileId}_en`).get(),
    ]);

    const hiClip =
      hiSnap.exists && hiSnap.data()?.ownerId === uid
        ? { id: hiSnap.id, ...hiSnap.data() }
        : null;
    const enClip =
      enSnap.exists && enSnap.data()?.ownerId === uid
        ? { id: enSnap.id, ...enSnap.data() }
        : null;

    const chosenClip =
      preferredClipLang === "en" ? enClip || hiClip : hiClip || enClip;

    if (!chosenClip) {
      return res.status(400).json({
        error: "Enroll at least one Hindi or English voice reference clip before generating audio.",
      });
    }

    const rawGpuUrl = overrideGpuUrl || profile.remoteGpuUrl || "";
    if (!rawGpuUrl) {
      return res.status(400).json({
        error:
          "No GPU synthesis server URL configured yet. Connect your Colab/RunPod GPU server in the Connect GPU tab.",
      });
    }
    const baseUrl = await validatePublicHttpsUrl(rawGpuUrl);

    const headers = {
      "Content-Type": "application/json",
      Accept: "application/json, audio/wav",
    };
    if (gpuToken) headers.Authorization = `Bearer ${gpuToken}`;

    const upstreamPayload = {
      text: norm.normalizedText,
      language: norm.targetLanguage,
      voice_id: profile.voiceSlug || profileId,
      engine: engine === "auto" ? profile.preferredEngine || "auto" : engine,
      ref_audio_b64: chosenClip.audioBase64,
      ref_text: chosenClip.transcript || "",
      ref_language: chosenClip.language || preferredClipLang,
      exaggeration: Math.max(0, Math.min(1, exaggeration)),
      cfg_weight: Math.max(0, Math.min(1, cfgWeight)),
      style_prompt: stylePrompt || profile.styleNotes || "",
      normalize: false,
      return_json: true,
    };

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 180000);
    let upstreamRes;
    try {
      upstreamRes = await fetch(`${baseUrl}/v1/clone/speak`, {
        method: "POST",
        headers,
        body: JSON.stringify(upstreamPayload),
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }

    if (!upstreamRes.ok) {
      const detail = await upstreamRes.text();
      return res.status(502).json({
        error: `GPU engine returned HTTP ${upstreamRes.status}: ${detail.slice(0, 300)}`,
      });
    }

    const contentType = upstreamRes.headers.get("content-type") || "";
    let audioBase64;
    let sampleRate = 24000;
    let durationSec = 0;
    let engineUsed = upstreamPayload.engine;

    if (contentType.includes("application/json")) {
      const data = await upstreamRes.json();
      audioBase64 = data.audio_b64;
      sampleRate = Number(data.sample_rate || 24000);
      durationSec = Number(data.duration_sec || 0);
      engineUsed = String(data.engine || engineUsed);
    } else {
      const arrBuf = await upstreamRes.arrayBuffer();
      audioBase64 = Buffer.from(arrBuf).toString("base64");
      sampleRate = Number(upstreamRes.headers.get("x-sample-rate") || 24000);
      durationSec = Number(upstreamRes.headers.get("x-duration-sec") || 0);
      engineUsed = String(upstreamRes.headers.get("x-engine") || engineUsed);
    }

    return res.json({
      audioBase64,
      mimeType: "audio/wav",
      sampleRate,
      durationSec,
      engineUsed,
      referenceClipLanguage: chosenClip.language,
      ...norm,
    });
  } catch (err) {
    const status = err.statusCode || 500;
    return res.status(status).json({ error: err.message || "Voice synthesis failed." });
  }
});

/**
 * Hosted Streamable HTTP MCP Endpoint (MCP 2025-03-26)
 * Lets Antigravity Web, Mobile, and Desktop connect directly via https://<host>/mcp
 */
const HOSTED_MCP_TOOLS = [
  {
    name: "normalize_hindi_english_text",
    description:
      "Normalize Hindi, English, or Hinglish text (expanding ₹ currency, exact 0–99 Hindi numbers, lakhs/crores, Devanagari digits, OTPs, dates, times, and splitting into TTS-safe chunks).",
    inputSchema: {
      type: "object",
      required: ["text"],
      properties: {
        text: { type: "string", description: "Hindi, English, or Hinglish input text." },
        language: {
          type: "string",
          enum: ["auto", "hi", "en", "hinglish"],
          description: "Target language (default: auto).",
        },
        max_chunk_chars: {
          type: "integer",
          description: "Max characters per chunk (default: 240).",
        },
      },
    },
  },
  {
    name: "get_studio_setup_guide",
    description:
      "Get instructions for connecting Swar Clone's open-source Hindi & English voice cloning engines (Chatterbox Multilingual, Maya 2 Native, VoxCPM2) locally or via Google Colab GPU.",
    inputSchema: {
      type: "object",
      properties: {
        hardware: {
          type: "string",
          enum: ["colab", "nvidia_gpu", "apple_silicon", "cpu"],
          description: "Target hardware profile.",
        },
      },
    },
  },
];

function handleMcpMessage(msg) {
  const method = msg?.method || "";
  const id = msg?.id;
  const params = msg?.params || {};

  if (id === undefined && method.startsWith("notifications/")) {
    return null;
  }

  if (method === "initialize") {
    return {
      jsonrpc: "2.0",
      id,
      result: {
        protocolVersion: params.protocolVersion || "2025-03-26",
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: "swar-clone-hosted", version: "0.2.0" },
      },
    };
  }
  if (method === "ping") {
    return { jsonrpc: "2.0", id, result: {} };
  }
  if (method === "tools/list") {
    return { jsonrpc: "2.0", id, result: { tools: HOSTED_MCP_TOOLS } };
  }
  if (method === "tools/call") {
    const name = params.name;
    const args = params.arguments || {};
    try {
      let result;
      if (name === "normalize_hindi_english_text") {
        result = normalizeText(
          String(args.text || ""),
          String(args.language || "auto"),
          Number(args.max_chunk_chars || 240)
        );
      } else if (name === "get_studio_setup_guide") {
        const hw = String(args.hardware || "colab");
        result = {
          hardware: hw,
          repository: "https://github.com/Kanwardeep10/swar-clone-antigravity-plugin",
          recommended_engine:
            hw === "nvidia_gpu"
              ? "maya2 (12GB+ VRAM Hindi/Hinglish) or voxcpm2 (8GB+ VRAM 48kHz + LoRA)"
              : hw === "apple_silicon"
                ? "chatterbox (MIT, native MPS)"
                : "chatterbox via Google Colab T4 GPU notebook",
          colab_notebook:
            "https://github.com/Kanwardeep10/swar-clone-antigravity-plugin/blob/main/notebooks/colab_gpu_server.ipynb",
          local_plugin_install:
            "git clone https://github.com/Kanwardeep10/swar-clone-antigravity-plugin.git && agy plugin install ./swar-clone-antigravity-plugin",
        };
      } else {
        throw new Error(`Unknown tool: ${name}`);
      }
      return {
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text: JSON.stringify(result, null, 2) }],
          isError: false,
        },
      };
    } catch (err) {
      return {
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text: JSON.stringify({ error: err.message }) }],
          isError: true,
        },
      };
    }
  }
  return {
    jsonrpc: "2.0",
    id,
    error: { code: -32601, message: `Method not found: ${method}` },
  };
}

app.post("/mcp", (req, res) => {
  const body = req.body;
  if (Array.isArray(body)) {
    const out = body.map(handleMcpMessage).filter(Boolean);
    return out.length ? res.json(out) : res.status(202).end();
  }
  const resp = handleMcpMessage(body);
  return resp ? res.json(resp) : res.status(202).end();
});

// Serve built SPA static assets
const distDir = path.join(__dirname, "dist");
app.use(express.static(distDir));
app.get("*", (_req, res) => {
  res.sendFile(path.join(distDir, "index.html"));
});

const port = Number(process.env.PORT || 8080);
const host = process.env.K_SERVICE ? "0.0.0.0" : "127.0.0.1";
app.listen(port, host, () => {
  console.log(`Swar Clone Studio listening at http://localhost:${port}`);
});
