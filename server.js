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
// Zero-Tunnel Direct GPU Relay + Personal Agent API Key Auth
// (Colab connects outbound over HTTPS -> zero third-party tunnels!)
// =========================================================================
const relayWorkers = new Map(); // workerId -> { secretHash, ownerId, gpuName, engine, vram, lastSeenMs, shutdownRequested, shutdownReason, queue: string[], waiters: Function[] }
const ownerActiveWorkers = new Map(); // uid -> workerId
const relayJobs = new Map(); // jobId -> { jobId, ownerId, workerId, status, stage, currentChunk, totalChunks, createdAtMs, finishedAtMs, payload, audioBuffer, mimeType, sampleRate, durationSec, engineUsed, referenceClipLanguage, disconnectAfter, error }
const agentKeyCache = new Map(); // keyHashHex -> { ownerId, ownerEmail, prefix, expiresAtMs }

function hashSecret(secret) {
  return crypto.createHash("sha256").update(String(secret || "")).digest();
}

function hashApiKeyHex(apiKey) {
  return crypto.createHash("sha256").update(String(apiKey || "").trim()).digest("hex");
}

function secretsMatch(expectedHash, providedSecret) {
  if (!expectedHash || !providedSecret) return false;
  const candidate = hashSecret(providedSecret);
  if (candidate.length !== expectedHash.length) return false;
  return crypto.timingSafeEqual(expectedHash, candidate);
}

function extractApiKeyFromRequest(req) {
  const headerKey = String(req.headers["x-studio-api-key"] || "").trim();
  if (headerKey) return headerKey;
  const authHeader = String(req.headers.authorization || "").trim();
  if (authHeader.startsWith("Bearer swar_live_")) {
    return authHeader.slice("Bearer ".length).trim();
  }
  return "";
}

async function verifyAgentApiKeyRaw(rawKey) {
  const key = String(rawKey || "").trim();
  if (!key.startsWith("swar_live_") || key.length < 32 || key.length > 128) {
    const err = new Error("Invalid Studio API key format.");
    err.statusCode = 401;
    throw err;
  }
  const keyHash = hashApiKeyHex(key);
  const now = Date.now();
  const cached = agentKeyCache.get(keyHash);
  if (cached && cached.expiresAtMs > now) {
    return cached;
  }
  const snap = await adminDb.collection("agentApiKeys").doc(keyHash).get();
  if (!snap.exists) {
    agentKeyCache.delete(keyHash);
    const err = new Error("Invalid or revoked Studio API key. Generate a new key in Studio's Connect GPU tab.");
    err.statusCode = 401;
    throw err;
  }
  const data = snap.data();
  const entry = {
    ownerId: data.ownerId,
    ownerEmail: data.ownerEmail || "",
    prefix: data.prefix || key.slice(0, 18),
    expiresAtMs: now + 60 * 1000,
  };
  agentKeyCache.set(keyHash, entry);
  return entry;
}

async function verifyAgentApiKey(req) {
  const rawKey = extractApiKeyFromRequest(req);
  if (!rawKey) {
    const err = new Error(
      "Missing Studio API key. Pass X-Studio-Api-Key or Authorization: Bearer swar_live_..."
    );
    err.statusCode = 401;
    throw err;
  }
  return verifyAgentApiKeyRaw(rawKey);
}

function isWorkerOnline(workerId, worker) {
  if (!worker || worker.shutdownRequested) return false;
  const ageMs = Date.now() - worker.lastSeenMs;
  if (ageMs < 90000) return true;
  return [...relayJobs.values()].some(
    (j) => j.workerId === workerId && (j.status === "running" || j.status === "queued")
  );
}

function findActiveWorkerForOwner(uid) {
  if (!uid) return null;
  const mappedId = ownerActiveWorkers.get(uid);
  if (mappedId) {
    const w = relayWorkers.get(mappedId);
    if (w && w.ownerId === uid && !w.shutdownRequested) {
      return { workerId: mappedId, worker: w };
    }
  }
  let best = null;
  for (const [wid, w] of relayWorkers.entries()) {
    if (w.ownerId === uid && !w.shutdownRequested) {
      if (!best || w.lastSeenMs > best.worker.lastSeenMs) {
        best = { workerId: wid, worker: w };
      }
    }
  }
  if (best) {
    ownerActiveWorkers.set(uid, best.workerId);
  }
  return best;
}

function formatWorkerSummary(workerId, worker) {
  if (!worker) return null;
  const ageMs = Date.now() - worker.lastSeenMs;
  const hasRunningJob = [...relayJobs.values()].some(
    (j) => j.workerId === workerId && (j.status === "running" || j.status === "queued")
  );
  return {
    connected: !worker.shutdownRequested && (ageMs < 90000 || hasRunningJob),
    workerId,
    gpuName: worker.gpuName,
    engine: worker.engine,
    vram: worker.vram,
    lastSeenSecAgo: Math.round(ageMs / 1000),
    busy: hasRunningJob,
    linkedToAccount: Boolean(worker.ownerId),
  };
}

function requestWorkerShutdown(workerId, worker, reason) {
  worker.shutdownRequested = true;
  worker.shutdownReason = String(reason || "Disconnect requested").slice(0, 200);
  if (worker.ownerId && ownerActiveWorkers.get(worker.ownerId) === workerId) {
    ownerActiveWorkers.delete(worker.ownerId);
  }
  wakeWorkerWaiters(worker);
}

function pruneRelayState() {
  const now = Date.now();
  for (const [wid, w] of relayWorkers.entries()) {
    if (now - w.lastSeenMs > 20 * 60 * 1000) {
      if (w.ownerId && ownerActiveWorkers.get(w.ownerId) === wid) {
        ownerActiveWorkers.delete(w.ownerId);
      }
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
    version: "0.4.0",
    relay: true,
    agentControl: true,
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

// ---- Shared Voice Lookup & Job Queuing Helpers ----

async function listUserVoiceProfiles(uid) {
  const snap = await adminDb
    .collection("voiceProfiles")
    .where("ownerId", "==", uid)
    .get();
  return snap.docs
    .map((d) => ({ id: d.id, ...d.data() }))
    .sort((a, b) => String(b.updatedAt || "").localeCompare(String(a.updatedAt || "")));
}

async function queueVoiceoverJob({
  uid,
  workerId,
  worker,
  profileId = "",
  voiceName = "",
  text,
  language = "auto",
  engine = "auto",
  exaggeration = 0.5,
  cfgWeight = 0.45,
  stylePrompt = "",
  disconnectAfter = false,
  logHistoryOnComplete = false,
}) {
  const cleanText = String(text || "").trim();
  if (!cleanText) {
    const err = new Error("text is required.");
    err.statusCode = 400;
    throw err;
  }
  if (cleanText.length > 4000) {
    const err = new Error("Text must be 4,000 characters or fewer.");
    err.statusCode = 400;
    throw err;
  }
  if (!isWorkerOnline(workerId, worker)) {
    const err = new Error(
      "Colab GPU worker appears paused or disconnected. Check that Cell 3 is running in Colab."
    );
    err.statusCode = 503;
    throw err;
  }

  let resolvedProfileId = String(profileId || "").trim();
  let profile = null;

  if (resolvedProfileId) {
    const profSnap = await adminDb.collection("voiceProfiles").doc(resolvedProfileId).get();
    if (!profSnap.exists) {
      const err = new Error("Voice profile not found.");
      err.statusCode = 404;
      throw err;
    }
    profile = profSnap.data();
    if (profile.ownerId !== uid) {
      const err = new Error("You do not have access to this voice profile.");
      err.statusCode = 403;
      throw err;
    }
  } else {
    const allProfiles = await listUserVoiceProfiles(uid);
    const wanted = String(voiceName || "").trim().toLowerCase();
    let picked = null;
    if (wanted) {
      picked = allProfiles.find(
        (p) =>
          String(p.displayName || "").toLowerCase() === wanted ||
          String(p.voiceSlug || "").toLowerCase() === wanted
      );
    }
    if (!picked) {
      picked = allProfiles.find((p) => p.hasHiClip || p.hasEnClip) || allProfiles[0] || null;
    }
    if (!picked) {
      const err = new Error(
        "No enrolled voice profile found. Record or upload a voice clip in Studio -> My Voices first."
      );
      err.statusCode = 404;
      throw err;
    }
    resolvedProfileId = picked.id;
    profile = picked;
  }

  const norm = normalizeText(cleanText, language, 240);
  const preferredClipLang = norm.targetLanguage === "en" ? "en" : "hi";

  const [hiSnap, enSnap] = await Promise.all([
    adminDb.collection("voiceClips").doc(`${resolvedProfileId}_hi`).get(),
    adminDb.collection("voiceClips").doc(`${resolvedProfileId}_en`).get(),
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
    const err = new Error(
      "Enroll at least one Hindi or English voice reference clip before generating audio."
    );
    err.statusCode = 400;
    throw err;
  }

  const safeExag = Math.max(0, Math.min(1, Number(exaggeration ?? 0.5)));
  const safeCfg = Math.max(0, Math.min(1, Number(cfgWeight ?? 0.45)));
  const safeStyle = String(stylePrompt || profile.styleNotes || "").slice(0, 200);
  const chosenEngine =
    engine === "auto" ? worker.engine || profile.preferredEngine || "auto" : String(engine);

  const jobId = crypto.randomBytes(12).toString("hex");
  const job = {
    jobId,
    ownerId: uid,
    workerId,
    profileId: resolvedProfileId,
    voiceName: String(profile.displayName || "Voice").slice(0, 80),
    status: "queued",
    stage: `Queued on ${worker.gpuName} (${norm.chunks.length} chunk${norm.chunks.length === 1 ? "" : "s"})`,
    currentChunk: 0,
    totalChunks: norm.chunks.length,
    createdAtMs: Date.now(),
    finishedAtMs: null,
    disconnectAfter: Boolean(disconnectAfter),
    logHistoryOnComplete: Boolean(logHistoryOnComplete),
    historyMeta: {
      originalText: norm.originalText.slice(0, 4000),
      normalizedText: norm.normalizedText.slice(0, 6000),
      detectedLanguage: norm.detectedLanguage,
      targetLanguage: norm.targetLanguage,
      chunksCount: norm.chunks.length,
      exaggeration: safeExag,
      cfgWeight: safeCfg,
      stylePrompt: safeStyle,
    },
    payload: {
      text: norm.normalizedText,
      chunks: norm.chunks,
      language: norm.targetLanguage,
      voice_id: profile.voiceSlug || resolvedProfileId,
      engine: chosenEngine,
      ref_audio_b64: chosenClip.audioBase64,
      ref_text: chosenClip.transcript || "",
      ref_language: chosenClip.language || preferredClipLang,
      exaggeration: safeExag,
      cfg_weight: safeCfg,
      style_prompt: safeStyle,
    },
    audioBuffer: null,
    mimeType: "audio/wav",
    sampleRate: 48000,
    durationSec: 0,
    engineUsed: worker.engine || chosenEngine,
    referenceClipLanguage: chosenClip.language || preferredClipLang,
    error: null,
  };

  relayJobs.set(jobId, job);
  worker.queue.push(jobId);
  wakeWorkerWaiters(worker);

  return { job, norm };
}

function formatJobStatus(job) {
  const elapsedSec = Number(
    (((job.finishedAtMs || Date.now()) - job.createdAtMs) / 1000).toFixed(1)
  );
  return {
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
    disconnectAfter: Boolean(job.disconnectAfter),
    error: job.error,
  };
}

// ---- Colab Outbound GPU Worker Endpoints ----

app.post("/api/worker/register", async (req, res) => {
  try {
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

    // Optional personal Studio API key (from Colab Secrets) auto-links this GPU to the user's account!
    let boundOwnerId = existing?.ownerId || null;
    const rawApiKey = extractApiKeyFromRequest(req) || String(req.body?.studioApiKey || "").trim();
    if (rawApiKey) {
      const verified = await verifyAgentApiKeyRaw(rawApiKey);
      boundOwnerId = verified.ownerId;
    }

    const gpuName = String(req.body?.gpuName || "Colab GPU").slice(0, 120);
    const engine = String(req.body?.engine || "voxcpm2").slice(0, 40);
    const vram = String(req.body?.vram || "").slice(0, 60);

    if (existing) {
      existing.gpuName = gpuName;
      existing.engine = engine;
      existing.vram = vram;
      existing.lastSeenMs = Date.now();
      existing.shutdownRequested = false;
      existing.shutdownReason = "";
      if (boundOwnerId) existing.ownerId = boundOwnerId;
    } else {
      relayWorkers.set(workerId, {
        secretHash: hashSecret(workerSecret),
        ownerId: boundOwnerId,
        gpuName,
        engine,
        vram,
        lastSeenMs: Date.now(),
        shutdownRequested: false,
        shutdownReason: "",
        queue: [],
        waiters: [],
      });
    }

    if (boundOwnerId) {
      ownerActiveWorkers.set(boundOwnerId, workerId);
    }

    return res.json({
      ok: true,
      workerId,
      gpuName,
      engine,
      linkedToAccount: Boolean(boundOwnerId),
    });
  } catch (err) {
    return res.status(err.statusCode || 400).json({ error: err.message });
  }
});

app.post("/api/worker/poll", async (req, res) => {
  try {
    pruneRelayState();
    const { workerId, worker } = requireRelayWorkerAuth(req);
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
    if (!job && worker.shutdownRequested) {
      const reason = worker.shutdownReason || "Disconnect requested";
      relayWorkers.delete(workerId);
      return res.json({ job: null, shutdown: true, reason });
    }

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

    if (!job && worker.shutdownRequested) {
      const reason = worker.shutdownReason || "Disconnect requested";
      relayWorkers.delete(workerId);
      return res.json({ job: null, shutdown: true, reason });
    }

    if (!job) {
      return res.json({ job: null, shutdown: false });
    }
    return res.json({
      job: {
        jobId: job.jobId,
        ...job.payload,
      },
      shutdown: false,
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
  async (req, res) => {
    try {
      const { workerId, worker } = requireRelayWorkerAuth(req);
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
      job.engineUsed = String(req.headers["x-engine"] || job.engineUsed || "voxcpm2").slice(0, 32);
      job.status = "completed";
      job.stage = "Completed";
      job.finishedAtMs = Date.now();
      // Free input reference audio from RAM once finished
      job.payload = null;

      // Record agent-initiated generations in Recent Scripts history (best-effort)
      if (job.logHistoryOnComplete && job.historyMeta) {
        adminDb
          .collection("speechGenerations")
          .add({
            ownerId: job.ownerId,
            profileId: job.profileId || "unassigned",
            voiceName: job.voiceName || "Voice",
            originalText: job.historyMeta.originalText,
            normalizedText: job.historyMeta.normalizedText,
            detectedLanguage: job.historyMeta.detectedLanguage,
            targetLanguage: job.historyMeta.targetLanguage,
            chunksCount: job.historyMeta.chunksCount,
            engineUsed: job.engineUsed,
            exaggeration: job.historyMeta.exaggeration,
            cfgWeight: job.historyMeta.cfgWeight,
            stylePrompt: job.historyMeta.stylePrompt,
            status: "synthesized",
            createdAt: new Date().toISOString(),
          })
          .catch(() => {});
      }

      const shouldShutdown = Boolean(
        (job.disconnectAfter || worker.shutdownRequested) && worker.queue.length === 0
      );
      const shutdownReason = job.disconnectAfter
        ? "Auto-disconnect after voiceover completed"
        : worker.shutdownReason || "Disconnect requested";
      if (shouldShutdown) {
        if (worker.ownerId && ownerActiveWorkers.get(worker.ownerId) === workerId) {
          ownerActiveWorkers.delete(worker.ownerId);
        }
        relayWorkers.delete(workerId);
      }

      return res.json({
        ok: true,
        bytes: req.body.length,
        shutdown: shouldShutdown,
        reason: shouldShutdown ? shutdownReason : "",
      });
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

// ---- Personal Agent API Key Management (Browser Firebase Auth) ----

app.get("/api/agent-key", async (req, res) => {
  try {
    const decoded = await verifyBearerUser(req);
    pruneRelayState();
    const metaSnap = await adminDb.collection("agentKeyMeta").doc(decoded.uid).get();
    const active = findActiveWorkerForOwner(decoded.uid);
    if (!metaSnap.exists) {
      return res.json({
        hasKey: false,
        activeWorker: active ? formatWorkerSummary(active.workerId, active.worker) : null,
      });
    }
    const meta = metaSnap.data();
    return res.json({
      hasKey: true,
      prefix: meta.prefix,
      createdAt: meta.createdAt,
      activeWorker: active ? formatWorkerSummary(active.workerId, active.worker) : null,
    });
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: err.message });
  }
});

app.post("/api/agent-key", async (req, res) => {
  try {
    const decoded = await verifyBearerUser(req);
    const uid = decoded.uid;

    // Remove previous key if rotating
    const metaRef = adminDb.collection("agentKeyMeta").doc(uid);
    const prevSnap = await metaRef.get();
    if (prevSnap.exists && prevSnap.data()?.keyHash) {
      const oldHash = prevSnap.data().keyHash;
      agentKeyCache.delete(oldHash);
      await adminDb.collection("agentApiKeys").doc(oldHash).delete().catch(() => {});
    }

    const rawKey = `swar_live_${crypto.randomBytes(24).toString("hex")}`;
    const keyHash = hashApiKeyHex(rawKey);
    const prefix = rawKey.slice(0, 18);
    const createdAt = new Date().toISOString();

    await Promise.all([
      adminDb.collection("agentApiKeys").doc(keyHash).set({
        ownerId: uid,
        ownerEmail: decoded.email || "",
        prefix,
        createdAt,
      }),
      metaRef.set({
        ownerId: uid,
        keyHash,
        prefix,
        createdAt,
      }),
    ]);

    return res.status(201).json({
      apiKey: rawKey,
      prefix,
      createdAt,
    });
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: err.message });
  }
});

app.delete("/api/agent-key", async (req, res) => {
  try {
    const decoded = await verifyBearerUser(req);
    const uid = decoded.uid;
    const metaRef = adminDb.collection("agentKeyMeta").doc(uid);
    const prevSnap = await metaRef.get();
    if (prevSnap.exists && prevSnap.data()?.keyHash) {
      const oldHash = prevSnap.data().keyHash;
      agentKeyCache.delete(oldHash);
      await adminDb.collection("agentApiKeys").doc(oldHash).delete().catch(() => {});
    }
    await metaRef.delete().catch(() => {});
    return res.json({ revoked: true });
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: err.message });
  }
});

// ---- Browser Studio Relay Client Endpoints (Same-Origin HTTPS!) ----

app.get("/api/relay/active", async (req, res) => {
  try {
    const decoded = await verifyBearerUser(req);
    pruneRelayState();
    const active = findActiveWorkerForOwner(decoded.uid);
    if (!active) {
      return res.json({ connected: false, reason: "No linked Colab GPU worker active." });
    }
    return res.json(formatWorkerSummary(active.workerId, active.worker));
  } catch (err) {
    return res.status(err.statusCode || 400).json({ error: err.message });
  }
});

app.post("/api/relay/status", async (req, res) => {
  try {
    const decoded = await verifyBearerUser(req);
    pruneRelayState();
    const workerId = String(req.body?.workerId || "").trim();
    const workerSecret = String(req.body?.workerSecret || "").trim();
    const worker = relayWorkers.get(workerId);
    if (!worker || !secretsMatch(worker.secretHash, workerSecret)) {
      return res.json({ connected: false, reason: "GPU worker not connected." });
    }
    if (worker.ownerId && worker.ownerId !== decoded.uid) {
      return res.status(403).json({ error: "This GPU worker is linked to another account." });
    }
    worker.ownerId = decoded.uid;
    ownerActiveWorkers.set(decoded.uid, workerId);
    return res.json(formatWorkerSummary(workerId, worker));
  } catch (err) {
    return res.status(err.statusCode || 400).json({ error: err.message });
  }
});

app.post("/api/relay/disconnect", async (req, res) => {
  try {
    const decoded = await verifyBearerUser(req);
    pruneRelayState();
    const workerId = String(req.body?.workerId || "").trim();
    const workerSecret = String(req.body?.workerSecret || "").trim();
    let target = null;

    if (workerId && workerSecret) {
      const w = relayWorkers.get(workerId);
      if (w && secretsMatch(w.secretHash, workerSecret) && (!w.ownerId || w.ownerId === decoded.uid)) {
        target = { workerId, worker: w };
      }
    }
    if (!target) {
      target = findActiveWorkerForOwner(decoded.uid);
    }
    if (!target) {
      return res.json({ ok: true, disconnected: false, message: "No active Colab GPU worker found." });
    }
    requestWorkerShutdown(
      target.workerId,
      target.worker,
      String(req.body?.reason || "Stopped from Swar Clone Studio")
    );
    return res.json({
      ok: true,
      disconnected: true,
      workerId: target.workerId,
      gpuName: target.worker.gpuName,
      message: `Shutdown signal sent to ${target.worker.gpuName}. Colab will release the GPU in ~2 seconds.`,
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
    let target = null;

    if (workerId && workerSecret) {
      const w = relayWorkers.get(workerId);
      if (w && secretsMatch(w.secretHash, workerSecret)) {
        if (w.ownerId && w.ownerId !== uid) {
          return res.status(403).json({ error: "This GPU worker is linked to another account." });
        }
        w.ownerId = uid;
        ownerActiveWorkers.set(uid, workerId);
        target = { workerId, worker: w };
      }
    } else if (req.body?.useActiveWorker) {
      target = findActiveWorkerForOwner(uid);
    }

    if (!target) {
      return res.status(404).json({
        error: "Colab GPU worker session expired or not found. Run Cell 3 in Colab (with your SWAR_STUDIO_API_KEY secret or click its Connect button).",
      });
    }

    const { job, norm } = await queueVoiceoverJob({
      uid,
      workerId: target.workerId,
      worker: target.worker,
      profileId: req.body?.profileId,
      text: req.body?.text,
      language: req.body?.language || "auto",
      engine: req.body?.engine || "auto",
      exaggeration: req.body?.exaggeration,
      cfgWeight: req.body?.cfgWeight,
      stylePrompt: req.body?.stylePrompt,
      disconnectAfter: Boolean(req.body?.disconnectAfter),
      logHistoryOnComplete: false,
    });

    return res.status(202).json({
      jobId: job.jobId,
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
    return res.json(formatJobStatus(job));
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

// ---- Agent Automation Endpoints (Personal Studio API Key Auth) ----

app.get("/api/agent/status", async (req, res) => {
  try {
    const authInfo = await verifyAgentApiKey(req);
    pruneRelayState();
    const active = findActiveWorkerForOwner(authInfo.ownerId);
    const profiles = await listUserVoiceProfiles(authInfo.ownerId);
    return res.json({
      connected: Boolean(active && isWorkerOnline(active.workerId, active.worker)),
      worker: active ? formatWorkerSummary(active.workerId, active.worker) : null,
      voices: profiles.map((p) => ({
        id: p.id,
        displayName: p.displayName,
        voiceSlug: p.voiceSlug,
        preferredEngine: p.preferredEngine,
        hasHiClip: Boolean(p.hasHiClip),
        hasEnClip: Boolean(p.hasEnClip),
      })),
    });
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: err.message });
  }
});

app.post("/api/agent/voiceover", async (req, res) => {
  try {
    const authInfo = await verifyAgentApiKey(req);
    pruneRelayState();
    const active = findActiveWorkerForOwner(authInfo.ownerId);
    if (!active || !isWorkerOnline(active.workerId, active.worker)) {
      return res.status(503).json({
        error:
          "No Colab GPU worker is currently online for your account. Open the Colab notebook and click Runtime -> Run all (with SWAR_STUDIO_API_KEY in Colab Secrets).",
      });
    }

    const { job, norm } = await queueVoiceoverJob({
      uid: authInfo.ownerId,
      workerId: active.workerId,
      worker: active.worker,
      profileId: req.body?.profileId,
      voiceName: req.body?.voiceName,
      text: req.body?.text,
      language: req.body?.language || "auto",
      engine: req.body?.engine || "auto",
      exaggeration: req.body?.exaggeration,
      cfgWeight: req.body?.cfgWeight,
      stylePrompt: req.body?.stylePrompt,
      disconnectAfter: Boolean(req.body?.disconnectAfter),
      logHistoryOnComplete: true,
    });

    return res.status(202).json({
      jobId: job.jobId,
      status: "queued",
      profileId: job.profileId,
      voiceName: job.voiceName,
      totalChunks: norm.chunks.length,
      referenceClipLanguage: job.referenceClipLanguage,
      disconnectAfter: job.disconnectAfter,
      ...norm,
    });
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: err.message });
  }
});

app.get("/api/agent/jobs/:jobId", async (req, res) => {
  try {
    const authInfo = await verifyAgentApiKey(req);
    const job = relayJobs.get(req.params.jobId);
    if (!job) {
      return res.status(404).json({ error: "Synthesis job not found or expired." });
    }
    if (job.ownerId !== authInfo.ownerId) {
      return res.status(403).json({ error: "Forbidden." });
    }
    return res.json(formatJobStatus(job));
  } catch (err) {
    return res.status(err.statusCode || 500).json({ error: err.message });
  }
});

app.get("/api/agent/jobs/:jobId/audio", async (req, res) => {
  try {
    const authInfo = await verifyAgentApiKey(req);
    const job = relayJobs.get(req.params.jobId);
    if (!job) {
      return res.status(404).json({ error: "Synthesis job not found or expired." });
    }
    if (job.ownerId !== authInfo.ownerId) {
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

app.post("/api/agent/disconnect", async (req, res) => {
  try {
    const authInfo = await verifyAgentApiKey(req);
    pruneRelayState();
    const active = findActiveWorkerForOwner(authInfo.ownerId);
    if (!active) {
      return res.json({
        ok: true,
        disconnected: false,
        message: "No active Colab GPU worker was connected.",
      });
    }
    requestWorkerShutdown(
      active.workerId,
      active.worker,
      String(req.body?.reason || "Disconnected by Antigravity after voiceover task")
    );
    return res.json({
      ok: true,
      disconnected: true,
      workerId: active.workerId,
      gpuName: active.worker.gpuName,
      message: `Shutdown signal sent to ${active.worker.gpuName}. Colab will release the GPU in ~2 seconds.`,
    });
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
    name: "check_gpu_and_voices",
    description:
      "Check whether the user's Colab GPU worker is online and list their enrolled Hindi/English voice profiles. Requires X-Studio-Api-Key or Authorization: Bearer swar_live_... header.",
    inputSchema: { type: "object", properties: {} },
  },
  {
    name: "generate_voiceover",
    description:
      "Submit a Hindi, English, or Hinglish voiceover synthesis job to the user's connected Colab GPU using their enrolled voice profile. Optionally set disconnect_after=true to automatically shut down Colab when finished.",
    inputSchema: {
      type: "object",
      required: ["text"],
      properties: {
        text: { type: "string", description: "Script to speak in the user's cloned voice (max 4,000 chars)." },
        language: {
          type: "string",
          enum: ["auto", "hi", "en", "hinglish"],
          description: "Target language (default: auto).",
        },
        voice_name: { type: "string", description: "Optional voice profile display name or slug." },
        engine: {
          type: "string",
          enum: ["auto", "voxcpm2", "chatterbox", "maya2"],
          description: "Voice engine override (default: auto).",
        },
        exaggeration: { type: "number", description: "Expression 0..1 (default 0.5)." },
        cfg_weight: { type: "number", description: "Pacing/CFG 0..1 (default 0.45)." },
        style_prompt: { type: "string", description: "Optional speaking style instruction." },
        disconnect_after: {
          type: "boolean",
          description: "If true, automatically disconnects the Colab GPU runtime right after uploading the finished WAV.",
        },
      },
    },
  },
  {
    name: "get_voiceover_job_status",
    description: "Check status/progress of a voiceover job and get the download path once completed.",
    inputSchema: {
      type: "object",
      required: ["job_id"],
      properties: {
        job_id: { type: "string", description: "Job ID returned by generate_voiceover." },
      },
    },
  },
  {
    name: "disconnect_colab",
    description:
      "Immediately shut down and release the user's connected Google Colab GPU runtime to stop burning Compute Units.",
    inputSchema: {
      type: "object",
      properties: {
        reason: { type: "string", description: "Optional reason printed in Colab logs." },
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

async function handleMcpMessage(msg, req) {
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
        serverInfo: { name: "swar-clone-hosted", version: "0.4.0" },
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
      } else if (name === "check_gpu_and_voices") {
        const authInfo = await verifyAgentApiKey(req);
        pruneRelayState();
        const active = findActiveWorkerForOwner(authInfo.ownerId);
        const profiles = await listUserVoiceProfiles(authInfo.ownerId);
        result = {
          connected: Boolean(active && isWorkerOnline(active.workerId, active.worker)),
          worker: active ? formatWorkerSummary(active.workerId, active.worker) : null,
          voices: profiles.map((p) => ({
            id: p.id,
            displayName: p.displayName,
            voiceSlug: p.voiceSlug,
            hasHiClip: Boolean(p.hasHiClip),
            hasEnClip: Boolean(p.hasEnClip),
          })),
        };
      } else if (name === "generate_voiceover") {
        const authInfo = await verifyAgentApiKey(req);
        pruneRelayState();
        const active = findActiveWorkerForOwner(authInfo.ownerId);
        if (!active || !isWorkerOnline(active.workerId, active.worker)) {
          throw new Error(
            "No Colab GPU worker is currently online. Open the Colab notebook and click Runtime -> Run all."
          );
        }
        const { job, norm } = await queueVoiceoverJob({
          uid: authInfo.ownerId,
          workerId: active.workerId,
          worker: active.worker,
          voiceName: args.voice_name,
          text: args.text,
          language: args.language || "auto",
          engine: args.engine || "auto",
          exaggeration: args.exaggeration,
          cfgWeight: args.cfg_weight,
          stylePrompt: args.style_prompt,
          disconnectAfter: Boolean(args.disconnect_after),
          logHistoryOnComplete: true,
        });
        result = {
          job_id: job.jobId,
          status: job.status,
          voice_name: job.voiceName,
          total_chunks: norm.chunks.length,
          disconnect_after: job.disconnectAfter,
          audio_endpoint: `/api/agent/jobs/${job.jobId}/audio`,
        };
      } else if (name === "get_voiceover_job_status") {
        const authInfo = await verifyAgentApiKey(req);
        const job = relayJobs.get(String(args.job_id || ""));
        if (!job || job.ownerId !== authInfo.ownerId) {
          throw new Error("Job not found or expired.");
        }
        result = {
          ...formatJobStatus(job),
          audio_endpoint: `/api/agent/jobs/${job.jobId}/audio`,
        };
      } else if (name === "disconnect_colab") {
        const authInfo = await verifyAgentApiKey(req);
        pruneRelayState();
        const active = findActiveWorkerForOwner(authInfo.ownerId);
        if (!active) {
          result = { ok: true, disconnected: false, message: "No active Colab GPU worker found." };
        } else {
          requestWorkerShutdown(
            active.workerId,
            active.worker,
            String(args.reason || "Disconnected via MCP")
          );
          result = {
            ok: true,
            disconnected: true,
            gpu_name: active.worker.gpuName,
            message: `Shutdown signal sent to ${active.worker.gpuName}.`,
          };
        }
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
                : "voxcpm2 (48 kHz) via Google Colab T4/L4 GPU notebook (Zero Tunnels)",
          colab_notebook:
            "https://colab.research.google.com/github/Kanwardeep10/swar-clone-antigravity-plugin/blob/main/notebooks/colab_gpu_server.ipynb",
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

app.post("/mcp", async (req, res) => {
  const body = req.body;
  if (Array.isArray(body)) {
    const settled = await Promise.all(body.map((m) => handleMcpMessage(m, req)));
    const out = settled.filter(Boolean);
    return out.length ? res.json(out) : res.status(202).end();
  }
  const resp = await handleMcpMessage(body, req);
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
