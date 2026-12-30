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
app.use(express.json({ limit: "2mb" }));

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
    version: "0.2.0",
    languages: ["hi", "en", "hinglish"],
    engines: ["chatterbox", "maya2", "voxcpm2"],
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
