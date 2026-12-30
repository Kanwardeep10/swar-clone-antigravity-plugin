import React, { useEffect, useMemo, useRef, useState } from "react";
import { onAuthStateChanged } from "firebase/auth";
import {
  addDoc,
  collection,
  deleteDoc,
  doc,
  onSnapshot,
  query,
  setDoc,
  updateDoc,
  where,
} from "firebase/firestore";
import {
  AlertCircle,
  CheckCircle2,
  Copy,
  Download,
  ExternalLink,
  History,
  Languages,
  LogIn,
  LogOut,
  Mic,
  Play,
  Plus,
  Radio,
  Server,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Volume2,
  Wand2,
} from "lucide-react";

import {
  OperationType,
  auth,
  db,
  ensureLocalhostRedirect,
  getStandaloneBrowserUrl,
  handleFirestoreError,
  isEmbeddedPreview,
  isPopupFallbackError,
  signInWithGoogle,
  signOutUser,
} from "./firebase.js";
import { base64WavToObjectUrl, processReferenceBlob } from "./audioStudio.js";

const SAMPLE_SCRIPTS = {
  hi: "नमस्ते दोस्तों! आज का खास ऑफर सिर्फ ₹1,499 का है। आपकी बुकिंग 15/08/2026 को शाम 5:30 PM पर कन्फर्म हो गई है, और आपका ओटीपी 482910 है।",
  en: "Hello everyone! Welcome back to my channel. Today's toolkit saves Rs. 2,500 per month — your confirmation code is OTP 908172, scheduled for 15/08/2026 at 5:30 PM.",
  hinglish:
    "नमस्ते friends! आज हम अपनी खुद की voice clone करेंगे — बिना किसी paid subscription के, सिर्फ ₹0 से शुरुआत करके।",
};

const REFERENCE_PROMPTS = {
  hi: "नमस्ते, यह मेरी अपनी आवाज़ का साफ़ और स्वाभाविक नमूना है। आज का मौसम बहुत सुहावना है और मैं शांत कमरे में आराम से बात कर रहा हूँ।",
  en: "Hello, this is a clean and natural recording of my own voice. I am speaking clearly at my everyday pace in a quiet room so my vocal tone is captured accurately.",
};

const LORA_CHECKLIST = [
  {
    id: "hi_01",
    lang: "hi",
    estSec: 35,
    prompt:
      "नमस्ते, आज हम एक नई शुरुआत कर रहे हैं। सुबह की ताज़ी हवा और शांत वातावरण में हर काम आसानी से पूरा होता है।",
  },
  {
    id: "hi_02",
    lang: "hi",
    estSec: 40,
    prompt:
      "भारत में तकनीक बहुत तेज़ी से आगे बढ़ रही है। अब हर क्रिएटर अपनी आवाज़ में हिंदी और अंग्रेज़ी दोनों में पॉडकास्ट बना सकता है।",
  },
  {
    id: "hi_03",
    lang: "hi",
    estSec: 40,
    prompt:
      "आपकी कुल राशि एक लाख उनचास हज़ार पाँच सौ रुपये है। कृपया पंद्रह अगस्त दो हज़ार छब्बीस से पहले पुष्टि करें।",
  },
  {
    id: "hi_04",
    lang: "hi",
    estSec: 40,
    prompt:
      "क्या आपने कभी सोचा है कि सही उच्चारण और विराम किसी कहानी को कितना जीवंत बना देते हैं? धीरे-धीरे और स्पष्ट बोलना सबसे ज़रूरी है।",
  },
  {
    id: "en_01",
    lang: "en",
    estSec: 35,
    prompt:
      "Welcome to my studio. Speaking clearly with consistent microphone distance helps capture every natural nuance of my voice.",
  },
  {
    id: "en_02",
    lang: "en",
    estSec: 40,
    prompt:
      "Whether I am narrating a technical walkthrough, recording a voiceover, or reading news updates, keeping a calm and expressive cadence sounds completely authentic.",
  },
  {
    id: "en_03",
    lang: "en",
    estSec: 40,
    prompt:
      "Numbers, dates, and currency amounts like two lakh fifty thousand rupees or August fifteenth should flow naturally without robotic pauses.",
  },
  {
    id: "mix_01",
    lang: "hinglish",
    estSec: 40,
    prompt:
      "Dekho yaar, जब हम Hindi और English को naturally mix करते हैं, तो tone बिलकुल conversational और real लगनी चाहिए।",
  },
  {
    id: "mix_02",
    lang: "hinglish",
    estSec: 40,
    prompt:
      "आज की video में हम step-by-step देखेंगे कि open-source tools के साथ studio-grade voice cloning कैसे setup करें।",
  },
];

function slugifyVoice(name) {
  return String(name || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "_")
    .replace(/^[_-]+|[_-]+$/g, "")
    .slice(0, 48);
}

function formatTimeAgo(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function App() {
  const [user, setUser] = useState(null);
  const [authReady, setAuthReady] = useState(false);
  const [authError, setAuthError] = useState("");
  const [showOpenBrowserLink, setShowOpenBrowserLink] = useState(false);

  const [activeTab, setActiveTab] = useState("speak");
  const [banner, setBanner] = useState(null); // { type: 'info'|'success'|'error', text }

  // User data synced when signed in
  const [profiles, setProfiles] = useState([]);
  const [clips, setClips] = useState([]);
  const [generations, setGenerations] = useState([]);
  const [loraPlans, setLoraPlans] = useState([]);
  const [selectedProfileId, setSelectedProfileId] = useState("");

  // Speak Studio state
  const [scriptText, setScriptText] = useState(SAMPLE_SCRIPTS.hi);
  const [language, setLanguage] = useState("auto");
  const [engineChoice, setEngineChoice] = useState("auto");
  const [exaggeration, setExaggeration] = useState(0.5);
  const [cfgWeight, setCfgWeight] = useState(0.45);
  const [stylePrompt, setStylePrompt] = useState("");
  const [normPreview, setNormPreview] = useState(null);
  const [isNormalizing, setIsNormalizing] = useState(false);
  const [isSynthesizing, setIsSynthesizing] = useState(false);
  const [synthProgress, setSynthProgress] = useState("");
  const [generatedAudioUrl, setGeneratedAudioUrl] = useState("");
  const [generatedMeta, setGeneratedMeta] = useState(null);

  // Voice enrollment state
  const [newProfileName, setNewProfileName] = useState("My Voice");
  const [newProfileEngine, setNewProfileEngine] = useState("auto");
  const [newProfileStyle, setNewProfileStyle] = useState("");
  const [consentChecked, setConsentChecked] = useState(true);
  const [clipLang, setClipLang] = useState("hi");
  const [clipTranscript, setClipTranscript] = useState(REFERENCE_PROMPTS.hi);
  const [draftClip, setDraftClip] = useState(null);
  const [isRecording, setIsRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [isSavingVoice, setIsSavingVoice] = useState(false);

  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const recordTimerRef = useRef(null);
  const recordedChunksRef = useRef([]);

  // Direct Zero-Tunnel Colab GPU Relay state (kept strictly in tab session memory, never in DB)
  const [relayWorkerId, setRelayWorkerId] = useState("");
  const [relayWorkerSecret, setRelayWorkerSecret] = useState("");
  const [relayStatus, setRelayStatus] = useState(null);
  const [isCheckingRelay, setIsCheckingRelay] = useState(false);
  const [isStoppingGpu, setIsStoppingGpu] = useState(false);

  // Personal Agent API Key state (for Antigravity chat voiceover & Colab Secrets auto-link)
  const [agentKeyInfo, setAgentKeyInfo] = useState(null);
  const [freshAgentKey, setFreshAgentKey] = useState("");
  const [isManagingAgentKey, setIsManagingAgentKey] = useState(false);

  // External HTTPS GPU server state (RunPod / local machine; Bearer token kept strictly in memory!)
  const [gpuUrlInput, setGpuUrlInput] = useState("");
  const [gpuTokenInput, setGpuTokenInput] = useState("");
  const [gpuHealthResult, setGpuHealthResult] = useState(null);
  const [isCheckingGpu, setIsCheckingGpu] = useState(false);

  const colabNotebookUrl =
    "https://colab.research.google.com/github/Kanwardeep10/swar-clone-antigravity-plugin/blob/main/notebooks/colab_gpu_server.ipynb";
  const standaloneUrl = useMemo(() => getStandaloneBrowserUrl(), []);
  const liveMcpUrl = useMemo(() => {
    if (typeof window === "undefined") return "";
    return `${window.location.origin}/mcp`;
  }, []);

  // Redirect 127.0.0.1 -> localhost and support 1-click #workerId=...&workerSecret=... or #gpuUrl=... connect links
  useEffect(() => {
    ensureLocalhostRedirect();
    if (isEmbeddedPreview()) {
      setShowOpenBrowserLink(true);
    }
    if (typeof window === "undefined") return;

    const hash = window.location.hash || "";
    if (hash.includes("workerId=") && hash.includes("workerSecret=")) {
      const params = new URLSearchParams(hash.slice(1));
      const wid = (params.get("workerId") || "").trim();
      const wsec = (params.get("workerSecret") || "").trim();
      if (wid.length >= 8 && wsec.length >= 16) {
        setRelayWorkerId(wid);
        setRelayWorkerSecret(wsec);
        try {
          window.sessionStorage.setItem(
            "swar_relay_worker",
            JSON.stringify({ workerId: wid, workerSecret: wsec })
          );
        } catch {
          // Ignore storage restrictions
        }
        window.history.replaceState(null, "", window.location.pathname + window.location.search);
        setActiveTab("speak");
        setBanner({
          type: "info",
          text: "Colab GPU worker linked! Checking live connection...",
        });
        return;
      }
    }

    if (hash.includes("gpuUrl=")) {
      const params = new URLSearchParams(hash.slice(1));
      const hashUrl = (params.get("gpuUrl") || "").trim().replace(/\/+$/, "");
      const hashToken = (params.get("gpuToken") || "").trim();
      if (hashUrl.startsWith("https://")) {
        setGpuUrlInput(hashUrl);
        if (hashToken) setGpuTokenInput(hashToken);
        window.history.replaceState(null, "", window.location.pathname + window.location.search);
        setBanner({
          type: "success",
          text: "External GPU voice engine linked! Verifying live connection...",
        });
        const healthHeaders = { Accept: "application/json" };
        if (hashToken) healthHeaders.Authorization = `Bearer ${hashToken}`;
        fetch(`${hashUrl}/health`, { method: "GET", headers: healthHeaders })
          .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
          .then((info) => {
            setGpuHealthResult({ connected: true, gpuUrl: hashUrl, info });
            const gpuLabel = info?.hardware?.gpu_name ? ` (${info.hardware.gpu_name})` : "";
            setBanner({
              type: "success",
              text: `GPU voice engine is live${gpuLabel}! Click 'Generate in My Cloned Voice' to hear your real voice.`,
            });
          })
          .catch(() => {
            setBanner({
              type: "success",
              text: "GPU voice engine linked! Select your enrolled voice profile and click 'Generate in My Cloned Voice'.",
            });
          });
        return;
      }
    }

    // Restore tab-scoped Colab worker session across page reloads
    try {
      const saved = window.sessionStorage.getItem("swar_relay_worker");
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed?.workerId && parsed?.workerSecret) {
          setRelayWorkerId(String(parsed.workerId));
          setRelayWorkerSecret(String(parsed.workerSecret));
        }
      }
    } catch {
      // Ignore malformed storage
    }
  }, []);

  // Auth state & strictly gated scoped listeners
  useEffect(() => {
    let unsubProfiles = null;
    let unsubClips = null;
    let unsubGens = null;
    let unsubLora = null;

    const cleanupListeners = () => {
      unsubProfiles?.();
      unsubClips?.();
      unsubGens?.();
      unsubLora?.();
      unsubProfiles = null;
      unsubClips = null;
      unsubGens = null;
      unsubLora = null;
    };

    const unsubAuth = onAuthStateChanged(auth, (currentUser) => {
      cleanupListeners();
      setUser(currentUser);
      setAuthReady(true);

      if (!currentUser) {
        setProfiles([]);
        setClips([]);
        setGenerations([]);
        setLoraPlans([]);
        setSelectedProfileId("");
        return;
      }

      const uid = currentUser.uid;

      unsubProfiles = onSnapshot(
        query(collection(db, "voiceProfiles"), where("ownerId", "==", uid)),
        (snap) => {
          const items = snap.docs
            .map((d) => ({ id: d.id, ...d.data() }))
            .sort((a, b) => String(b.updatedAt || "").localeCompare(String(a.updatedAt || "")));
          setProfiles(items);
          setSelectedProfileId((prev) => {
            if (prev && items.some((p) => p.id === prev)) return prev;
            return items[0]?.id || "";
          });
        },
        (err) => {
          try {
            handleFirestoreError(err, OperationType.LIST, "voiceProfiles");
          } catch (e) {
            setBanner({ type: "error", text: e.message });
          }
        }
      );

      unsubClips = onSnapshot(
        query(collection(db, "voiceClips"), where("ownerId", "==", uid)),
        (snap) => {
          setClips(snap.docs.map((d) => ({ id: d.id, ...d.data() })));
        },
        (err) => {
          try {
            handleFirestoreError(err, OperationType.LIST, "voiceClips");
          } catch (e) {
            setBanner({ type: "error", text: e.message });
          }
        }
      );

      unsubGens = onSnapshot(
        query(collection(db, "speechGenerations"), where("ownerId", "==", uid)),
        (snap) => {
          const items = snap.docs
            .map((d) => ({ id: d.id, ...d.data() }))
            .sort((a, b) => String(b.createdAt || "").localeCompare(String(a.createdAt || "")));
          setGenerations(items);
        },
        (err) => {
          try {
            handleFirestoreError(err, OperationType.LIST, "speechGenerations");
          } catch (e) {
            setBanner({ type: "error", text: e.message });
          }
        }
      );

      unsubLora = onSnapshot(
        query(collection(db, "loraPlans"), where("ownerId", "==", uid)),
        (snap) => {
          setLoraPlans(snap.docs.map((d) => ({ id: d.id, ...d.data() })));
        },
        (err) => {
          try {
            handleFirestoreError(err, OperationType.LIST, "loraPlans");
          } catch (e) {
            setBanner({ type: "error", text: e.message });
          }
        }
      );
    });

    return () => {
      cleanupListeners();
      unsubAuth();
    };
  }, []);

  async function refreshRelayStatus(wid, wsec, activeUser, showBanner = true) {
    if (!activeUser) return null;
    setIsCheckingRelay(true);
    try {
      const idToken = await activeUser.getIdToken();
      let res;
      if (wid && wsec) {
        res = await fetch("/api/relay/status", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${idToken}`,
          },
          body: JSON.stringify({ workerId: wid, workerSecret: wsec }),
        });
      } else {
        res = await fetch("/api/relay/active", {
          method: "GET",
          headers: {
            Accept: "application/json",
            Authorization: `Bearer ${idToken}`,
          },
        });
      }
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Could not check GPU worker status.");
      }
      setRelayStatus(data);
      if (showBanner) {
        if (data.connected) {
          setBanner({
            type: "success",
            text: `Colab GPU connected (${data.gpuName || "GPU"} · ${data.engine || "voxcpm2"})! Click 'Generate in My Cloned Voice' to hear your real voice.`,
          });
        } else {
          setBanner({
            type: "info",
            text: "Colab GPU worker is not active yet. Check that Cell 3 is running in Colab, then click Refresh Status.",
          });
        }
      }
      return data;
    } catch (err) {
      setRelayStatus({ connected: false, reason: err?.message || "Connection check failed." });
      if (showBanner) {
        setBanner({ type: "error", text: err?.message || "Could not verify Colab GPU worker." });
      }
      return null;
    } finally {
      setIsCheckingRelay(false);
    }
  }

  async function loadAgentKeyAndActiveWorker(activeUser) {
    if (!activeUser) {
      setAgentKeyInfo(null);
      setFreshAgentKey("");
      return;
    }
    try {
      const idToken = await activeUser.getIdToken();
      const res = await fetch("/api/agent-key", {
        method: "GET",
        headers: { Accept: "application/json", Authorization: `Bearer ${idToken}` },
      });
      if (!res.ok) return;
      const data = await res.json();
      setAgentKeyInfo({
        hasKey: Boolean(data.hasKey),
        prefix: data.prefix || "",
        createdAt: data.createdAt || "",
      });
      if (data.activeWorker?.connected && !(relayWorkerId && relayWorkerSecret)) {
        setRelayStatus(data.activeWorker);
      }
    } catch {
      // Non-fatal background check
    }
  }

  async function handleGenerateAgentKey() {
    const activeUser = await requireSignedInUser();
    if (!activeUser) return;
    setIsManagingAgentKey(true);
    setBanner(null);
    try {
      const idToken = await activeUser.getIdToken();
      const res = await fetch("/api/agent-key", {
        method: "POST",
        headers: { Authorization: `Bearer ${idToken}` },
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Could not generate Agent API key.");
      setFreshAgentKey(data.apiKey);
      setAgentKeyInfo({
        hasKey: true,
        prefix: data.prefix,
        createdAt: data.createdAt,
      });
      setBanner({
        type: "success",
        text: "Personal Agent API key generated! Copy it now — for security, it is shown only once.",
      });
    } catch (err) {
      setBanner({ type: "error", text: err?.message || "Failed to generate API key." });
    } finally {
      setIsManagingAgentKey(false);
    }
  }

  async function handleRevokeAgentKey() {
    const activeUser = await requireSignedInUser();
    if (!activeUser) return;
    setIsManagingAgentKey(true);
    setBanner(null);
    try {
      const idToken = await activeUser.getIdToken();
      const res = await fetch("/api/agent-key", {
        method: "DELETE",
        headers: { Authorization: `Bearer ${idToken}` },
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.error || "Could not revoke Agent API key.");
      }
      setFreshAgentKey("");
      setAgentKeyInfo({ hasKey: false, prefix: "", createdAt: "" });
      setBanner({ type: "info", text: "Personal Agent API key revoked." });
    } catch (err) {
      setBanner({ type: "error", text: err?.message || "Failed to revoke API key." });
    } finally {
      setIsManagingAgentKey(false);
    }
  }

  async function handleStopColabGpu() {
    const activeUser = await requireSignedInUser();
    if (!activeUser) return;
    setIsStoppingGpu(true);
    setBanner(null);
    try {
      const idToken = await activeUser.getIdToken();
      const res = await fetch("/api/relay/disconnect", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${idToken}`,
        },
        body: JSON.stringify({
          workerId: relayWorkerId || undefined,
          workerSecret: relayWorkerSecret || undefined,
          reason: "Stopped from Swar Clone Studio",
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Could not stop Colab GPU.");
      setRelayWorkerId("");
      setRelayWorkerSecret("");
      setRelayStatus(null);
      try {
        window.sessionStorage.removeItem("swar_relay_worker");
      } catch {
        // Ignore
      }
      setBanner({
        type: "success",
        text: data.message || "Shutdown signal sent! Colab will release your GPU shortly.",
      });
    } catch (err) {
      setBanner({ type: "error", text: err?.message || "Failed to send stop signal." });
    } finally {
      setIsStoppingGpu(false);
    }
  }

  function handleDisconnectRelay() {
    setRelayWorkerId("");
    setRelayWorkerSecret("");
    setRelayStatus(null);
    try {
      window.sessionStorage.removeItem("swar_relay_worker");
    } catch {
      // Ignore
    }
    setBanner({ type: "info", text: "Unlinked Colab GPU session from this browser tab." });
  }

  useEffect(() => {
    if (!user) {
      setAgentKeyInfo(null);
      setFreshAgentKey("");
      return;
    }
    loadAgentKeyAndActiveWorker(user);
    if (relayWorkerId && relayWorkerSecret) {
      refreshRelayStatus(relayWorkerId, relayWorkerSecret, user, true);
    }
  }, [user, relayWorkerId, relayWorkerSecret]);

  const hasRelayWorker = Boolean((relayWorkerId && relayWorkerSecret) || relayStatus?.connected);

  const selectedProfile = useMemo(
    () => profiles.find((p) => p.id === selectedProfileId) || null,
    [profiles, selectedProfileId]
  );

  useEffect(() => {
    if (selectedProfile?.remoteGpuUrl && !gpuUrlInput) {
      setGpuUrlInput(selectedProfile.remoteGpuUrl);
    }
  }, [selectedProfile, gpuUrlInput]);

  const selectedProfileClips = useMemo(
    () => clips.filter((c) => c.profileId === selectedProfileId),
    [clips, selectedProfileId]
  );

  const enrolledClipUrls = useMemo(() => {
    const map = {};
    for (const c of selectedProfileClips) {
      if (c.audioBase64) {
        map[c.id] = base64WavToObjectUrl(c.audioBase64, c.mimeType || "audio/wav");
      }
    }
    return map;
  }, [selectedProfileClips]);

  useEffect(() => {
    return () => {
      Object.values(enrolledClipUrls).forEach((u) => URL.revokeObjectURL(u));
    };
  }, [enrolledClipUrls]);

  const selectedLoraPlan = useMemo(
    () => loraPlans.find((lp) => lp.profileId === selectedProfileId) || null,
    [loraPlans, selectedProfileId]
  );

  // Live normalization preview (debounced)
  useEffect(() => {
    if (!scriptText.trim()) {
      setNormPreview(null);
      return;
    }
    const t = setTimeout(async () => {
      setIsNormalizing(true);
      try {
        const res = await fetch("/api/normalize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: scriptText, language }),
        });
        if (res.ok) {
          setNormPreview(await res.json());
        }
      } catch {
        // Ignore transient network hiccups during typing
      } finally {
        setIsNormalizing(false);
      }
    }, 280);
    return () => clearTimeout(t);
  }, [scriptText, language]);

  async function requireSignedInUser() {
    if (auth.currentUser) return auth.currentUser;
    setAuthError("");
    try {
      const signedIn = await signInWithGoogle();
      return signedIn;
    } catch (err) {
      if (isPopupFallbackError(err)) {
        setShowOpenBrowserLink(true);
        setAuthError(
          "Sign-in popup was blocked or closed. Open the studio in a full browser tab to sign in with Google."
        );
      } else {
        setAuthError(err?.message || "Google Sign-In failed.");
      }
      return null;
    }
  }

  async function handleSignInClick() {
    await requireSignedInUser();
  }

  async function handleSignOutClick() {
    await signOutUser();
    setBanner({ type: "info", text: "Signed out." });
  }

  async function handleCreateProfile(e) {
    e.preventDefault();
    if (!consentChecked) {
      setBanner({
        type: "error",
        text: "Please confirm you are cloning your own voice or have explicit permission.",
      });
      return;
    }
    const cleanName = newProfileName.trim().slice(0, 80);
    const slug = slugifyVoice(cleanName);
    if (!cleanName || !slug) {
      setBanner({ type: "error", text: "Enter a valid voice name using letters or numbers." });
      return;
    }

    const activeUser = await requireSignedInUser();
    if (!activeUser) return;

    setIsSavingVoice(true);
    try {
      const now = new Date().toISOString();
      const docRef = await addDoc(collection(db, "voiceProfiles"), {
        ownerId: activeUser.uid,
        voiceSlug: slug,
        displayName: cleanName,
        preferredEngine: newProfileEngine,
        styleNotes: newProfileStyle.trim().slice(0, 240),
        consentConfirmed: true,
        hasHiClip: false,
        hasEnClip: false,
        remoteGpuUrl: gpuUrlInput.trim().slice(0, 300),
        createdAt: now,
        updatedAt: now,
      });
      setSelectedProfileId(docRef.id);
      setBanner({
        type: "success",
        text: `Voice profile "${cleanName}" created. Record or upload your Hindi & English clips below.`,
      });
    } catch (err) {
      try {
        handleFirestoreError(err, OperationType.CREATE, "voiceProfiles");
      } catch (wrapped) {
        setBanner({ type: "error", text: wrapped.message });
      }
    } finally {
      setIsSavingVoice(false);
    }
  }

  async function handleDeleteProfile(profileId) {
    if (!auth.currentUser) return;
    try {
      const relatedClips = clips.filter((c) => c.profileId === profileId);
      for (const c of relatedClips) {
        await deleteDoc(doc(db, "voiceClips", c.id));
      }
      await deleteDoc(doc(db, "voiceProfiles", profileId));
      setBanner({ type: "info", text: "Voice profile deleted." });
    } catch (err) {
      try {
        handleFirestoreError(err, OperationType.DELETE, `voiceProfiles/${profileId}`);
      } catch (wrapped) {
        setBanner({ type: "error", text: wrapped.message });
      }
    }
  }

  async function startRecording() {
    setBanner(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      mediaStreamRef.current = stream;
      recordedChunksRef.current = [];
      const recorder = new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) recordedChunksRef.current.push(ev.data);
      };
      recorder.onstop = async () => {
        clearInterval(recordTimerRef.current);
        mediaStreamRef.current?.getTracks().forEach((t) => t.stop());
        const blob = new Blob(recordedChunksRef.current, { type: recorder.mimeType || "audio/webm" });
        try {
          const processed = await processReferenceBlob(blob);
          setDraftClip(processed);
        } catch (err) {
          setBanner({ type: "error", text: `Could not process recording: ${err.message}` });
        }
      };

      recorder.start();
      setIsRecording(true);
      setRecordSeconds(0);
      recordTimerRef.current = setInterval(() => {
        setRecordSeconds((s) => {
          if (s >= 14) {
            stopRecording();
            return 15;
          }
          return s + 1;
        });
      }, 1000);
    } catch (err) {
      setBanner({
        type: "error",
        text: `Microphone access denied or unavailable (${err.message}). You can upload a WAV/MP3 file instead.`,
      });
    }
  }

  function stopRecording() {
    setIsRecording(false);
    clearInterval(recordTimerRef.current);
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
  }

  async function handleFileUpload(ev) {
    const file = ev.target.files?.[0];
    if (!file) return;
    setBanner(null);
    try {
      const processed = await processReferenceBlob(file);
      setDraftClip(processed);
    } catch (err) {
      setBanner({
        type: "error",
        text: `Failed to decode audio file: ${err.message}`,
      });
    }
  }

  async function handleSaveClip() {
    if (!draftClip) {
      setBanner({ type: "error", text: "Record or upload an audio clip first." });
      return;
    }
    const activeUser = await requireSignedInUser();
    if (!activeUser) return;

    setIsSavingVoice(true);
    try {
      let targetProfileId = selectedProfileId;
      const now = new Date().toISOString();

      if (!targetProfileId) {
        const cleanName = newProfileName.trim().slice(0, 80) || "My Voice";
        const slug = slugifyVoice(cleanName) || "my_voice";
        const created = await addDoc(collection(db, "voiceProfiles"), {
          ownerId: activeUser.uid,
          voiceSlug: slug,
          displayName: cleanName,
          preferredEngine: newProfileEngine,
          styleNotes: newProfileStyle.trim().slice(0, 240),
          consentConfirmed: true,
          hasHiClip: clipLang === "hi",
          hasEnClip: clipLang === "en",
          remoteGpuUrl: gpuUrlInput.trim().slice(0, 300),
          createdAt: now,
          updatedAt: now,
        });
        targetProfileId = created.id;
        setSelectedProfileId(created.id);
      }

      const clipDocId = `${targetProfileId}_${clipLang}`;
      const existingClip = clips.find((c) => c.id === clipDocId);
      await setDoc(doc(db, "voiceClips", clipDocId), {
        ownerId: activeUser.uid,
        profileId: targetProfileId,
        language: clipLang,
        transcript: clipTranscript.trim().slice(0, 1200),
        durationSec: draftClip.durationSec,
        sampleRate: draftClip.sampleRate,
        rmsDbfs: draftClip.rmsDbfs,
        peakDbfs: draftClip.peakDbfs,
        clippingRatio: draftClip.clippingRatio,
        silenceRatio: draftClip.silenceRatio,
        qualityPassed: draftClip.qualityPassed,
        mimeType: draftClip.mimeType,
        audioBase64: draftClip.audioBase64,
        createdAt: existingClip?.createdAt || now,
        updatedAt: now,
      });

      const profUpdates = {
        updatedAt: now,
        ...(clipLang === "hi" ? { hasHiClip: true } : { hasEnClip: true }),
      };
      await updateDoc(doc(db, "voiceProfiles", targetProfileId), profUpdates);

      setDraftClip(null);
      setBanner({
        type: "success",
        text: `Saved ${clipLang === "hi" ? "Hindi" : "English"} reference clip (${draftClip.durationSec}s) to your voice profile.`,
      });
    } catch (err) {
      try {
        handleFirestoreError(err, OperationType.WRITE, "voiceClips");
      } catch (wrapped) {
        setBanner({ type: "error", text: wrapped.message });
      }
    } finally {
      setIsSavingVoice(false);
    }
  }

  function playBrowserSpeechPreview(text, lang) {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setBanner({ type: "error", text: "Browser speech preview is unavailable on this device." });
      return;
    }
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = lang === "en" ? "en-IN" : "hi-IN";
    utter.rate = 0.96;
    window.speechSynthesis.speak(utter);
  }

  async function handleGenerateSpeech() {
    if (!scriptText.trim()) {
      setBanner({ type: "error", text: "Enter Hindi, English, or Hinglish text first." });
      return;
    }
    const activeUser = await requireSignedInUser();
    if (!activeUser) return;

    setIsSynthesizing(true);
    setBanner(null);

    try {
      // Ensure normalized text is fresh
      let norm = normPreview;
      if (!norm || norm.originalText !== scriptText.trim()) {
        const nr = await fetch("/api/normalize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: scriptText, language }),
        });
        norm = await nr.json();
        setNormPreview(norm);
      }

      const activeGpuUrl = gpuUrlInput.trim() || selectedProfile?.remoteGpuUrl || "";
      const hasEnrolledClip = selectedProfileClips.length > 0;
      let status = "previewed";
      let usedEngine = "normalized_preview";

      if (selectedProfile && hasEnrolledClip && hasRelayWorker) {
        // Priority 1: Zero-Tunnel Direct GPU Relay (same-origin HTTPS, zero CORS or tunnel stalls!)
        setSynthProgress("Sending script to Colab GPU...");
        const idToken = await activeUser.getIdToken();
        const relayAuthHeaders = {
          Authorization: `Bearer ${idToken}`,
        };

        const submitRes = await fetch("/api/relay/jobs", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...relayAuthHeaders,
          },
          body: JSON.stringify({
            ...(relayWorkerId && relayWorkerSecret
              ? { workerId: relayWorkerId, workerSecret: relayWorkerSecret }
              : { useActiveWorker: true }),
            profileId: selectedProfile.id,
            text: scriptText,
            language,
            engine: engineChoice,
            exaggeration,
            cfgWeight,
            stylePrompt,
          }),
        });
        const submitData = await submitRes.json();
        if (!submitRes.ok) {
          if (submitRes.status === 404 || submitRes.status === 503) {
            setRelayStatus({ connected: false, reason: submitData.error });
          }
          throw new Error(submitData.error || "Failed to send job to Colab GPU.");
        }

        const relayJobId = submitData.jobId;
        setSynthProgress(
          `Synthesizing on GPU (chunk 1/${submitData.totalChunks || 1})...`
        );

        const pollDeadline = Date.now() + 240000;
        let finalJob = null;
        let consecutivePollErrors = 0;

        while (Date.now() < pollDeadline) {
          await new Promise((r) => setTimeout(r, 1500));
          try {
            const pollRes = await fetch(`/api/relay/jobs/${relayJobId}`, {
              method: "GET",
              headers: { Accept: "application/json", ...relayAuthHeaders },
            });
            const jobInfo = await pollRes.json();
            if (!pollRes.ok) {
              throw new Error(jobInfo.error || `Job check returned HTTP ${pollRes.status}`);
            }
            consecutivePollErrors = 0;

            if (jobInfo.status === "completed") {
              finalJob = jobInfo;
              break;
            }
            if (jobInfo.status === "failed") {
              throw new Error(jobInfo.error || "Voice synthesis failed on Colab GPU.");
            }
            const secs = Math.round(Number(jobInfo.elapsedSec || 0));
            setSynthProgress(`${jobInfo.stage || "Cloning on GPU"} (${secs}s)...`);
          } catch (pollErr) {
            if (pollErr instanceof TypeError && consecutivePollErrors < 4) {
              consecutivePollErrors += 1;
              continue;
            }
            throw pollErr;
          }
        }

        if (!finalJob) {
          throw new Error(
            "GPU synthesis timed out after 4 minutes. Try a shorter script or check your Colab tab."
          );
        }

        setSynthProgress("Loading cloned audio...");
        const audioRes = await fetch(`/api/relay/jobs/${relayJobId}/audio`, {
          method: "GET",
          headers: {
            Accept: "audio/wav, audio/mpeg, */*",
            ...relayAuthHeaders,
          },
        });
        if (!audioRes.ok) {
          throw new Error(`Failed to load cloned audio (HTTP ${audioRes.status}).`);
        }
        const audioBlob = await audioRes.blob();
        const audioUrl = URL.createObjectURL(audioBlob);

        if (generatedAudioUrl) URL.revokeObjectURL(generatedAudioUrl);
        setGeneratedAudioUrl(audioUrl);
        setGeneratedMeta({
          sampleRate: Number(finalJob.sampleRate || 48000),
          durationSec: Number(finalJob.durationSec || 0),
          engineUsed: String(finalJob.engineUsed || engineChoice),
          referenceClipLanguage: finalJob.referenceClipLanguage || "en",
        });
        status = "synthesized";
        usedEngine = String(finalJob.engineUsed || engineChoice);
        setBanner({
          type: "success",
          text: `Generated ${finalJob.durationSec}s of cloned audio using ${usedEngine} (${finalJob.referenceClipLanguage === "hi" ? "Hindi" : "English"} reference clip).`,
        });
      } else if (selectedProfile && hasEnrolledClip && activeGpuUrl) {
        const cleanGpuUrl = activeGpuUrl.replace(/\/+$/, "");
        const preferredClipLang = norm.targetLanguage === "en" ? "en" : "hi";
        const hiClip = selectedProfileClips.find((c) => c.language === "hi") || null;
        const enClip = selectedProfileClips.find((c) => c.language === "en") || null;
        const chosenClip = preferredClipLang === "en" ? enClip || hiClip : hiClip || enClip;

        let synthData = null;
        let audioObjectUrl = "";
        let shouldFallbackToProxy = false;

        if (chosenClip?.audioBase64 && cleanGpuUrl.startsWith("https://")) {
          const directHeaders = {
            "Content-Type": "application/json",
            Accept: "application/json",
          };
          const authOnlyHeaders = { Accept: "application/json" };
          if (gpuTokenInput.trim()) {
            directHeaders.Authorization = `Bearer ${gpuTokenInput.trim()}`;
            authOnlyHeaders.Authorization = `Bearer ${gpuTokenInput.trim()}`;
          }
          const clonePayload = {
            text: norm.normalizedText,
            language: norm.targetLanguage,
            voice_id: selectedProfile.voiceSlug || selectedProfile.id,
            engine:
              engineChoice === "auto"
                ? selectedProfile.preferredEngine || "auto"
                : engineChoice,
            ref_audio_b64: chosenClip.audioBase64,
            ref_text: chosenClip.transcript || "",
            ref_language: chosenClip.language || preferredClipLang,
            exaggeration: Math.max(0, Math.min(1, exaggeration)),
            cfg_weight: Math.max(0, Math.min(1, cfgWeight)),
            style_prompt: stylePrompt.trim() || selectedProfile.styleNotes || "",
            normalize: false,
            return_json: true,
          };

          let useLegacySyncSpeak = false;
          setSynthProgress("Submitting job to GPU...");
          try {
            // 1. Submit async job (with 25s guard so stalled external tunnels never hang forever)
            const submitCtrl = new AbortController();
            const submitTimer = setTimeout(() => submitCtrl.abort(), 25000);
            let submitRes;
            try {
              submitRes = await fetch(`${cleanGpuUrl}/v1/clone/jobs`, {
                method: "POST",
                headers: directHeaders,
                body: JSON.stringify(clonePayload),
                signal: submitCtrl.signal,
              });
            } finally {
              clearTimeout(submitTimer);
            }

            if (submitRes.status === 404) {
              useLegacySyncSpeak = true;
            } else if (!submitRes.ok) {
              const detail = await submitRes.text();
              throw new Error(
                `GPU engine returned HTTP ${submitRes.status}: ${detail.slice(0, 300)}`
              );
            } else {
              const { job_id: jobId, total_chunks: totalChunks } = await submitRes.json();
              setSynthProgress(
                `Cloning on GPU (chunk 1/${totalChunks || 1})...`
              );

              // 2. Poll lightweight status every 2s (up to 4 minutes total)
              const pollDeadline = Date.now() + 240000;
              let finalJob = null;
              let consecutivePollErrors = 0;

              while (Date.now() < pollDeadline) {
                await new Promise((r) => setTimeout(r, 2000));
                try {
                  const pollRes = await fetch(`${cleanGpuUrl}/v1/clone/jobs/${jobId}`, {
                    method: "GET",
                    headers: authOnlyHeaders,
                  });
                  if (!pollRes.ok) {
                    const detail = await pollRes.text();
                    throw new Error(`GPU job check returned HTTP ${pollRes.status}: ${detail.slice(0, 200)}`);
                  }
                  const jobInfo = await pollRes.json();
                  consecutivePollErrors = 0;

                  if (jobInfo.status === "completed") {
                    finalJob = jobInfo;
                    break;
                  }
                  if (jobInfo.status === "failed") {
                    throw new Error(jobInfo.error || "Voice synthesis failed on GPU.");
                  }
                  const secs = Math.round(Number(jobInfo.elapsed_sec || 0));
                  setSynthProgress(
                    `${jobInfo.stage || "Cloning on GPU"} (${secs}s)...`
                  );
                } catch (pollErr) {
                  if (pollErr instanceof TypeError && consecutivePollErrors < 4) {
                    consecutivePollErrors += 1;
                    continue;
                  }
                  throw pollErr;
                }
              }

              if (!finalJob) {
                throw new Error(
                  "GPU synthesis timed out after 4 minutes. Try a shorter script or check your Colab tab."
                );
              }

              // 3. Download raw binary WAV directly (no base64 bloat)
              setSynthProgress("Downloading cloned audio...");
              const audioRes = await fetch(`${cleanGpuUrl}/v1/clone/jobs/${jobId}/audio`, {
                method: "GET",
                headers: {
                  ...authOnlyHeaders,
                  Accept: "audio/wav, audio/mpeg, */*",
                },
              });
              if (!audioRes.ok) {
                throw new Error(`Failed to download generated audio (HTTP ${audioRes.status}).`);
              }
              const audioBlob = await audioRes.blob();
              audioObjectUrl = URL.createObjectURL(audioBlob);
              synthData = {
                mimeType: finalJob.mime_type || "audio/wav",
                sampleRate: Number(finalJob.sample_rate || 24000),
                durationSec: Number(finalJob.duration_sec || 0),
                engineUsed: String(finalJob.engine || engineChoice),
                referenceClipLanguage:
                  finalJob.reference_clip_language || chosenClip.language || preferredClipLang,
              };
            }

            if (useLegacySyncSpeak) {
              setSynthProgress("Cloning Your Voice on GPU...");
              const controller = new AbortController();
              const timer = setTimeout(() => controller.abort(), 180000);
              try {
                const directRes = await fetch(`${cleanGpuUrl}/v1/clone/speak`, {
                  method: "POST",
                  headers: directHeaders,
                  body: JSON.stringify(clonePayload),
                  signal: controller.signal,
                });
                if (!directRes.ok) {
                  const detail = await directRes.text();
                  throw new Error(
                    `GPU engine returned HTTP ${directRes.status}: ${detail.slice(0, 300)}`
                  );
                }
                const directJson = await directRes.json();
                synthData = {
                  audioBase64: directJson.audio_b64,
                  mimeType: "audio/wav",
                  sampleRate: Number(directJson.sample_rate || 24000),
                  durationSec: Number(directJson.duration_sec || 0),
                  engineUsed: String(directJson.engine || engineChoice),
                  referenceClipLanguage: chosenClip.language || preferredClipLang,
                };
              } finally {
                clearTimeout(timer);
              }
            }
          } catch (directErr) {
            if (directErr?.name === "AbortError") {
              throw new Error(
                "GPU synthesis timed out. Re-run Colab Cell 4 to enable the new async job queue for long scripts."
              );
            }
            if (directErr instanceof TypeError) {
              shouldFallbackToProxy = true;
            } else {
              throw directErr;
            }
          }
        } else {
          shouldFallbackToProxy = true;
        }

        if (shouldFallbackToProxy) {
          setSynthProgress("Cloning Your Voice on GPU...");
          const idToken = await activeUser.getIdToken();
          const headers = {
            "Content-Type": "application/json",
            Authorization: `Bearer ${idToken}`,
          };
          if (gpuTokenInput.trim()) {
            headers["X-GPU-Token"] = gpuTokenInput.trim();
          }
          const synthRes = await fetch("/api/synthesize", {
            method: "POST",
            headers,
            body: JSON.stringify({
              profileId: selectedProfile.id,
              text: scriptText,
              language,
              engine: engineChoice,
              exaggeration,
              cfgWeight,
              stylePrompt,
              gpuUrl: cleanGpuUrl,
            }),
          });
          const proxyData = await synthRes.json();
          if (!synthRes.ok) {
            throw new Error(proxyData.error || "Voice synthesis failed.");
          }
          synthData = proxyData;
        }

        if (generatedAudioUrl) URL.revokeObjectURL(generatedAudioUrl);
        const audioUrl =
          audioObjectUrl || base64WavToObjectUrl(synthData.audioBase64, synthData.mimeType);
        setGeneratedAudioUrl(audioUrl);
        setGeneratedMeta({
          sampleRate: synthData.sampleRate,
          durationSec: synthData.durationSec,
          engineUsed: synthData.engineUsed,
          referenceClipLanguage: synthData.referenceClipLanguage,
        });
        status = "synthesized";
        usedEngine = synthData.engineUsed || engineChoice;
        setBanner({
          type: "success",
          text: `Generated ${synthData.durationSec}s of cloned audio using ${usedEngine} (${synthData.referenceClipLanguage === "hi" ? "Hindi" : "English"} reference clip).`,
        });
      } else {
        // Never play generic browser OS TTS as if it were the user's cloned voice
        if (!selectedProfile || !hasEnrolledClip) {
          setActiveTab("voices");
          setBanner({
            type: "error",
            text: "Enroll at least one clean 6–14s Hindi or English recording of your voice in 'My Voices' first.",
          });
          return;
        }
        setActiveTab("connect");
        setBanner({
          type: "info",
          text: "No GPU voice-cloning engine connected yet — click 'Launch Free Colab GPU' (takes ~2 min, $0) to run VoxCPM2 / Chatterbox on your real voice clip. Your script was saved to history.",
        });
      }

      // Persist generation record
      await addDoc(collection(db, "speechGenerations"), {
        ownerId: activeUser.uid,
        profileId: selectedProfile?.id || "unassigned",
        voiceName: selectedProfile?.displayName || "Preview Script",
        originalText: norm.originalText.slice(0, 4000),
        normalizedText: norm.normalizedText.slice(0, 6000),
        detectedLanguage: norm.detectedLanguage,
        targetLanguage: norm.targetLanguage,
        chunksCount: norm.chunks.length,
        engineUsed: usedEngine,
        exaggeration,
        cfgWeight,
        stylePrompt: stylePrompt.trim().slice(0, 200),
        status,
        createdAt: new Date().toISOString(),
      });
    } catch (err) {
      setBanner({ type: "error", text: err?.message || "Generation failed." });
    } finally {
      setIsSynthesizing(false);
      setSynthProgress("");
    }
  }

  async function handleSaveGpuUrl() {
    const activeUser = await requireSignedInUser();
    if (!activeUser) return;

    const cleanUrl = gpuUrlInput.trim().replace(/\/+$/, "");
    if (!cleanUrl.startsWith("https://")) {
      setBanner({ type: "error", text: "Enter a valid https:// GPU server URL (e.g., from Colab Cloudflare Tunnel)." });
      return;
    }

    setIsCheckingGpu(true);
    setBanner(null);
    try {
      let data = null;
      let fallbackToProxy = false;

      const directHeaders = { Accept: "application/json" };
      if (gpuTokenInput.trim()) directHeaders.Authorization = `Bearer ${gpuTokenInput.trim()}`;
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 12000);
      try {
        const directRes = await fetch(`${cleanUrl}/health`, {
          method: "GET",
          headers: directHeaders,
          signal: controller.signal,
        });
        if (!directRes.ok) {
          throw new Error(`GPU server returned HTTP ${directRes.status}`);
        }
        const info = await directRes.json();
        data = { connected: true, gpuUrl: cleanUrl, info };
      } catch (directErr) {
        if (directErr instanceof TypeError) {
          fallbackToProxy = true;
        } else {
          throw directErr;
        }
      } finally {
        clearTimeout(timer);
      }

      if (fallbackToProxy) {
        const idToken = await activeUser.getIdToken();
        const headers = {
          "Content-Type": "application/json",
          Authorization: `Bearer ${idToken}`,
        };
        if (gpuTokenInput.trim()) headers["X-GPU-Token"] = gpuTokenInput.trim();

        const res = await fetch("/api/gpu/health", {
          method: "POST",
          headers,
          body: JSON.stringify({ gpuUrl: cleanUrl }),
        });
        const proxyData = await res.json();
        if (!res.ok) {
          throw new Error(proxyData.error || "Could not reach GPU server.");
        }
        data = proxyData;
      }

      setGpuHealthResult(data);

      if (selectedProfile) {
        await updateDoc(doc(db, "voiceProfiles", selectedProfile.id), {
          remoteGpuUrl: cleanUrl.slice(0, 300),
          updatedAt: new Date().toISOString(),
        });
      }
      setBanner({
        type: "success",
        text: `Connected to GPU engine at ${cleanUrl}! You can now generate cloned speech directly from Speak Studio.`,
      });
    } catch (err) {
      setGpuHealthResult(null);
      setBanner({ type: "error", text: err.message });
    } finally {
      setIsCheckingGpu(false);
    }
  }

  async function toggleLoraPrompt(promptItem) {
    const activeUser = await requireSignedInUser();
    if (!activeUser) return;

    const profileId = selectedProfile?.id || "default_voice";
    const planDocId = `${activeUser.uid}_${profileId}`;
    const existing = selectedLoraPlan || loraPlans.find((p) => p.id === planDocId);
    const prevIds = Array.isArray(existing?.completedPromptIds) ? existing.completedPromptIds : [];
    const exists = prevIds.includes(promptItem.id);
    const nextIds = exists
      ? prevIds.filter((x) => x !== promptItem.id)
      : [...prevIds, promptItem.id];

    const totalSec = LORA_CHECKLIST.filter((item) => nextIds.includes(item.id)).reduce(
      (sum, item) => sum + item.estSec,
      0
    );

    try {
      await setDoc(doc(db, "loraPlans", planDocId), {
        ownerId: activeUser.uid,
        profileId,
        targetEngine: existing?.targetEngine || "voxcpm2",
        completedPromptIds: nextIds,
        totalSecondsRecorded: totalSec,
        notes: existing?.notes || "",
        updatedAt: new Date().toISOString(),
      });
    } catch (err) {
      try {
        handleFirestoreError(err, OperationType.WRITE, `loraPlans/${planDocId}`);
      } catch (wrapped) {
        setBanner({ type: "error", text: wrapped.message });
      }
    }
  }

  function downloadLoraYaml() {
    const slug = selectedProfile?.voiceSlug || "my_voice";
    const yaml = `# VoxCPM2 LoRA fine-tuning config for "${slug}"
pretrained_path: "openbmb/VoxCPM2"
train_manifest: "~/.swar-clone/datasets/${slug}/train_voxcpm2.jsonl"
save_path: "~/.swar-clone/voices/${slug}/lora_voxcpm2"
sample_rate: 16000
batch_size: 2
grad_accum_steps: 4
num_iters: 1500
learning_rate: 0.0001
save_interval: 500
lora:
  enable_lm: true
  enable_dit: true
  r: 32
  alpha: 16
  dropout: 0.05
`;
    const blob = new Blob([yaml], { type: "text/yaml" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${slug}_voxcpm2_lora.yaml`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function copyText(str, label) {
    navigator.clipboard?.writeText(str);
    setBanner({ type: "success", text: `Copied ${label} to clipboard.` });
  }

  const completedLoraIds = selectedLoraPlan?.completedPromptIds || [];
  const loraRecordedSec = selectedLoraPlan?.totalSecondsRecorded || 0;
  const loraProgressPct = Math.min(100, Math.round((loraRecordedSec / 300) * 100));

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      {/* Top Studio Header */}
      <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <img src="/logo.svg" alt="Swar Clone" className="h-9 w-9 rounded-xl shadow-lg shadow-indigo-950/60" />
            <div>
              <h1 className="text-base font-semibold tracking-tight text-white sm:text-lg">
                Swar Clone Studio
              </h1>
              <p className="text-xs text-zinc-400">
                Hindi, English &amp; Hinglish Open-Source Voice Cloning
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {authReady && user ? (
              <div className="flex items-center gap-2.5 rounded-full border border-zinc-800 bg-zinc-900/90 py-1 pl-1.5 pr-3">
                {user.photoURL ? (
                  <img
                    src={user.photoURL}
                    alt={user.displayName || "User"}
                    className="h-6 w-6 rounded-full"
                    referrerPolicy="no-referrer"
                  />
                ) : (
                  <div className="flex h-6 w-6 items-center justify-center rounded-full bg-indigo-600 text-xs font-semibold">
                    {(user.displayName || user.email || "U")[0].toUpperCase()}
                  </div>
                )}
                <span className="hidden max-w-[140px] truncate text-xs font-medium text-zinc-200 sm:inline">
                  {user.displayName || user.email}
                </span>
                <button
                  onClick={handleSignOutClick}
                  className="ml-1 text-zinc-400 transition hover:text-white"
                  title="Sign out"
                >
                  <LogOut className="h-3.5 w-3.5" />
                </button>
              </div>
            ) : (
              <button
                onClick={handleSignInClick}
                className="inline-flex items-center gap-2 rounded-lg bg-white px-3.5 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-zinc-200"
              >
                <LogIn className="h-3.5 w-3.5" />
                Sign in with Google
              </button>
            )}
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mx-auto flex max-w-6xl gap-1 overflow-x-auto px-4 pb-2 sm:px-6">
          {[
            { id: "speak", label: "Speak Studio", icon: Volume2 },
            { id: "voices", label: "My Voices", icon: Mic, badge: profiles.length || null },
            { id: "lora", label: "Exact-Match LoRA", icon: Sparkles },
            { id: "connect", label: "Connect GPU & Plugin", icon: Server },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex shrink-0 items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition ${
                  active
                    ? "bg-indigo-600/20 text-indigo-300 ring-1 ring-inset ring-indigo-500/40"
                    : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {tab.label}
                {tab.badge ? (
                  <span className="rounded-full bg-indigo-500/30 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-200">
                    {tab.badge}
                  </span>
                ) : null}
              </button>
            );
          })}
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        {/* Auth fallback / error banner */}
        {(authError || (showOpenBrowserLink && !user)) && (
          <div
            role="alert"
            className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200"
          >
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 shrink-0 text-amber-400" />
              <span>
                {authError ||
                  "Viewing inside an embedded preview? Open in a browser tab for seamless Google Sign-In and microphone access."}
              </span>
            </div>
            <a
              href={standaloneUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-400 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-amber-300"
            >
              Open in Browser to Sign In
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        )}

        {/* Status Banner */}
        {banner && (
          <div
            role={banner.type === "error" ? "alert" : "status"}
            className={`mb-5 flex items-start justify-between gap-3 rounded-xl border px-4 py-3 text-sm ${
              banner.type === "error"
                ? "border-rose-500/40 bg-rose-500/10 text-rose-200"
                : banner.type === "success"
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                  : "border-indigo-500/30 bg-indigo-500/10 text-indigo-200"
            }`}
          >
            <div className="flex items-start gap-2.5">
              {banner.type === "error" ? (
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              ) : (
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
              )}
              <span className="break-words">{banner.text}</span>
            </div>
            <button
              onClick={() => setBanner(null)}
              className="text-xs opacity-70 hover:opacity-100"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* ==================== TAB 1: SPEAK STUDIO ==================== */}
        {activeTab === "speak" && (
          <div className="grid gap-6 lg:grid-cols-3">
            <div className="space-y-5 lg:col-span-2">
              <section className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-base font-semibold text-white">Text to Cloned Speech</h2>
                    <p className="text-xs text-zinc-400">
                      Write Hindi (देवनागरी), English, or Hinglish — Indian ₹ amounts, dates &amp; OTPs are spoken naturally.
                    </p>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {["hi", "en", "hinglish"].map((preset) => (
                      <button
                        key={preset}
                        onClick={() => {
                          setScriptText(SAMPLE_SCRIPTS[preset]);
                          setLanguage(preset);
                        }}
                        className="rounded-md border border-zinc-700 bg-zinc-800/80 px-2.5 py-1 text-xs font-medium text-zinc-300 transition hover:border-amber-500/50 hover:text-amber-200"
                      >
                        {preset === "hi" ? "हिंदी Sample" : preset === "en" ? "English Sample" : "Hinglish"}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Voice & Language Selectors */}
                <div className="mb-4 grid gap-3 sm:grid-cols-3">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-zinc-400">
                      Voice Profile
                    </label>
                    <select
                      value={selectedProfileId}
                      onChange={(e) => setSelectedProfileId(e.target.value)}
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    >
                      {profiles.length === 0 ? (
                        <option value="">No voice enrolled yet (preview mode)</option>
                      ) : (
                        profiles.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.displayName} ({p.hasHiClip ? "HI" : ""}
                            {p.hasHiClip && p.hasEnClip ? "+" : ""}
                            {p.hasEnClip ? "EN" : !p.hasHiClip ? "no clips" : ""})
                          </option>
                        ))
                      )}
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-xs font-medium text-zinc-400">
                      Language
                    </label>
                    <select
                      value={language}
                      onChange={(e) => setLanguage(e.target.value)}
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    >
                      <option value="auto">Auto-Detect (HI / EN / Hinglish)</option>
                      <option value="hi">Hindi (हिन्दी)</option>
                      <option value="en">English (Indian / Global)</option>
                      <option value="hinglish">Hinglish (Code-Mixed)</option>
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-xs font-medium text-zinc-400">
                      Voice Engine
                    </label>
                    <select
                      value={engineChoice}
                      onChange={(e) => setEngineChoice(e.target.value)}
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    >
                      <option value="auto">Auto (Best for Language)</option>
                      <option value="chatterbox">Chatterbox Multilingual V3</option>
                      <option value="maya2">Maya 2 Native (Best Hindi/Hinglish)</option>
                      <option value="voxcpm2">VoxCPM2 (48 kHz + LoRA)</option>
                    </select>
                  </div>
                </div>

                <textarea
                  rows={5}
                  maxLength={4000}
                  value={scriptText}
                  onChange={(e) => setScriptText(e.target.value)}
                  placeholder="Type your Hindi, English, or Hinglish script here..."
                  className="w-full rounded-xl border border-zinc-700 bg-zinc-950 p-3.5 text-sm leading-relaxed text-zinc-100 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
                />
                <div className="mt-1.5 flex items-center justify-between text-xs text-zinc-500">
                  <span>{scriptText.length} / 4000 chars</span>
                  {normPreview && (
                    <span>
                      Detected:{" "}
                      <strong className="text-amber-300 uppercase">
                        {normPreview.detectedLanguage}
                      </strong>{" "}
                      · {normPreview.chunks.length} chunk{normPreview.chunks.length === 1 ? "" : "s"}
                    </span>
                  )}
                </div>

                {/* Spoken Normalization Preview */}
                {normPreview && (
                  <div className="mt-4 rounded-xl border border-zinc-800 bg-zinc-950/90 p-3.5">
                    <div className="mb-1.5 flex items-center justify-between">
                      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-indigo-300">
                        <Languages className="h-3.5 w-3.5" />
                        Spoken Pronunciation Preview
                      </span>
                      {isNormalizing && (
                        <span className="text-[11px] text-zinc-500">Updating...</span>
                      )}
                    </div>
                    <p className="text-sm leading-relaxed text-zinc-200">
                      {normPreview.normalizedText}
                    </p>
                  </div>
                )}

                {/* Prosody Sliders */}
                <div className="mt-4 grid gap-4 rounded-xl border border-zinc-800/80 bg-zinc-950/60 p-3.5 sm:grid-cols-3">
                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="text-zinc-400">Expression</span>
                      <span className="font-mono text-zinc-200">{exaggeration.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={exaggeration}
                      onChange={(e) => setExaggeration(Number(e.target.value))}
                      className="w-full accent-amber-500"
                    />
                  </div>
                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="text-zinc-400">Pacing / CFG</span>
                      <span className="font-mono text-zinc-200">{cfgWeight.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={cfgWeight}
                      onChange={(e) => setCfgWeight(Number(e.target.value))}
                      className="w-full accent-indigo-500"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs text-zinc-400">
                      Style Note (Optional)
                    </label>
                    <input
                      type="text"
                      maxLength={200}
                      value={stylePrompt}
                      onChange={(e) => setStylePrompt(e.target.value)}
                      placeholder="e.g. calm, warm podcast tone"
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100 placeholder-zinc-500 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                </div>

                {/* GPU Connection Required Notice when no GPU is linked yet */}
                {!(hasRelayWorker || gpuUrlInput || selectedProfile?.remoteGpuUrl) && (
                  <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5 text-xs text-amber-100">
                    <div>
                      <div className="font-semibold text-amber-300">
                        Connect Free GPU Engine to Clone Your Actual Voice
                      </div>
                      <p className="mt-0.5 text-amber-200/80">
                        Real neural voice cloning (VoxCPM2 48 kHz / Chatterbox Multilingual / Maya 2 Native) runs on a GPU. Launch the free 2-minute Colab T4 GPU notebook and click its auto-connect link.
                      </p>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <a
                        href={colabNotebookUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1.5 rounded-lg bg-amber-400 px-3 py-1.5 font-semibold text-zinc-950 transition hover:bg-amber-300"
                      >
                        Launch Free Colab GPU
                        <ExternalLink className="h-3.5 w-3.5" />
                      </a>
                      <button
                        type="button"
                        onClick={() => setActiveTab("connect")}
                        className="rounded-lg border border-amber-400/40 px-3 py-1.5 font-medium text-amber-200 hover:bg-amber-400/10"
                      >
                        Connect GPU
                      </button>
                    </div>
                  </div>
                )}

                {/* Action Row */}
                <div className="mt-5 flex flex-wrap items-center gap-3">
                  <button
                    onClick={handleGenerateSpeech}
                    disabled={isSynthesizing}
                    className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-amber-500 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-950/50 transition hover:brightness-110 disabled:opacity-60"
                  >
                    <Wand2 className="h-4 w-4" />
                    {isSynthesizing
                      ? synthProgress || "Cloning Your Voice on GPU..."
                      : selectedProfile &&
                          selectedProfileClips.length > 0 &&
                          (hasRelayWorker || gpuUrlInput || selectedProfile.remoteGpuUrl)
                        ? "Generate in My Cloned Voice"
                        : "Connect GPU to Generate Cloned Voice"}
                  </button>

                  {normPreview && (
                    <button
                      onClick={() =>
                        playBrowserSpeechPreview(
                          normPreview.normalizedText,
                          normPreview.targetLanguage
                        )
                      }
                      className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700 bg-zinc-800 px-3.5 py-2.5 text-xs font-medium text-zinc-300 transition hover:bg-zinc-700"
                      title="Reads only the normalized text using your device's generic voice (does not clone your voice)"
                    >
                      <Play className="h-3.5 w-3.5" />
                      Check Text Only (System Voice — Not Cloned)
                    </button>
                  )}
                </div>

                {/* Generated Cloned Audio Output */}
                {generatedAudioUrl && (
                  <div className="mt-5 rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-4">
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-emerald-300">
                        Cloned Voice Audio Ready
                        {generatedMeta
                          ? ` · ${generatedMeta.durationSec}s · ${generatedMeta.sampleRate} Hz · ${generatedMeta.engineUsed}`
                          : ""}
                      </span>
                      <a
                        href={generatedAudioUrl}
                        download={`${selectedProfile?.voiceSlug || "swar_clone"}_${Date.now()}.wav`}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500/20 px-3 py-1 text-xs font-medium text-emerald-200 hover:bg-emerald-500/30"
                      >
                        <Download className="h-3.5 w-3.5" />
                        Download WAV
                      </a>
                    </div>
                    <audio controls src={generatedAudioUrl} className="w-full" />
                  </div>
                )}
              </section>
            </div>

            {/* Right Sidebar: Quick Status & History */}
            <aside className="space-y-5">
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4">
                <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                  <Sliders className="h-4 w-4 text-amber-400" />
                  Cloning Readiness
                </h3>
                <ul className="space-y-2.5 text-xs">
                  <li className="flex items-center justify-between rounded-lg bg-zinc-950/80 px-3 py-2">
                    <span className="text-zinc-400">Hindi Reference Clip</span>
                    <span
                      className={
                        selectedProfile?.hasHiClip
                          ? "font-semibold text-emerald-400"
                          : "text-amber-400"
                      }
                    >
                      {selectedProfile?.hasHiClip ? "Enrolled" : "Add in My Voices"}
                    </span>
                  </li>
                  <li className="flex items-center justify-between rounded-lg bg-zinc-950/80 px-3 py-2">
                    <span className="text-zinc-400">English Reference Clip</span>
                    <span
                      className={
                        selectedProfile?.hasEnClip
                          ? "font-semibold text-emerald-400"
                          : "text-zinc-500"
                      }
                    >
                      {selectedProfile?.hasEnClip ? "Enrolled" : "Optional / Recommended"}
                    </span>
                  </li>
                  <li className="rounded-lg bg-zinc-950/80 px-3 py-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-zinc-400">GPU Inference Server</span>
                      <span
                        className={
                          relayStatus?.connected
                            ? "font-semibold text-emerald-400"
                            : hasRelayWorker && relayStatus?.connected === false
                              ? "font-semibold text-amber-400"
                              : hasRelayWorker || gpuUrlInput || selectedProfile?.remoteGpuUrl
                                ? "font-semibold text-emerald-400"
                                : "text-amber-400"
                        }
                      >
                        {relayStatus?.connected
                          ? `Live (${relayStatus.gpuName || "GPU"})`
                          : hasRelayWorker && relayStatus?.connected === false
                            ? "Paused (Check Colab)"
                            : hasRelayWorker
                              ? "Colab Linked"
                              : gpuHealthResult?.connected
                                ? "Live (Verified)"
                                : gpuUrlInput || selectedProfile?.remoteGpuUrl
                                  ? "Configured"
                                  : "Connect GPU"}
                      </span>
                    </div>
                    {relayStatus?.connected && (
                      <div className="mt-2 flex items-center justify-end border-t border-zinc-800/80 pt-2">
                        <button
                          type="button"
                          onClick={handleStopColabGpu}
                          disabled={isStoppingGpu}
                          className="rounded-md border border-rose-500/30 bg-rose-500/10 px-2.5 py-1 text-[11px] font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-50"
                        >
                          {isStoppingGpu ? "Stopping Colab GPU..." : "Stop Colab GPU (Save Units)"}
                        </button>
                      </div>
                    )}
                  </li>
                </ul>
              </div>

              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-4">
                <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                  <History className="h-4 w-4 text-indigo-400" />
                  Recent Scripts
                </h3>
                {generations.length === 0 ? (
                  <p className="text-xs text-zinc-500">
                    {user
                      ? "Your saved Hindi & English generations will appear here."
                      : "Sign in with Google or click Save & Preview to build your script history."}
                  </p>
                ) : (
                  <div className="max-h-96 space-y-2.5 overflow-y-auto pr-1">
                    {generations.slice(0, 12).map((gen) => (
                      <button
                        key={gen.id}
                        onClick={() => {
                          setScriptText(gen.originalText);
                          setLanguage(gen.targetLanguage || "auto");
                        }}
                        className="w-full rounded-xl border border-zinc-800 bg-zinc-950/80 p-3 text-left transition hover:border-indigo-500/40"
                      >
                        <div className="mb-1 flex items-center justify-between text-[11px]">
                          <span className="font-medium text-indigo-300">
                            {gen.voiceName} · {String(gen.targetLanguage || "").toUpperCase()}
                          </span>
                          <span className="text-zinc-500">{formatTimeAgo(gen.createdAt)}</span>
                        </div>
                        <p className="line-clamp-2 text-xs text-zinc-300">{gen.originalText}</p>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </aside>
          </div>
        )}

        {/* ==================== TAB 2: MY VOICES ==================== */}
        {activeTab === "voices" && (
          <div className="grid gap-6 lg:grid-cols-5">
            {/* Left: Create & List Profiles */}
            <div className="space-y-5 lg:col-span-2">
              <form
                onSubmit={handleCreateProfile}
                className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5"
              >
                <h2 className="mb-3 flex items-center gap-2 text-base font-semibold text-white">
                  <Plus className="h-4 w-4 text-amber-400" />
                  Create Voice Profile
                </h2>

                <div className="space-y-3">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-zinc-400">
                      Voice Name
                    </label>
                    <input
                      type="text"
                      maxLength={80}
                      value={newProfileName}
                      onChange={(e) => setNewProfileName(e.target.value)}
                      placeholder="e.g. Kanwar Studio Voice"
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>

                  <div>
                    <label className="mb-1 block text-xs font-medium text-zinc-400">
                      Preferred Open-Source Engine
                    </label>
                    <select
                      value={newProfileEngine}
                      onChange={(e) => setNewProfileEngine(e.target.value)}
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    >
                      <option value="auto">Auto (Best Match)</option>
                      <option value="chatterbox">Chatterbox Multilingual V3 (MIT)</option>
                      <option value="maya2">Maya 2 Native (Apache 2.0)</option>
                      <option value="voxcpm2">VoxCPM2 48 kHz + LoRA (Apache 2.0)</option>
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-xs font-medium text-zinc-400">
                      Default Speaking Style Notes
                    </label>
                    <input
                      type="text"
                      maxLength={240}
                      value={newProfileStyle}
                      onChange={(e) => setNewProfileStyle(e.target.value)}
                      placeholder="e.g. warm Indian conversational pace"
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>

                  <label className="flex items-start gap-2 pt-1 text-xs text-zinc-300">
                    <input
                      type="checkbox"
                      checked={consentChecked}
                      onChange={(e) => setConsentChecked(e.target.checked)}
                      className="mt-0.5 accent-indigo-500"
                    />
                    <span>
                      I confirm this is my own voice or I have explicit permission from the speaker.
                    </span>
                  </label>

                  <button
                    type="submit"
                    disabled={isSavingVoice}
                    className="w-full rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-60"
                  >
                    {isSavingVoice ? "Saving..." : "Create Profile"}
                  </button>
                </div>
              </form>

              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
                <h3 className="mb-3 text-sm font-semibold text-white">Your Enrolled Voices</h3>
                {profiles.length === 0 ? (
                  <p className="text-xs text-zinc-500">
                    No profiles yet. Create one above and record 6–14 seconds in Hindi and English.
                  </p>
                ) : (
                  <div className="space-y-2.5">
                    {profiles.map((prof) => (
                      <div
                        key={prof.id}
                        onClick={() => setSelectedProfileId(prof.id)}
                        className={`cursor-pointer rounded-xl border p-3 transition ${
                          selectedProfileId === prof.id
                            ? "border-indigo-500 bg-indigo-500/10"
                            : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <div>
                            <div className="text-sm font-semibold text-white">
                              {prof.displayName}
                            </div>
                            <div className="font-mono text-[11px] text-zinc-400">
                              {prof.voiceSlug} · {prof.preferredEngine}
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick={(ev) => {
                              ev.stopPropagation();
                              handleDeleteProfile(prof.id);
                            }}
                            className="rounded-md p-1.5 text-zinc-500 hover:bg-rose-500/10 hover:text-rose-400"
                            title="Delete voice profile"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                        <div className="mt-2 flex gap-2 text-[11px]">
                          <span
                            className={`rounded-full px-2 py-0.5 ${
                              prof.hasHiClip
                                ? "bg-emerald-500/20 text-emerald-300"
                                : "bg-zinc-800 text-zinc-500"
                            }`}
                          >
                            Hindi {prof.hasHiClip ? "✓" : "—"}
                          </span>
                          <span
                            className={`rounded-full px-2 py-0.5 ${
                              prof.hasEnClip
                                ? "bg-emerald-500/20 text-emerald-300"
                                : "bg-zinc-800 text-zinc-500"
                            }`}
                          >
                            English {prof.hasEnClip ? "✓" : "—"}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Right: Record / Upload Hindi & English Clips */}
            <div className="space-y-5 lg:col-span-3">
              <section className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-base font-semibold text-white">
                      Enroll Reference Voice Clip
                    </h2>
                    <p className="text-xs text-zinc-400">
                      For the closest bilingual match, enroll both a clean 6–14s Hindi clip and an English clip.
                    </p>
                  </div>
                  <div className="flex rounded-lg border border-zinc-700 bg-zinc-950 p-0.5 text-xs">
                    {["hi", "en"].map((langCode) => (
                      <button
                        key={langCode}
                        type="button"
                        onClick={() => {
                          setClipLang(langCode);
                          setClipTranscript(REFERENCE_PROMPTS[langCode]);
                        }}
                        className={`rounded-md px-3 py-1.5 font-medium transition ${
                          clipLang === langCode
                            ? "bg-indigo-600 text-white"
                            : "text-zinc-400 hover:text-zinc-200"
                        }`}
                      >
                        {langCode === "hi" ? "Hindi (हिन्दी)" : "English"}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Suggested prompt to read */}
                <div className="mb-4 rounded-xl border border-amber-500/20 bg-amber-500/5 p-3.5">
                  <div className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-amber-300">
                    Read This Aloud (Quiet Room, 15–20 cm From Mic)
                  </div>
                  <p className="text-sm leading-relaxed text-zinc-200">
                    {REFERENCE_PROMPTS[clipLang]}
                  </p>
                </div>

                {/* Record or Upload Controls */}
                <div className="mb-4 flex flex-wrap items-center gap-3">
                  {!isRecording ? (
                    <button
                      type="button"
                      onClick={startRecording}
                      className="inline-flex items-center gap-2 rounded-xl bg-rose-600 px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-rose-500"
                    >
                      <Mic className="h-4 w-4" />
                      Record From Mic (up to 15s)
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={stopRecording}
                      className="inline-flex items-center gap-2 rounded-xl bg-rose-500 px-4 py-2.5 text-xs font-semibold text-white ring-2 ring-rose-300/60"
                    >
                      <Square className="h-3.5 w-3.5 fill-current" />
                      Stop Recording ({recordSeconds}s / 15s)
                    </button>
                  )}

                  <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-zinc-700 bg-zinc-800 px-4 py-2.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-700">
                    <Upload className="h-4 w-4" />
                    Upload WAV / MP3 / M4A
                    <input
                      type="file"
                      accept="audio/*"
                      onChange={handleFileUpload}
                      className="hidden"
                    />
                  </label>
                </div>

                {/* Draft Clip Waveform + Diagnostics */}
                {draftClip && (
                  <div className="mb-4 rounded-xl border border-zinc-700 bg-zinc-950 p-4">
                    <div className="mb-3 flex h-12 items-end gap-1">
                      {draftClip.waveform.map((val, idx) => (
                        <div
                          key={idx}
                          style={{ height: `${Math.round(val * 100)}%` }}
                          className="flex-1 rounded-full bg-gradient-to-t from-indigo-600 to-amber-400"
                        />
                      ))}
                    </div>
                    <audio controls src={draftClip.previewUrl} className="mb-3 w-full" />
                    <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                      <div className="rounded-lg bg-zinc-900 p-2">
                        <div className="text-[10px] text-zinc-500">Duration</div>
                        <div className="font-mono font-semibold text-zinc-100">
                          {draftClip.durationSec}s
                        </div>
                      </div>
                      <div className="rounded-lg bg-zinc-900 p-2">
                        <div className="text-[10px] text-zinc-500">Loudness</div>
                        <div className="font-mono font-semibold text-zinc-100">
                          {draftClip.rmsDbfs} dBFS
                        </div>
                      </div>
                      <div className="rounded-lg bg-zinc-900 p-2">
                        <div className="text-[10px] text-zinc-500">Clipping</div>
                        <div className="font-mono font-semibold text-zinc-100">
                          {(draftClip.clippingRatio * 100).toFixed(2)}%
                        </div>
                      </div>
                      <div className="rounded-lg bg-zinc-900 p-2">
                        <div className="text-[10px] text-zinc-500">Quality Check</div>
                        <div
                          className={`font-semibold ${
                            draftClip.qualityPassed ? "text-emerald-400" : "text-amber-400"
                          }`}
                        >
                          {draftClip.qualityPassed ? "Ready" : "Needs Retake"}
                        </div>
                      </div>
                    </div>
                    {draftClip.warnings.length > 0 && (
                      <ul className="mt-2.5 space-y-1 text-xs text-amber-300">
                        {draftClip.warnings.map((w, idx) => (
                          <li key={idx}>• {w}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}

                <div className="mb-4">
                  <label className="mb-1 block text-xs font-medium text-zinc-400">
                    Exact Transcript of This Clip (Improves Maya 2 &amp; VoxCPM2 Fidelity)
                  </label>
                  <textarea
                    rows={3}
                    maxLength={1200}
                    value={clipTranscript}
                    onChange={(e) => setClipTranscript(e.target.value)}
                    className="w-full rounded-xl border border-zinc-700 bg-zinc-950 p-3 text-sm text-zinc-100 focus:border-indigo-500 focus:outline-none"
                  />
                </div>

                <button
                  type="button"
                  onClick={handleSaveClip}
                  disabled={!draftClip || isSavingVoice}
                  className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-5 py-2.5 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-50"
                >
                  <CheckCircle2 className="h-4 w-4" />
                  {isSavingVoice
                    ? "Saving Clip..."
                    : `Save ${clipLang === "hi" ? "Hindi" : "English"} Clip to Profile`}
                </button>
              </section>

              {/* Saved Clips for Selected Profile */}
              {selectedProfileClips.length > 0 && (
                <section className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
                  <h3 className="mb-3 text-sm font-semibold text-white">
                    Enrolled Clips for {selectedProfile?.displayName}
                  </h3>
                  <div className="space-y-3">
                    {selectedProfileClips.map((c) => (
                      <div
                        key={c.id}
                        className="rounded-xl border border-zinc-800 bg-zinc-950 p-3.5"
                      >
                        <div className="mb-2 flex items-center justify-between text-xs">
                          <span className="font-semibold text-indigo-300">
                            {c.language === "hi" ? "Hindi (हिन्दी)" : "English"} Reference ·{" "}
                            {c.durationSec}s
                          </span>
                          <span className="text-emerald-400">
                            {c.qualityPassed ? "Quality Passed" : "Review Quality"}
                          </span>
                        </div>
                        {enrolledClipUrls[c.id] && (
                          <audio controls src={enrolledClipUrls[c.id]} className="mb-2 w-full" />
                        )}
                        {c.transcript && (
                          <p className="text-xs text-zinc-400">“{c.transcript}”</p>
                        )}
                      </div>
                    ))}
                  </div>
                </section>
              )}
            </div>
          </div>
        )}

        {/* ==================== TAB 3: EXACT-MATCH LORA ==================== */}
        {activeTab === "lora" && (
          <div className="space-y-6">
            <section className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="text-base font-semibold text-white">
                    Upgrade From Zero-Shot (~90%) to Near-Exact Match (~98%)
                  </h2>
                  <p className="mt-1 text-xs text-zinc-400">
                    Record 5–15 minutes of balanced Hindi, English &amp; Hinglish speech, then run a one-time VoxCPM2 LoRA fine-tune (~15–30 min on 1 GPU).
                  </p>
                </div>
                <button
                  onClick={downloadLoraYaml}
                  className="inline-flex items-center gap-2 rounded-xl bg-amber-500 px-4 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-amber-400"
                >
                  <Download className="h-4 w-4" />
                  Download LoRA Config YAML
                </button>
              </div>

              <div className="mt-5">
                <div className="mb-1.5 flex justify-between text-xs">
                  <span className="text-zinc-300">
                    Checklist Progress ({completedLoraIds.length} / {LORA_CHECKLIST.length} prompts)
                  </span>
                  <span className="font-mono text-amber-300">
                    ~{(loraRecordedSec / 60).toFixed(1)} min / 5.0 min target ({loraProgressPct}%)
                  </span>
                </div>
                <div className="h-2.5 overflow-hidden rounded-full bg-zinc-800">
                  <div
                    style={{ width: `${loraProgressPct}%` }}
                    className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-amber-400 transition-all"
                  />
                </div>
              </div>

              <div className="mt-5 grid gap-3 sm:grid-cols-2">
                {LORA_CHECKLIST.map((item) => {
                  const done = completedLoraIds.includes(item.id);
                  return (
                    <button
                      key={item.id}
                      onClick={() => toggleLoraPrompt(item)}
                      className={`rounded-xl border p-3.5 text-left transition ${
                        done
                          ? "border-emerald-500/40 bg-emerald-500/10"
                          : "border-zinc-800 bg-zinc-950/70 hover:border-zinc-700"
                      }`}
                    >
                      <div className="mb-1.5 flex items-center justify-between text-[11px]">
                        <span className="rounded bg-zinc-800 px-2 py-0.5 font-mono uppercase text-zinc-300">
                          {item.lang} · ~{item.estSec}s
                        </span>
                        <span className={done ? "font-semibold text-emerald-400" : "text-zinc-500"}>
                          {done ? "Recorded ✓" : "Mark Recorded"}
                        </span>
                      </div>
                      <p className="text-xs leading-relaxed text-zinc-200">{item.prompt}</p>
                    </button>
                  );
                })}
              </div>
            </section>
          </div>
        )}

        {/* ==================== TAB 4: CONNECT GPU & PLUGIN ==================== */}
        {activeTab === "connect" && (
          <div className="grid gap-6 lg:grid-cols-2">
            {/* Connect Remote GPU */}
            <section className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
              <h2 className="mb-2 flex items-center gap-2 text-base font-semibold text-white">
                <Radio className="h-4 w-4 text-emerald-400" />
                Connect Free Colab GPU (Zero Tunnels)
              </h2>
              <p className="mb-3 text-xs leading-relaxed text-zinc-400">
                Launch the free Google Colab T4 GPU notebook below (select{" "}
                <strong className="text-zinc-200">Runtime → Change runtime type → T4 GPU</strong>, then{" "}
                <strong className="text-zinc-200">Run all</strong>). Cell 3 connects directly to Studio over HTTPS and displays a 1-click button — no tunnels or URL pasting needed.
              </p>
              <div className="mb-4 flex flex-wrap items-center gap-2">
                <a
                  href={colabNotebookUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-2 rounded-xl bg-amber-400 px-4 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-amber-300"
                >
                  Open in Google Colab (Free T4 / L4 GPU)
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
                <button
                  type="button"
                  disabled={isCheckingRelay}
                  onClick={async () => {
                    const activeUser = await requireSignedInUser();
                    if (activeUser) {
                      refreshRelayStatus(relayWorkerId, relayWorkerSecret, activeUser, true);
                    }
                  }}
                  className="rounded-xl border border-zinc-700 bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-200 transition hover:bg-zinc-700 disabled:opacity-50"
                >
                  {isCheckingRelay ? "Checking GPU..." : "Check Linked GPU"}
                </button>
              </div>

              {hasRelayWorker && (
                <div
                  className={`mb-5 rounded-xl border p-3.5 text-xs ${
                    relayStatus?.connected
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
                      : "border-amber-500/30 bg-amber-500/10 text-amber-200"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="font-semibold">
                      {relayStatus?.connected
                        ? "Colab GPU Worker Connected (Direct HTTPS)"
                        : "Colab GPU Worker Paused or Offline"}
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      {relayStatus?.connected && (
                        <button
                          type="button"
                          disabled={isStoppingGpu}
                          onClick={handleStopColabGpu}
                          className="rounded-lg border border-rose-400/40 bg-rose-500/20 px-2.5 py-1 text-[11px] font-semibold text-rose-100 hover:bg-rose-500/30 disabled:opacity-50"
                        >
                          {isStoppingGpu ? "Stopping..." : "Stop Colab GPU"}
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={handleDisconnectRelay}
                        className="rounded-lg border border-current/30 px-2.5 py-1 text-[11px] font-medium hover:bg-white/10"
                      >
                        Unlink Tab
                      </button>
                    </div>
                  </div>
                  {relayStatus?.connected ? (
                    <div className="mt-1.5 font-mono text-[11px] opacity-90">
                      GPU: {relayStatus.gpuName || "Active"} · Engine: {relayStatus.engine || "voxcpm2"}
                      {relayStatus.vram ? ` · VRAM: ${relayStatus.vram}` : ""}
                    </div>
                  ) : (
                    <p className="mt-1.5 text-[11px] opacity-90">
                      Make sure Cell 3 is running in Colab, or click the purple Connect button in Cell 3 again.
                    </p>
                  )}
                </div>
              )}

              <div className="mt-4 border-t border-zinc-800 pt-4">
                <div className="mb-3 text-xs font-medium text-zinc-300">
                  Optional: Connect External HTTPS GPU Server (RunPod / Local PC)
                </div>
                <div className="space-y-3">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-zinc-400">
                      GPU Server HTTPS URL
                    </label>
                    <input
                      type="url"
                      value={gpuUrlInput}
                      onChange={(e) => setGpuUrlInput(e.target.value)}
                      placeholder="https://your-gpu-server.example.com"
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-zinc-400">
                      Session Bearer Token (Kept in Memory Only)
                    </label>
                    <input
                      type="password"
                      value={gpuTokenInput}
                      onChange={(e) => setGpuTokenInput(e.target.value)}
                      placeholder="Optional bearer token for your external GPU server"
                      className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                    />
                  </div>

                  <button
                    onClick={handleSaveGpuUrl}
                    disabled={isCheckingGpu}
                    className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-60"
                  >
                    <Server className="h-4 w-4" />
                    {isCheckingGpu ? "Testing GPU Connection..." : "Verify & Connect External GPU"}
                  </button>
                </div>

                {gpuHealthResult && (
                  <div className="mt-4 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3.5 text-xs text-emerald-200">
                    <div className="font-semibold">External GPU Engine Connected</div>
                    <div className="mt-1 font-mono text-[11px] opacity-90">
                      GPU: {gpuHealthResult.info?.hardware?.gpu_name || "Active"} (
                      {gpuHealthResult.info?.hardware?.vram_gb || 0} GB VRAM)
                    </div>
                  </div>
                )}
              </div>
            </section>

            {/* Connect to Antigravity */}
            <section className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
              <h2 className="mb-2 text-base font-semibold text-white">
                Use Inside Antigravity (Auto-Voiceover &amp; Auto-Disconnect)
              </h2>
              <p className="mb-4 text-xs leading-relaxed text-zinc-400">
                Let Antigravity generate voiceovers in your voice, save them to Google Drive, and automatically shut down your Colab GPU when finished.
              </p>

              {/* Personal Agent API Key Manager */}
              <div className="mb-5 rounded-xl border border-indigo-500/30 bg-indigo-950/20 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-indigo-200">
                      Personal Agent API Key
                    </div>
                    <p className="mt-0.5 text-[11px] text-zinc-400">
                      Save once in Colab Secrets as{" "}
                      <code className="rounded bg-zinc-900 px-1 py-0.5 text-amber-300">
                        SWAR_STUDIO_API_KEY
                      </code>{" "}
                      and in Antigravity so Colab auto-links with zero button clicks.
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={isManagingAgentKey}
                      onClick={handleGenerateAgentKey}
                      className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
                    >
                      {isManagingAgentKey
                        ? "Working..."
                        : agentKeyInfo?.hasKey
                          ? "Rotate Key"
                          : "Generate Key"}
                    </button>
                    {agentKeyInfo?.hasKey && (
                      <button
                        type="button"
                        disabled={isManagingAgentKey}
                        onClick={handleRevokeAgentKey}
                        className="rounded-lg border border-rose-500/40 px-2.5 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/10 disabled:opacity-50"
                      >
                        Revoke
                      </button>
                    )}
                  </div>
                </div>

                {freshAgentKey && (
                  <div className="mt-3 rounded-lg border border-emerald-500/40 bg-zinc-950 p-3">
                    <div className="mb-1.5 flex items-center justify-between text-[11px]">
                      <span className="font-semibold text-emerald-300">
                        Copy Now (Shown Once)
                      </span>
                      <button
                        type="button"
                        onClick={() => copyText(freshAgentKey, "Studio API Key")}
                        className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-2 py-0.5 font-semibold text-emerald-200 hover:bg-emerald-500/30"
                      >
                        <Copy className="h-3 w-3" /> Copy Key
                      </button>
                    </div>
                    <code className="block break-all font-mono text-[11px] text-amber-300">
                      {freshAgentKey}
                    </code>
                  </div>
                )}

                {!freshAgentKey && agentKeyInfo?.hasKey && (
                  <div className="mt-2.5 flex items-center justify-between rounded-lg bg-zinc-950/70 px-3 py-2 font-mono text-[11px] text-zinc-300">
                    <span>Active key: {agentKeyInfo.prefix}••••••••••••••••</span>
                    <span className="text-emerald-400">Active</span>
                  </div>
                )}
              </div>

              <div className="space-y-4">
                <div>
                  <div className="mb-1 flex items-center justify-between text-xs font-medium text-zinc-300">
                    <span>1. Hosted MCP Endpoint (Plugins → MCP Servers → + Custom)</span>
                    <button
                      onClick={() => copyText(liveMcpUrl, "MCP endpoint URL")}
                      className="inline-flex items-center gap-1 text-indigo-400 hover:text-indigo-300"
                    >
                      <Copy className="h-3 w-3" /> Copy
                    </button>
                  </div>
                  <pre className="overflow-x-auto rounded-lg border border-zinc-800 bg-zinc-950 p-3 font-mono text-xs text-amber-300">
                    {liveMcpUrl}
                  </pre>
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-xs font-medium text-zinc-300">
                    <span>2. Desktop / CLI Plugin Install</span>
                    <button
                      onClick={() =>
                        copyText(
                          "git clone https://github.com/Kanwardeep10/swar-clone-antigravity-plugin.git && agy plugin install ./swar-clone-antigravity-plugin",
                          "install command"
                        )
                      }
                      className="inline-flex items-center gap-1 text-indigo-400 hover:text-indigo-300"
                    >
                      <Copy className="h-3 w-3" /> Copy
                    </button>
                  </div>
                  <pre className="overflow-x-auto rounded-lg border border-zinc-800 bg-zinc-950 p-3 font-mono text-xs text-zinc-200">
{`git clone https://github.com/Kanwardeep10/swar-clone-antigravity-plugin.git
agy plugin install ./swar-clone-antigravity-plugin`}
                  </pre>
                </div>
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
