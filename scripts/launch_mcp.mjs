#!/usr/bin/env node
/**
 * Cross-platform stdio MCP launcher for the Swar Clone Antigravity plugin.
 *
 * Automatically resolves an isolated Python virtual environment in PLUGIN_DATA
 * (if created via scripts/install_engine.py), falling back to system python3/python,
 * and forwards stdin/stdout/stderr directly to `python -u -m swar_clone.mcp_server`.
 */

import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const pluginRoot = process.env.PLUGIN_ROOT
  ? path.resolve(process.env.PLUGIN_ROOT)
  : path.resolve(__dirname, "..");

const pluginData = process.env.PLUGIN_DATA
  ? path.resolve(process.env.PLUGIN_DATA)
  : path.join(os.homedir(), ".swar-clone");

const isWin = process.platform === "win32";

function findPython() {
  const candidates = [];

  if (process.env.SWAR_CLONE_PYTHON) {
    candidates.push(process.env.SWAR_CLONE_PYTHON);
  }

  // Prefer plugin-managed isolated venvs first
  const venvRel = isWin ? ["Scripts", "python.exe"] : ["bin", "python"];
  candidates.push(path.join(pluginData, ".venv", ...venvRel));
  candidates.push(path.join(pluginRoot, ".venv", ...venvRel));

  for (const cand of candidates) {
    if (cand && fs.existsSync(cand)) {
      return cand;
    }
  }

  // Fall back to Python on PATH
  const pathNames = isWin ? ["python", "python3"] : ["python3", "python"];
  for (const exe of pathNames) {
    const probe = spawnSync(exe, ["--version"], { stdio: "ignore" });
    if (probe.status === 0) {
      return exe;
    }
  }

  return null;
}

const pythonExe = findPython();
if (!pythonExe) {
  process.stderr.write(
    "[swar-clone] Error: Python 3.10+ was not found on PATH.\n" +
      "Install Python 3.10–3.12 (https://www.python.org) or set SWAR_CLONE_PYTHON.\n"
  );
  process.exit(1);
}

const srcPath = path.join(pluginRoot, "src");
const existingPyPath = process.env.PYTHONPATH || "";
const pythonPath = existingPyPath
  ? `${srcPath}${path.delimiter}${existingPyPath}`
  : srcPath;

const childEnv = {
  ...process.env,
  PLUGIN_ROOT: pluginRoot,
  PLUGIN_DATA: pluginData,
  PYTHONPATH: pythonPath,
  PYTHONUNBUFFERED: "1",
  PYTHONIOENCODING: "utf-8",
};

const child = spawn(pythonExe, ["-u", "-m", "swar_clone.mcp_server"], {
  cwd: pluginRoot,
  env: childEnv,
  stdio: "inherit",
});

child.on("error", (err) => {
  process.stderr.write(`[swar-clone] Failed to launch MCP server: ${err.message}\n`);
  process.exit(1);
});

child.on("exit", (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal);
  } else {
    process.exit(code ?? 0);
  }
});

for (const sig of ["SIGINT", "SIGTERM"]) {
  process.on(sig, () => {
    if (!child.killed) {
      child.kill(sig);
    }
  });
}
