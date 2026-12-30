#!/usr/bin/env bash
# One-command setup for Zero-Click Headless Google Colab Voiceovers
# Supports macOS, Linux, and Windows WSL2 (Ubuntu).
set -euo pipefail

echo "=== 1. Installing uv (if needed) & official google-colab-cli ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# Include keyrings.alt so Linux & WSL2 persist your OAuth login without re-prompting
uv tool install --upgrade --with keyrings.alt google-colab-cli
export PATH="$HOME/.local/bin:$PATH"

echo ""
echo "=== 2. Verifying colab CLI installation ==="
colab version

echo ""
echo "=== 3. Installing Swar Clone plugin into Antigravity (if agy CLI is installed) ==="
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if command -v agy >/dev/null 2>&1; then
  agy plugin install "$SCRIPT_DIR" || echo "Note: run 'agy plugin install $SCRIPT_DIR' manually if needed."
else
  echo "agy CLI not detected on PATH — open Antigravity Desktop and install plugin from: $SCRIPT_DIR"
fi

echo ""
echo "=== 4. Next step (1-time Google AI Pro sign-in) ==="
echo "Run:"
echo "  colab usage"
echo ""
echo "Approve ALL checkboxes on the Google OAuth screen using your Google AI Pro account."
echo "You should see your 200 Compute Units balance!"
echo ""
echo "Optional (to use your Studio voices like 'My Voice v2'):"
echo "  python3 $SCRIPT_DIR/scripts/colab_cli_voiceover.py save-key"
echo ""
echo "Then test zero-click generation:"
echo "  python3 $SCRIPT_DIR/scripts/colab_cli_voiceover.py speak \\"
echo "    --studio-voice \"My Voice v2\" --language en \\"
echo "    --text \"Hello! This voiceover started and stopped Google Colab automatically.\" \\"
echo "    --out test_voiceover.wav"
