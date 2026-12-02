#!/usr/bin/env bash
# Runs any signalbot command with the saved Telegram credentials and the virtualenv.
# Usage: bash scripts/termux/run_cli.sh data-import --from-telegram      (see docs/termux.md)
set -eu
cd "$(dirname "$0")/../.."
if [ -f "$HOME/.signalbot.env" ]; then
  . "$HOME/.signalbot.env"
fi
if [ -f .venv/bin/activate ]; then
  . .venv/bin/activate
fi
exec python -m signalbot "$@"
