#!/usr/bin/env bash
# Runs the signalbot server on Linux / Termux (proot Ubuntu) / a VPS.  Usage: bash scripts/termux/run_server.sh [server options]
# Example (same as the Windows scalp task):  bash scripts/termux/run_server.sh --gold-interval 15m --max-per-day 10 --stack 3
# The Telegram token and chat id are read from ~/.signalbot.env (chmod 600), never from this repo.  See docs/termux.md.
set -eu
cd "$(dirname "$0")/../.."
if [ -f "$HOME/.signalbot.env" ]; then
  . "$HOME/.signalbot.env"
fi
if [ -f .venv/bin/activate ]; then
  . .venv/bin/activate
fi
case " $* " in
  *" --dry-run "*) ;;                                          # a dry run sends nothing, so no credentials are needed
  *)
    : "${TELEGRAM_BOT_TOKEN:?TELEGRAM_BOT_TOKEN belum diset (lihat docs/termux.md, langkah token)}"
    : "${TELEGRAM_CHAT_ID:?TELEGRAM_CHAT_ID belum diset (lihat docs/termux.md, langkah token)}"
    ;;
esac
exec python -m signalbot server "$@"
