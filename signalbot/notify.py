"""Optional Telegram delivery. Credentials come from environment variables only."""
from __future__ import annotations

import os

import requests

API = "https://api.telegram.org/bot{token}/{method}"
FILE_API = "https://api.telegram.org/file/bot{token}/{path}"


def _token() -> str:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN (get it from @BotFather)")
    return token


def send_telegram(text: str) -> None:
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not chat:
        raise RuntimeError("Set TELEGRAM_CHAT_ID (run: python -m signalbot chatid)")
    r = requests.post(API.format(token=_token(), method="sendMessage"),
                      json={"chat_id": chat, "text": text}, timeout=15)
    r.raise_for_status()


def send_telegram_photo(path, caption: str = "") -> None:
    """Send an image (the weekly chart) with a short caption."""
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not chat:
        raise RuntimeError("Set TELEGRAM_CHAT_ID (run: python -m signalbot chatid)")
    with open(path, "rb") as f:
        r = requests.post(API.format(token=_token(), method="sendPhoto"), data={"chat_id": chat, "caption": caption[:1000]},
                          files={"photo": f}, timeout=60)
    r.raise_for_status()


def redact(text: str) -> str:
    """requests puts the full URL (with the bot token) in its error messages: never print one unredacted."""
    tok = os.environ.get("TELEGRAM_BOT_TOKEN") or ""
    return text.replace(tok, "<token>") if tok else text


def latest_document(chat_id, prefix: str = "signalbot-data-", suffix: str = ".zip", max_bytes: int = 20_000_000):
    """Newest matching file that the OWNER's chat sent to the bot (anyone can message a bot, so other chats are ignored).
    offset=-100 asks for the most recent 100 pending updates (Telegram keeps them 24 hours; older ones are discarded)."""
    r = requests.get(API.format(token=_token(), method="getUpdates"), params={"offset": -100, "limit": 100}, timeout=20)
    r.raise_for_status()
    best = None
    for u in r.json().get("result", []):
        msg = u.get("message") or {}
        doc = msg.get("document") or {}
        name = doc.get("file_name") or ""
        if str((msg.get("chat") or {}).get("id")) != str(chat_id) or not doc.get("file_id"):
            continue
        if not (name.startswith(prefix) and name.endswith(suffix)) or int(doc.get("file_size") or 0) > max_bytes:
            continue
        if best is None or u.get("update_id", 0) > best["update_id"]:
            best = {"update_id": u.get("update_id", 0), "file_id": doc["file_id"], "name": name, "size": int(doc.get("file_size") or 0)}
    return best


def download_file(file_id: str, dest) -> None:
    """Download a file the bot can see (Bot API limit: 20 MB) to `dest`."""
    r = requests.get(API.format(token=_token(), method="getFile"), params={"file_id": file_id}, timeout=20)
    r.raise_for_status()
    path = r.json()["result"]["file_path"]
    with requests.get(FILE_API.format(token=_token(), path=path), stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(65536):
                f.write(chunk)


def find_chat_ids() -> list[tuple[int, str]]:
    """Chats that recently messaged the bot (send it any message first, e.g. /start)."""
    r = requests.get(API.format(token=_token(), method="getUpdates"), timeout=15)
    r.raise_for_status()
    seen: dict[int, str] = {}
    for u in r.json().get("result", []):
        msg = u.get("message") or u.get("channel_post") or {}
        chat = msg.get("chat")
        if chat:
            seen[chat["id"]] = chat.get("title") or chat.get("username") or chat.get("first_name", "")
    return list(seen.items())
