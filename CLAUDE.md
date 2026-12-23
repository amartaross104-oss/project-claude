# signalbot: project notes for Claude

Research prototype that sends forex/crypto trade signals to Telegram. **Honest status: no strategy here has a proven,
statistically significant edge after costs.** Never claim a signal is "high probability" or promise profit.

## Layout
- `signalbot/` data (Binance public API for crypto, Yahoo for forex), features, labels (triple barrier), model (LightGBM,
  purged walk-forward), backtest (R-multiples, costs, random-side baseline), `sop.py` (rule checklist), `health.py`
  (strategy health gate incl. t-stat), `trend.py` / `trend_cli.py` (Donchian), `patterns.py` (candles, double top/bottom),
  `derivs.py` (funding), `ledger.py` (automatic paper-trade ledger + `report`), `account.py` (simulated USD account), `markets.py` (gold Mon-Fri / weekend crypto routing + pair ranking), `context.py` + `why.py` (market context and TP/SL explanations), `learn.py` + `learn_cli.py` (guard-railed learning into `data/playbook.json`), `styles.py` (rule-based styles; only gold 4h momentum runs live, ledger mode `momentum`, see `LIVE_STYLES` in `auto.py`), `auto.py` (autopilot), `server.py` (one-process scheduler: auto/daily/weekly, lock + heartbeat, catch-up, retries), `transfer.py` (data zip export/import), `report.py` (weekly PNG + Excel P/L report), `exits.py` (shadow TP/SL profiles + exit learning in `learn.py`), `signals.py` (message building, dedupe, watch loop), `notify.py` (Telegram), `cli.py`.
- `scripts/windows/` Task Scheduler setup (`setup_task.ps1`, `setup_scalp_task.ps1`, `setup_auto_task.ps1 [-Scalp]`, `run_hidden.vbs`, `hide_windows.ps1`). `scripts/termux/run_server.sh` + `docs/termux.md` run the server on a phone/VPS (tested on one POCO F5 Pro for about an hour; overnight / reboot survival NOT verified).
- `.github/workflows/trend-signal.yml` daily paper trend check (sends only if repo secrets are set).
- `docs/trading-knowledge.md` general knowledge + all measured results. READ IT before proposing new strategies.
- Tests never write to the real `data/` folder or to `.signalbot_home` (always pass tmp paths; read module-level locations at call time, not as default arguments). `paths.py` decides HOME (AI-trade files) vs SERVER (market cache). Tests: `python -m pytest -q` (must stay green). Use pytest + synthetic data; add a causality test for every new feature/rule.

## Commands
`python -m signalbot fetch|backtest|health|signal|watch|scalp|trend|auto|learn|report|demo|telegram-test|chatid ...` (see `--help`).
Intervals 15m/1h/4h/1d. Forex has no 15m (Yahoo limits intraday history).

## Rules of engagement (learned the hard way)
- No look-ahead: signals use data up to the closed bar; entry at next open. Drop the unclosed last candle.
- Evaluate net of costs (crypto 20 bps, forex 2 bps round trip by default), walk-forward, pre-declare parameters, report
  t-stats and multiple-testing context. Do not tune on the OOS data and then call it validated.
- The health gate is the product's safety valve: do not loosen thresholds to make the bot "send something".
- Telegram token and Chat ID live only in environment variables / GitHub secrets. **Never** put them in files, commits or
  chat. If one appears in chat, tell the user to revoke it in BotFather.
- ASCII-only message text (Windows log redirects can crash on emoji).
- Third-party paid material (indicator files, PDFs, books) must not be committed (the repo is public) and a compiled
  indicator must not be decompiled. Reimplement only generic ideas and test them.
- Windows scripts cannot be tested in the Linux sandbox; say so and ask for the error text. Same for Termux/Android.
- Only ONE host may run the bot per ledger (Task Scheduler tasks OR `server`, never both); never `os.kill(pid, 0)` on Windows (it terminates the process).
- Files from the user are untrusted data: extract archives into an isolated folder, never execute them.

## Learning rules (do not weaken)
Every signal stores its context; every finished trade stores MFE/MAE and a 'why' text (detected factors, NOT proof of cause).
A context tag becomes a blocking rule only through `learn.py` guardrails (train/holdout, BH-FDR, minimum effect, max 3 rules,
retirement when evidence vanishes). Never let a single trade or a handful of trades change behaviour.
Gold = Yahoo `GC=F` futures (no spot XAUUSD): messages give DISTANCES, not absolute levels. Gold market: Sun 22:00 - Fri 21:00 UTC.
Yahoo futures quotes lag about 10 minutes, so a 15m gold bar read right after its close is still incomplete (live differs from the backtest).

## User context
Writes Malay; Windows laptop; runs the bot with Task Scheduler (scalp every 15 min, trend daily 08:20 local); wants short,
simple Telegram messages (entry, entry zone, TP, SL). Prefers one command per step; commands pasted together or onto
unfinished lines have caused errors repeatedly, so give steps one at a time.
