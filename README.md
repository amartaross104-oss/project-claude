# signalbot — AI trade-signal prototype (forex + crypto)

Research prototype. **Not financial advice. It does not currently have a proven edge (see Results).**

## Pipeline
`data` (Binance public API for crypto, Yahoo Finance for forex) → `features` (RSI, EMA, MACD, ATR,
Bollinger, returns, time) → `labels` (triple-barrier: TP = SL = 1.5×ATR, max 24 bars, entry at next
open) → `model` (LightGBM, purged expanding-window walk-forward) → `backtest` (one position at a time,
costs included, results in R-multiples, compared with a random-side baseline) → `signal` (+ optional Telegram).

## Usage
```bash
pip install -r requirements.txt
python -m signalbot fetch BTCUSDT            # download + cache data (crypto: *USDT, forex: EURUSD etc.)
python -m signalbot backtest EURUSD          # walk-forward out-of-sample backtest
python -m signalbot signal ETHUSDT           # signal for the last closed bar
TELEGRAM_BOT_TOKEN=... TELEGRAM_CHAT_ID=... python -m signalbot signal BTCUSDT --notify
python -m pytest
```
Key flags: `--margin` (main trade filter: P(dir) − P(opposite)), `--thr`, `--tp-mult`, `--horizon`, `--cost-bps`.

## Signal quality gates (why the bot may stay silent)
A model signal is only sent if it passes **both** layers:
1. **SOP checklist** (`signalbot/sop.py`): trend (EMA50/EMA200 + close vs EMA50), RSI not extreme (70/30),
   volatility within the 20–90th percentile of the last 500 bars, round-trip cost <= 0.15 R, and for forex an
   08:00–17:00 UTC entry session. The message shows each rule as OK/X.
2. **Strategy health gate** (`signalbot/health.py`): a fresh walk-forward backtest (after costs) must show
   >= 50 OOS trades, profit factor >= 1.2, positive expectancy, statistical significance (t >= 1.64), an edge over
   random sides, and positive expectancy recently (180 days; 365 for daily).
`python -m signalbot health EURUSD --interval 4h` shows the verdict; `--no-sop` / `--no-health-gate` disable a layer
(not recommended). **Current verdict: all four tested pairs (BTC, ETH, EURUSD, GBPUSD on 4h) FAIL the gate
(PF 0.70–0.79), so the bot sends nothing.** That is intended: no demonstrated edge, no signal.
No gate can guarantee profit; it only stops signals from a strategy that is not currently working.

## Telegram alerts
1. In Telegram, chat with **@BotFather** → `/newbot` → copy the **bot token**.
2. Open your new bot and press **Start** (for a group/channel: add the bot, post a message; a channel needs the bot as admin).
3. `export TELEGRAM_BOT_TOKEN=...` then `python -m signalbot chatid` → copy the `TELEGRAM_CHAT_ID`.
4. `export TELEGRAM_CHAT_ID=...` then `python -m signalbot telegram-test` (you should get a message).
5. Run the watcher (checks right after every bar close, sends only new signals, no repeats while a same-side trade is "open"):
```bash
python -m signalbot watch BTCUSDT ETHUSDT --interval 4h            # live, keeps running
python -m signalbot watch BTCUSDT --interval 4h --dry-run --once    # preview without sending
```
Keep it running 24/7 on a VPS / always-on machine (e.g. `tmux`, `systemd`, or Docker), or use `--once` from cron
(`5 */4 * * *`). Secrets stay in environment variables; never commit them. `data/` (cache + dedupe state) is git-ignored.

## Daily timeframe + funding rate (tested)
`--interval 1d` (crypto since 2019, forex since 2016) and `--funding` (Binance perpetual funding-rate features from
the public archive, crypto only). On 1d costs are only ~0.03-0.05 R, so results sit near break-even, but no variant
shows a statistically significant edge. Best-looking variant: ETHUSDT 1d + funding + SOP, 57 trades, PF 1.27,
+0.10 R/trade, but t = 0.83, 95% CI [-0.13, +0.32] R and -0.11 R over the last year: consistent with luck after trying
many variants. The health gate therefore also requires t >= 1.64 (one-sided 95%) and blocks all four pairs.

## Trend-following mode (rule-based, no ML)
`python -m signalbot trend BTCUSDT ETHUSDT --system 2` (1 = Turtle 20/10, 2 = 55/20; daily). Donchian breakout entry at
the next open, stop 2 ATR, exit on the opposite channel. No fitted parameters; both systems were fixed before testing.
Findings (2016/2019-2026): crypto longs are positive (pooled t about 1.8-1.9) but driven by 2020 and by crypto's bull
market (BTC x9, ETH x13 buy&hold), roughly flat over the last 2 years; crypto shorts and all forex are not profitable.
No single pair reaches t >= 1.64 on its own, so the per-symbol, per-direction health gate (>= 30 trades, PF >= 1.2,
expectancy > 0, t >= 1.64, positive last 2 years) blocks every signal by default. `--paper` still emits breakout signals,
clearly labelled PAPER / UNVALIDATED, so the idea can be forward-tested without risking money.
```bash
python -m signalbot trend BTCUSDT ETHUSDT --system 2 --paper --notify --loop   # checks after each daily close (00:00 UTC)
python -m signalbot trend BTCUSDT ETHUSDT --system 2 --paper --dry-run          # preview only
```
Each breakout bar is sent at most once. Use crypto only for paper trading; forex has no edge here.

## Automatic daily run (pick ONE)
**A) Windows Task Scheduler (free, your PC must be on at the scheduled time).** In PowerShell, from the project folder:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\setup_task.ps1
Start-ScheduledTask -TaskName SignalbotTrendPaper      # test now
Get-Content data\task.log -Tail 30                      # see what happened
```
The script asks for the bot token (hidden) and Chat ID and stores them as user environment variables.
**B) GitHub Actions** (`.github/workflows/trend-signal.yml`, no PC needed): add repository secrets `TELEGRAM_BOT_TOKEN` and
`TELEGRAM_CHAT_ID`; it runs daily 00:20 UTC. Without the secrets it only does a dry run, so A and B never double-send
unless you set the secrets in both. Use "Run workflow" with `send_test` to verify the secrets.

## Scalping mode (15m, UNVALIDATED)
`python -m signalbot scalp BTCUSDT --once --dry-run` (drop `--dry-run` to send; without `--once` it loops every 15 min).
BTC 15m, ML model, horizon 16 bars (4 h), settings fixed before testing. Walk-forward since May 2024: ~7.5 signals/day,
expectancy +0.04 R before fees but -0.18 R at 8 bps and -0.50 R at 20 bps round trip (profit factor 0.69 / 0.32).
Break-even needs fees + spread + slippage below ~2 bps. Every message carries an UNVALIDATED label; `--max-per-day`
(default 6) caps messages per UTC day; `--sop` adds the SOP checklist (about 0.5 signals/day, still negative).
Windows: run `scripts\windows\setup_task.ps1` first, then `scripts\windows\setup_scalp_task.ps1` (every 15 minutes).
The scalp message is short: direction, Entry (reference price = last close), Julat masuk (entry zone = entry +/- 0.25 ATR; do not
chase outside it), TP, SL (both 1.5 ATR from entry), expiry (16 bars = 4 h), the UNVALIDATED label and the daily counter.
`--full-message` restores the detailed format with model probabilities.

## No pop-up windows
The scheduled tasks start through `wscript.exe` + `scripts\windows\run_hidden.vbs`, so no CMD window appears. If you set the
tasks up with an older version, run `powershell -ExecutionPolicy Bypass -File scripts\windows\hide_windows.ps1` once.

## Pattern study
`python scripts/pattern_study.py` tests 16 textbook patterns (14 candlestick patterns plus double top/bottom, `signalbot/patterns.py`)
on BTC, ETH, EURUSD, GBPUSD at 1h/4h/1d, net of costs: 0 of 146 tests are significantly positive (3.7 would be by chance),
57 are significantly negative, mean -0.11 R. Patterns are not wired into the bot. See `docs/trading-knowledge.md`.

## Automatic paper-trade ledger
Every scalp / trend signal that is sent is recorded in `data/paper_trades.csv` and tracked until it finishes; no real
money needed. Entry = open of the next bar, only if inside the entry zone (else "terlepas"/missed); TP/SL are checked on
each bar's high/low, both in one bar counts as SL, a gap through the SL fills at the open, scalp trades expire after 16 bars,
trend trades follow the Donchian exit. Results are stored gross in R and fees are applied in the report (8 and 20 bps).
A short Telegram message is sent when a trade finishes ("TP KENA" / "SL KENA" / "TAMAT MASA" / "TERLEPAS").
```bash
python -m signalbot report                 # summary + last trades (add --mode scalp|trend, --notify)
```
The ledger logic is tested to agree with the backtest barrier outcomes bar for bar (`tests/test_ledger.py`).
Trades are resolved one bar after they finish, so an alert can come up to one bar (15 min for scalp) late.

## Updating on Windows (one command)
`powershell -ExecutionPolicy Bypass -File scripts\windows\update.ps1` downloads the latest code from the public GitHub branch
and copies it over the folder; `data\` and the scheduled tasks are untouched. It never runs automatically, so code only
changes when you run it.

## Simulated $100 account
`python -m signalbot report` starts with a simulated account built from the ledger: start $100, every entered signal uses 10% of
the CURRENT balance as margin (profits compound), leverage is chosen so a stop-out loses about 2% of the balance (cap 100x),
fees (10 bps round trip) are charged on the position notional, an isolated-margin trade can lose at most its margin, funding and
slippage are ignored. It is recomputed from `data/paper_trades.csv` each time and also written to `data/paper_account.csv`
(every trade: margin, leverage, P/L in USD, balance). Close alerts show the USD result and the new balance.
Options: `--start --margin-pct --risk-pct --max-lev --fee-bps`.

## Autopilot, "why" and learning
`python -m signalbot auto --once` trades gold (Yahoo GC=F, 1h) while the gold market is open (Sun 22:00 - Fri 21:00 UTC, i.e. Mon 06:00 -
Sat 05:00 Malaysia) and a crypto pair chosen once per weekend (movement per fee, liquidity floor; `markets.py`) when it is closed.
Messages are exploration/paper only. Each signal stores its market context; each finished trade stores best/worst excursion and a
plain-language 'why' (shown in the close alert). `python -m signalbot learn [--history SYMBOL] [--apply]` finds which factors really
separate TP from SL (train/holdout, FDR correction, minimum effect, max 3 rules) and saves blocking rules to `data/playbook.json`.
Windows: `scripts\windows\setup_auto_task.ps1` registers the hourly task.

## Test messages
`python -m signalbot demo XAUUSD --interval 1h` sends a TEST signal in exactly the real autopilot format (gold: distances, market-context line);
`--close` also sends sample TP and SL messages with the why-explanation and simulated USD result; `--dry-run` only prints.

## Learning the TP/SL placement
Every real signal is also simulated with alternative exit profiles ("shadow": `signalbot/exits.py`, e.g. TP 3 / SL 1.5 ATR) once its horizon
has passed. `python -m signalbot learn --exits [--apply]` compares them with the baseline on the same entries (paired, train 60% /
holdout 40%, BH-FDR, minimum gain 0.02 ATR, at least 100 signals) and only then switches the signal levels to a profile
(stored in `data/playbook.json`, with the evidence and a retirement rule). Study script: `scripts/exit_study.py`.

## Gold levels match your broker
Gold signals are computed on COMEX futures (GC=F) prices; the message shows actual levels (Entry with entry zone, TP, SL, each with its distance).
If your broker's price differs, run `python -m signalbot gold-offset 7.7` (offset = broker price - the 'Entry' price in the message, read at the same moment):
all gold levels in the messages are then shifted by it. Only the displayed text changes; ledger, account and backtests stay in futures prices.

## Gold scalping, lots and stacking
`python -m signalbot auto --once --gold-interval 15m --max-per-day 10 --stack 3`: gold on 15-minute bars (Yahoo GC=F keeps only 60 days of 15m data,
so a model is trained on that window) with a 4 hour horizon; `--stack N` allows up to N same-direction entries open at once.
Windows: `setup_auto_task.ps1 -Scalp` registers the 15-minute task (`run_auto_scalp.cmd`).
Position size for gold is in LOTS: `python -m signalbot lot 0.01 [--broker-leverage 500] [--cent] [--start 100]`. 0.01 lot = 1 oz, so each $1 move = $1.
Messages show the dollar loss/gain at the SL/TP and the margin; the simulated account uses lots with real free-margin limits (entries are skipped when
margin is missing; the balance cannot go below zero). Other symbols keep the USD-margin sizing.

## Where the files live
`python -m signalbot data-folder "C:\\Users\\Lenovo\\OneDrive\\Desktop\\AI TEST RUN"` keeps every AI-trade file there (paper_trades.csv, paper_account.csv,
playbook.json, settings.json, state, logs) and puts the market data downloaded from Binance/Yahoo in its `server` subfolder; existing files are moved
(never overwritten). `--server PATH` puts the market cache elsewhere (recommended outside OneDrive: the candle files are large and rewritten on
every run); `--no-move` leaves existing files. The choice is stored in `.signalbot_home` (git-ignored, survives updates); `python -m signalbot where`
shows what is in use. The Windows run scripts write their logs to the same folder.

## Weekly profit/loss report (chart + Excel)
`python -m signalbot weekly-report [--notify] [--demo]` writes `Laporan_<date>.png` (balance curve, drawdown, weekly P/L, every trade, per instrument)
and `Laporan_<date>.xlsx` (Ringkasan with the picture, Trade with the 'why' of each trade, Mingguan with a native chart, Graf with an editable balance
chart) into `<AI-trade folder>\\Laporan Mingguan`; `--notify` also sends the chart to Telegram; `--demo` previews it with invented trades.
Built from the ledger through the simulated account (so it matches `report`); times in Malaysia time, weeks Monday-Sunday.
Windows: `setup_weekly_report_task.ps1` (default Sunday 21:00; `-Day`, `-Time`). Needs matplotlib and openpyxl (in requirements.txt).

## One server for everything (phone / VPS / laptop)
`python -m signalbot server [--gold-interval 15m --max-per-day 10 --stack 3]` runs every job in ONE process, with no Task Scheduler: the
autopilot (hourly, or every 15 minutes with `--gold-interval 15m`, 2 minutes after the bar closes), the daily trend check + account summary (08:20)
and the weekly chart + Excel (Sunday 21:00), all in Malaysia time (`--daily-time`, `--weekly-day`, `--weekly-time`). `--dry-run` logs instead of
sending and records nothing. A daily/weekly job missed while the server was off is made up once on the next start (never on the very first start);
a failed report is retried up to 3 times, 10 minutes apart; a missed autopilot check is skipped (a stale signal is worthless). A lock file
(`server.lock`, refreshed by a heartbeat) stops a second server on the same data folder; `--force` overrides a lock you know is dead. Log: `server.log`.
**Run ONE host at a time** (disable the Windows tasks first): two hosts with separate data folders would send duplicate messages and split the ledger.
Moving host: `python -m signalbot data-export [file.zip]` then `data-import file.zip [--overwrite]`, or `data-import --from-telegram` (fetches the newest
`signalbot-data-*.zip` that YOUR chat sent to the bot in the last 24 h; other chats are ignored). Only the small trade files travel; import accepts
known file names only. Phone via Termux: see `docs/termux.md` (UNTESTED on Android); `scripts/termux/run_server.sh` is the Linux runner.

## Speed
Data refresh is incremental (only bars after the cached ones are downloaded; `fetch` does a full download).
`demo` takes ~1-2 s, `watch` waits 5 s after a bar closes for crypto (Binance candles are final immediately)
and 60 s for forex (Yahoo lags ~1 min). The health gate retrains walk-forward models and takes longer, but only runs
when a signal has already passed the SOP.

## Results (1h, walk-forward OOS, default settings, costs: crypto 20 bps, forex 2 bps round trip)
| Symbol | Trades | Win rate | Expectancy | Random-side baseline |
|---|---|---|---|---|
| BTCUSDT | ~2800 | 49.5% | −0.23 R | −0.24 R |
| ETHUSDT | ~2860 | 51.3% | −0.13 R | −0.16 R |
| EURUSD | ~1900 | 49.7% | −0.13 R | −0.14 R |
| GBPUSD | ~1900 | 49.3% | −0.13 R | −0.13 R |

Honest reading: the model is only marginally better than random sides (BTC AUC ≈ 0.52, EURUSD ≈ 0.49),
and costs make every setup lose. Zero-cost expectancy is ≈ 0 R, which also confirms the accounting is correct.
A margin sweep (0.05–0.20) did not change that; further tuning on the same OOS data would just be overfitting.

## Results (4h, same method, horizon 12 bars chosen before looking at results)
| Symbol | Trades | Win rate | Expectancy | Random-side baseline | Model edge |
|---|---|---|---|---|---|
| BTCUSDT | 876 | 47.0% | −0.14 R | −0.11 R | −0.03 R |
| ETHUSDT | 839 | 47.4% | −0.11 R | −0.08 R | −0.03 R |
| EURUSD | 549 | 50.3% | −0.07 R | −0.07 R | −0.00 R |
| GBPUSD | 551 | 47.0% | −0.10 R | −0.05 R | −0.05 R |

4h cuts the cost drag (fewer trades, wider stops) but the model still adds nothing over random sides,
so every pair still loses. Forex 4h bars are resampled from Yahoo 1h data (Yahoo has no native 4h).
Use `--interval 4h` on `fetch`, `backtest` and `signal`.

## Ideas that might help (test each with the same walk-forward harness)
- Daily timeframe (4h was tested, still no edge); lower-cost venues/pairs.
- Extra data: funding rate / open interest (crypto), economic calendar, news sentiment (LLM).
- Regime filters, meta-labelling, per-symbol models, longer history.
- Always paper trade for weeks before risking real money.

## Known simplifications
Entry at next open without slippage modelling beyond the flat cost; both-barriers-in-one-candle counted as a loss;
Yahoo hourly forex has no real volume; no position-size/leverage/margin limits.
