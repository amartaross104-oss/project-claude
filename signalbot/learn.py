"""Learning from trade outcomes WITHOUT fooling ourselves.

A context tag (e.g. 'against_4h') is turned into a blocking rule only if, across many trades:
  * both groups (with / without the tag) have >= MIN_N trades in the TRAIN part of the history;
  * the difference in mean R is significant after Benjamini-Hochberg correction (q <= 0.10) and at least MIN_EFFECT R;
  * the same sign holds on the later HOLDOUT part with p <= 0.20;
  * at most MAX_RULES rules are active. Everything is logged with its evidence, and rules are re-validated and retired
    when the evidence disappears. A single trade never changes anything.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from statistics import NormalDist

from .data import DATA_DIR
from .why import TAG_ORDER

PLAYBOOK_FILE = DATA_DIR / "playbook.json"
MIN_N, MIN_EFFECT, Q, HOLDOUT_P, MAX_RULES = 30, 0.15, 0.10, 0.20, 3


def _welch(a: np.ndarray, b: np.ndarray):
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if se == 0:
        return np.nan, np.nan
    t = (a.mean() - b.mean()) / se
    return float(t), float(2 * (1 - NormalDist().cdf(abs(t))))        # normal approximation (n is large)


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values); NaN stays NaN."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def tag_effects(data: pd.DataFrame, tags=TAG_ORDER, min_n: int = MIN_N) -> pd.DataFrame:
    """Mean R with vs without each tag. `data` needs column `r` and one boolean column per tag."""
    rows = []
    for t in tags:
        if t not in data:
            continue
        w, wo = data.loc[data[t].astype(bool), "r"].to_numpy(float), data.loc[~data[t].astype(bool), "r"].to_numpy(float)
        if len(w) < min_n or len(wo) < min_n:
            continue
        tt, p = _welch(w, wo)
        rows.append(dict(tag=t, n_with=len(w), mean_with=w.mean(), n_without=len(wo), mean_without=wo.mean(),
                         diff=w.mean() - wo.mean(), t=tt, p=p))
    out = pd.DataFrame(rows, columns=["tag", "n_with", "mean_with", "n_without", "mean_without", "diff", "t", "p"])
    out["q"] = bh_adjust(out["p"].to_numpy()) if len(out) else []
    return out.sort_values("p").reset_index(drop=True)


def propose(data: pd.DataFrame, split: float = 0.6) -> tuple[list[dict], pd.DataFrame]:
    """Blocking-rule candidates learned on the first `split` of the history and confirmed on the rest."""
    data = data.sort_values("time").reset_index(drop=True)
    cut = int(len(data) * split)
    train, hold = data.iloc[:cut], data.iloc[cut:]
    eff = tag_effects(train)
    hold_eff = tag_effects(hold, min_n=10).set_index("tag") if len(hold) else pd.DataFrame()
    rules = []
    for _, r in eff.iterrows():
        if not (r["q"] <= Q and r["diff"] <= -MIN_EFFECT):               # block only tags tied to WORSE results
            continue
        h = hold_eff.loc[r["tag"]] if r["tag"] in hold_eff.index else None
        if h is None or not (h["diff"] < 0 and h["p"] <= HOLDOUT_P):
            continue
        rules.append(dict(tag=r["tag"], action="block", train_diff=float(r["diff"]), train_q=float(r["q"]),
                          train_n=int(r["n_with"]), holdout_diff=float(h["diff"]), holdout_p=float(h["p"])))
    return rules[:MAX_RULES], eff


def load_playbook(path=PLAYBOOK_FILE) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def save_playbook(pb: dict, path=PLAYBOOK_FILE) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(pb, indent=1))


def apply_rules(rules: list[dict], tags: dict[str, bool]) -> list[str]:
    """Names of the learned rules that block a signal with these tags."""
    return [r["tag"] for r in rules if r.get("action") == "block" and tags.get(r["tag"])]


def update_playbook(pb: dict, instrument: str, data: pd.DataFrame, apply: bool = False, now: str | None = None) -> dict:
    """Re-validate existing rules, add newly supported ones (only if apply), and log everything."""
    now = now or datetime.now(timezone.utc).isoformat(timespec="minutes")
    entry = pb.setdefault(instrument, {"rules": [], "log": []})
    candidates, eff = propose(data)
    cand_tags = {c["tag"] for c in candidates}
    kept = []
    for r in entry["rules"]:                                             # retire rules whose evidence disappeared
        if r["tag"] in cand_tags:
            kept.append(r)
        else:
            entry["log"].append(dict(time=now, change="retired", tag=r["tag"], reason="no longer supported"))
    if apply:
        have = {r["tag"] for r in kept}
        for c in candidates:
            if c["tag"] not in have and len(kept) < MAX_RULES:
                kept.append({**c, "since": now})
                entry["log"].append(dict(time=now, change="added", tag=c["tag"], evidence=c))
    entry["rules"] = kept
    entry["n_trades"] = int(len(data))
    entry["updated"] = now
    return {"candidates": candidates, "effects": eff}


# ---- exit-profile learning (shadow profiles, see exits.py) -------------------------------------------------------
EXIT_MIN_N, EXIT_MIN_EFFECT = 100, 0.02          # signals needed; minimum gain in ATR units per signal


def exit_effects(shadow: pd.DataFrame, base: str = "base", split: float = 0.6) -> pd.DataFrame:
    """PAIRED P&L difference (ATR units) of every profile vs the baseline on train and holdout. `shadow`: time + one column per profile."""
    shadow = shadow.sort_values("time").reset_index(drop=True)
    cut = int(len(shadow) * split)
    rows = []
    for name in [c for c in shadow.columns if c not in ("time", base)]:
        d = (shadow[name] - shadow[base]).to_numpy(float)
        def stat(x):
            if len(x) < 2 or x.std(ddof=1) == 0:
                return np.nan, np.nan
            t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
            return float(t), float(2 * (1 - NormalDist().cdf(abs(t))))
        t_tr, p_tr = stat(d[:cut])
        t_ho, p_ho = stat(d[cut:])
        rows.append(dict(profile=name, n=len(d), mean_pnl=float(shadow[name].mean()), diff=float(d.mean()),
                         train_diff=float(d[:cut].mean()), train_p=p_tr, hold_diff=float(d[cut:].mean()) if len(d) > cut else np.nan,
                         hold_p=p_ho))
    out = pd.DataFrame(rows)
    if len(out):
        out["train_q"] = bh_adjust(out["train_p"].to_numpy())
    return out.sort_values("train_p").reset_index(drop=True) if len(out) else out


def propose_exit(shadow: pd.DataFrame, adoptable: dict | None = None) -> tuple[dict | None, pd.DataFrame]:
    """The best exit profile that passes every guardrail, or None."""
    from .exits import BASE, PROFILES

    ok_names = adoptable or {k: v for k, v in PROFILES.items() if v[2] is None and k != BASE}   # no break-even live
    eff = exit_effects(shadow)
    if eff.empty or len(shadow) < EXIT_MIN_N:
        return None, eff
    best = None
    for _, r in eff.iterrows():
        if r["profile"] not in ok_names:
            continue
        if not (r["train_q"] <= Q and r["train_diff"] >= EXIT_MIN_EFFECT and r["hold_diff"] > 0 and r["hold_p"] <= HOLDOUT_P):
            continue
        if best is None or r["diff"] > best["diff"]:
            best = r
    if best is None:
        return None, eff
    tp, sl, _ = ok_names[best["profile"]]
    return dict(profile=best["profile"], tp=tp, sl=sl, diff=float(best["diff"]), train_q=float(best["train_q"]),
                hold_diff=float(best["hold_diff"]), hold_p=float(best["hold_p"]), n=int(best["n"])), eff


def update_exit_playbook(pb: dict, instrument: str, shadow: pd.DataFrame, apply: bool = False, now: str | None = None) -> dict:
    now = now or datetime.now(timezone.utc).isoformat(timespec="minutes")
    entry = pb.setdefault(instrument, {"rules": [], "log": []})
    proposal, eff = propose_exit(shadow)
    cur = entry.get("exit")
    if cur and (not proposal or proposal["profile"] != cur["profile"]):       # evidence gone or a different winner
        entry["log"].append(dict(time=now, change="exit retired", profile=cur["profile"], reason="no longer the supported best"))
        entry.pop("exit")
    if apply and proposal and not entry.get("exit"):
        entry["exit"] = {**proposal, "since": now}
        entry["log"].append(dict(time=now, change="exit adopted", profile=proposal["profile"], evidence=proposal))
    entry["updated"] = now
    return {"proposal": proposal, "effects": eff}
