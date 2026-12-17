"""Simulazione mese per mese del bot su prezzi storici reali (Yahoo Finance).

Per ogni mese:
  1. valida strategie e mercati SOLO con i dati precedenti a quel mese (bot.backtest.validate);
  2. prende le operazioni che le strategie approvate avrebbero aperto in quel mese;
  3. le passa per le regole del portafoglio: max 5 posizioni insieme, una per mercato,
     1% di rischio per operazione, max 20% del conto per posizione, costi da config.yaml.

Non simula: l'agente LLM (equivale al fallback approve_all), la strategia sulle scorte EIA (serve una
chiave), lo stop a -3% giornaliero, il potere d'acquisto. L'intraday c'è solo dove Yahoo fornisce barre
da 15 minuti (circa gli ultimi 59 giorni).

Uso:  python sim/simulate.py            (dati reali)
      python sim/simulate.py --synthetic (prova locale senza rete)
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot.backtest import run_symbol, validate  # noqa: E402
from bot.config import load_config  # noqa: E402
from bot.data import add_session_columns  # noqa: E402
from bot.strategies import STRATEGIES, peers_for, universe_for  # noqa: E402

OUT = ROOT / "sim" / "results"
DAILY = {"SPY": "SPY", "QQQ": "QQQ", "IWM": "IWM", "XLF": "XLF", "USO": "USO", "XLE": "XLE", "GLD": "GLD",
         "TLT": "TLT", "BTC/USD": "BTC-USD", "ETH/USD": "ETH-USD"}
INTRADAY = ["SPY", "QQQ", "USO", "XLE"]
LAST_MONTH = "2026-11"


# ------------------------------------------------------------------ dati

def _norm(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].astype(float).dropna()
    idx = pd.to_datetime(df.index)
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return df[~df.index.duplicated()].sort_index()


def download_real() -> tuple[dict, dict, list[str]]:
    import yfinance as yf

    notes = []
    daily = {}
    for sym, tick in DAILY.items():
        df = yf.download(tick, period="4y", interval="1d", auto_adjust=True, progress=False)
        if df is None or df.empty:
            notes.append(f"{sym}: nessun dato giornaliero da Yahoo")
            continue
        d = _norm(df)
        d.index = d.index + pd.Timedelta(hours=5)  # come Alpaca: barra datata a mezzanotte di New York
        daily[sym] = d
    intraday = {}
    for sym in INTRADAY:
        df = yf.download(sym, period="59d", interval="15m", auto_adjust=True, progress=False, prepost=False)
        if df is None or df.empty:
            notes.append(f"{sym}: nessun dato da 15 minuti da Yahoo")
            continue
        intraday[sym] = add_session_columns(_norm(df))
    return daily, intraday, notes


def synthetic() -> tuple[dict, dict, list[str]]:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2022-12-01", "2026-12-01", freq="D", tz="UTC") + pd.Timedelta(hours=5)
    daily = {}
    for i, sym in enumerate(DAILY):
        c = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(idx))))
        o = c * (1 + rng.normal(0, 0.002, len(idx)))
        daily[sym] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004, "low": np.minimum(o, c) * 0.996,
                                   "close": c, "volume": 1e6}, index=idx)
    intraday = {}
    for sym in INTRADAY:
        frames = []
        for d in pd.bdate_range("2026-09-20", "2026-11-30"):
            t = pd.date_range(d + pd.Timedelta(hours=9, minutes=30), periods=26, freq="15min", tz="America/New_York")
            c = 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.002, 26)))
            o = np.r_[c[0], c[:-1]]
            frames.append(pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001,
                                        "low": np.minimum(o, c) * 0.999, "close": c, "volume": 1e5},
                                       index=t.tz_convert("UTC")))
        intraday[sym] = add_session_columns(pd.concat(frames))
    return daily, intraday, ["DATI SINTETICI: prova tecnica, non risultati"]


# ------------------------------------------------------------------ simulazione

def candidate_trades(cfg: dict, daily: dict, intraday: dict) -> pd.DataFrame:
    """Tutte le operazioni possibili di ogni strategia (gli indicatori usano solo il passato)."""
    rows = []
    for name, p in cfg["strategies"].items():
        if name == "eia_inventory" or not p.get("enabled", True):
            continue
        data = intraday if p["horizon"] == "intraday" else daily
        for sym in universe_for(name, cfg):
            df = data.get(sym)
            if df is None or len(df) < 60:
                continue
            b = cfg["backtest"]
            cost = b["slippage_bps"] + (b.get("crypto_fee_bps", 25.0) if "/" in sym else b["commission_bps"])
            sig = STRATEGIES[name](df, p, peers=peers_for(name, data, cfg), symbol=sym)
            for t in run_symbol(df, sig, p.get("max_hold_bars"), cost, sym):
                pos = df.index.get_loc(t["entry_time"]) - 1  # barra del segnale
                stop_pct = float(sig["stop_dist"].iloc[pos]) / float(df["open"].iloc[pos + 1])
                rows.append(dict(t, strategy=name, horizon=p["horizon"], stop_pct=max(stop_pct, 0.003)))
    out = pd.DataFrame(rows)
    if len(out):
        out["entry_time"] = pd.to_datetime(out["entry_time"], utc=True)
        out["exit_time"] = pd.to_datetime(out["exit_time"], utc=True)
    return out.sort_values("entry_time").reset_index(drop=True) if len(out) else out


def slice_before(data: dict, t: pd.Timestamp) -> dict:
    return {s: d[d.index < t] for s, d in data.items()}


def simulate(cfg: dict, daily: dict, intraday: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Portafoglio unico su tutto il periodo: il limite di posizioni vale anche per quelle aperte nei mesi
    precedenti, e ogni guadagno o perdita conta nel mese in cui l'operazione si chiude."""
    r = cfg["risk"]
    trades = candidate_trades(cfg, daily, intraday)
    start = max(d.index[0] for d in daily.values()) + pd.DateOffset(months=13)  # serve storia per le medie a 200
    end = pd.Timestamp(LAST_MONTH + "-01", tz="UTC") + pd.offsets.MonthEnd(0)
    months = pd.period_range(start.tz_convert(None).to_period("M") + 1, end.tz_convert(None).to_period("M"), freq="M")

    taken_all, approvals = [], {}
    open_pos: list[dict] = []
    equity = cfg["account"]["starting_equity"]
    realized_by_month: dict[str, float] = {}
    for m in months:
        m0 = pd.Timestamp(m.start_time, tz="UTC")
        m1 = pd.Timestamp(m.end_time, tz="UTC")
        val = validate(cfg, slice_before(daily, m0), slice_before(intraday, m0), None)
        ok = {n: set(v["symbols"]) for n, v in val.items() if v.get("validated")}
        approvals[str(m)] = {n: sorted(s) for n, s in ok.items()}
        # capitale per dimensionare: quello realizzato fino a inizio mese
        equity_m = cfg["account"]["starting_equity"] + sum(v for k, v in realized_by_month.items() if k < str(m))
        cand = trades[(trades["entry_time"] >= m0) & (trades["entry_time"] <= m1)] if len(trades) else trades
        for t in cand.itertuples(index=False):
            if t.strategy not in ok or t.symbol not in ok[t.strategy]:
                continue
            open_pos = [p for p in open_pos if p["exit_time"] > t.entry_time]
            if len(open_pos) >= r["max_open_positions"] or any(p["symbol"] == t.symbol for p in open_pos):
                continue
            frac = min(r["risk_per_trade_pct"] / 100 / t.stop_pct, r["max_position_pct"] / 100)
            pnl = equity_m * frac * t.ret_pct / 100
            exit_month = str(t.exit_time.tz_convert(None).to_period("M"))
            rec = dict(t._asdict(), position_pct=round(frac * 100, 2), pnl_usd=round(pnl, 2), month=str(m),
                       exit_month=exit_month)
            open_pos.append(rec)
            taken_all.append(rec)
            realized_by_month[exit_month] = realized_by_month.get(exit_month, 0.0) + pnl

    monthly = []
    eq = cfg["account"]["starting_equity"]
    spy = daily.get("SPY")
    for m in months:
        m0 = pd.Timestamp(m.start_time, tz="UTC")
        m1 = pd.Timestamp(m.end_time, tz="UTC")
        closed = [x for x in taken_all if x["exit_month"] == str(m)]
        pnl_m = realized_by_month.get(str(m), 0.0)
        cum = np.cumsum([0] + [x["pnl_usd"] for x in sorted(closed, key=lambda x: x["exit_time"])]) + eq
        dd = float((cum / np.maximum.accumulate(cum) - 1).min() * 100)
        spy_ret = None
        if spy is not None:
            s = spy["close"]
            a, b2 = s[s.index < m0], s[s.index <= m1]
            if len(a) and len(b2):
                spy_ret = float((b2.iloc[-1] / a.iloc[-1] - 1) * 100)
        monthly.append({"month": str(m), "return_pct": round(pnl_m / eq * 100, 3), "trades": len(closed),
                        "max_dd_pct": round(dd, 2),
                        "strategies_active": ";".join(sorted(approvals[str(m)])) or "nessuna",
                        "spy_return_pct": round(spy_ret, 3) if spy_ret is not None else None})
        eq += pnl_m
    still_open = [x for x in taken_all if x["exit_month"] > LAST_MONTH]
    taken = pd.DataFrame(taken_all)
    if len(taken):
        taken["month"] = taken["exit_month"]  # i resoconti mensili usano il mese di chiusura
    approvals["_aperte_dopo_fine_periodo"] = len(still_open)
    return pd.DataFrame(monthly), taken, approvals


def summarize(monthly: pd.DataFrame, notes: list[str]) -> dict:
    ret = monthly["return_pct"].to_numpy()
    active = monthly[monthly["trades"] > 0]
    rng = np.random.default_rng(0)

    def ci(x):
        if len(x) == 0:
            return [None, None]
        boots = [(rng.choice(x, len(x)) > 0).mean() * 100 for _ in range(5000)]
        return [round(float(np.percentile(boots, 2.5)), 1), round(float(np.percentile(boots, 97.5)), 1)]

    spy = monthly["spy_return_pct"].dropna().to_numpy()
    return {
        "notes": notes,
        "months_tested": int(len(ret)),
        "months_with_trades": int(len(active)),
        "positive_months_pct": round(float((ret > 0).mean() * 100), 1) if len(ret) else None,
        "positive_months_ci95": ci(ret),
        "positive_months_pct_when_trading": round(float((active["return_pct"] > 0).mean() * 100), 1) if len(active) else None,
        "positive_when_trading_ci95": ci(active["return_pct"].to_numpy()),
        "mean_month_pct": round(float(ret.mean()), 3) if len(ret) else None,
        "median_month_pct": round(float(np.median(ret)), 3) if len(ret) else None,
        "worst_month": monthly.loc[monthly["return_pct"].idxmin()].to_dict() if len(ret) else None,
        "best_month": monthly.loc[monthly["return_pct"].idxmax()].to_dict() if len(ret) else None,
        "total_return_pct_compounded": round(float((np.prod(1 + ret / 100) - 1) * 100), 2) if len(ret) else None,
        "spy_positive_months_pct": round(float((spy > 0).mean() * 100), 1) if len(spy) else None,
        "spy_mean_month_pct": round(float(spy.mean()), 3) if len(spy) else None,
        "spy_total_return_pct_compounded": round(float((np.prod(1 + spy / 100) - 1) * 100), 2) if len(spy) else None,
        "months_bot_beat_spy_pct": round(float((monthly.dropna(subset=["spy_return_pct"]).eval(
            "return_pct > spy_return_pct")).mean() * 100), 1) if len(spy) else None,
    }


VARIANTS = {
    "A_attuale": {"desc": "Come prima: solo 1-5 giorni (+ intraday se approvato)",
                  "disable": ["trend_weekly", "momentum_rotation"], "risk": {}},
    "B_settimanali": {"desc": "A + operazioni di settimane, stessi limiti di rischio",
                      "disable": [], "risk": {}},
    "C_piu_esposizione": {"desc": "B con max 8 posizioni e 30% per posizione (rischio 1% per operazione)",
                          "disable": [], "risk": {"max_open_positions": 8, "max_position_pct": 30.0}},
    "D_piu_rischio": {"desc": "C con rischio 1,5% per operazione",
                      "disable": [], "risk": {"max_open_positions": 8, "max_position_pct": 30.0,
                                              "risk_per_trade_pct": 1.5}},
    "E_senza_rotazione": {"desc": "C senza la rotazione sui più forti (scelta fatta guardando questi stessi dati)",
                          "disable": ["momentum_rotation"],
                          "risk": {"max_open_positions": 8, "max_position_pct": 30.0}},
    "F_senza_rotazione_piu_rischio": {"desc": "E con rischio 1,5% per operazione",
                                      "disable": ["momentum_rotation"],
                                      "risk": {"max_open_positions": 8, "max_position_pct": 30.0,
                                               "risk_per_trade_pct": 1.5}},
}


def variant_cfg(base: dict, v: dict) -> dict:
    import copy

    cfg = copy.deepcopy(base)
    for n in v["disable"]:
        cfg["strategies"][n]["enabled"] = False
    cfg["risk"].update(v["risk"])
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "error.txt").unlink(missing_ok=True)
    try:
        base = load_config()
        daily, intraday, notes = synthetic() if args.synthetic else download_real()
        if len(daily) < 5:
            raise RuntimeError(f"Dati reali insufficienti: {len(daily)} mercati scaricati. {notes}")
        notes.append("Prezzi giornalieri da " + min(d.index[0] for d in daily.values()).date().isoformat()
                     + " a " + max(d.index[-1] for d in daily.values()).date().isoformat())
        if intraday:
            notes.append("Barre 15 min da " + min(d.index[0] for d in intraday.values()).date().isoformat())
        comparison = {}
        cols = ["entry_time", "exit_time", "symbol", "strategy", "horizon", "entry", "exit", "reason", "r",
                "position_pct", "pnl_usd"]
        for name, v in VARIANTS.items():
            cfg = variant_cfg(base, v)
            monthly, taken, approvals = simulate(cfg, daily, intraday)
            summary = summarize(monthly, notes)
            summary["description"] = v["desc"]
            if len(taken):
                summary["by_strategy"] = {
                    k: {"trades": int(len(g)), "pnl_usd": round(float(g["pnl_usd"].sum()), 2),
                        "win_pct": round(float((g["pnl_usd"] > 0).mean() * 100), 1)}
                    for k, g in taken.groupby("strategy")}
            comparison[name] = summary
            monthly.to_csv(OUT / f"monthly_{name}.csv", index=False)
            last = taken[taken["month"] == LAST_MONTH][cols] if len(taken) else pd.DataFrame(columns=cols)
            last.to_csv(OUT / f"last_month_journal_{name}.csv", index=False)
            if name == "B_settimanali":
                summary["approvals_by_month"] = approvals
        (OUT / "variants.json").write_text(json.dumps(comparison, indent=1, default=str, ensure_ascii=False))
        for name, sm in comparison.items():
            print(name, {k: sm[k] for k in ("positive_months_pct", "mean_month_pct", "total_return_pct_compounded")})
        return 0
    except Exception:
        (OUT / "error.txt").write_text(traceback.format_exc())
        print(traceback.format_exc())
        return 0  # il workflow deve comunque salvare error.txt


if __name__ == "__main__":
    sys.exit(main())
