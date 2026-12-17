"""Backtest a eventi con costi, e validazione fuori campione.

Regole di esecuzione simulate:
- segnale alla chiusura della barra t, ingresso all'apertura della barra t+1;
- se nella stessa barra si toccano stop e obiettivo, conta lo stop (scelta prudente);
- in caso di gap oltre lo stop si esce all'apertura (peggiore dello stop);
- costi = commissione + slippage per lato.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .strategies import STRATEGIES, peers_for, universe_for


def run_symbol(df: pd.DataFrame, sig: pd.DataFrame, max_hold: int | None, cost_bps: float, symbol: str,
               close_open_at_end: bool = False) -> list[dict]:
    c = cost_bps / 10_000
    o, h, l, cl = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    entry_sig = sig["entry"].to_numpy()
    stop_d = sig["stop_dist"].to_numpy()
    tgt_d = sig["target_dist"].to_numpy()
    exit_sig = sig["exit_signal"].to_numpy()
    idx = df.index
    trades: list[dict] = []
    i, n = 0, len(df)
    while i < n - 1:
        if not entry_sig[i] or not np.isfinite(stop_d[i]) or stop_d[i] <= 0:
            i += 1
            continue
        j = i + 1
        entry = o[j]
        stop = entry - stop_d[i]
        target = entry + tgt_d[i] if np.isfinite(tgt_d[i]) else math.inf
        risk = entry - stop
        exit_px, reason = None, None
        while j < n:
            if l[j] <= stop:
                exit_px, reason = min(o[j], stop), "stop"
            elif h[j] >= target:
                exit_px, reason = max(o[j], target), "target"
            elif exit_sig[j]:
                exit_px, reason = cl[j], "signal"
            elif max_hold and (j - i) >= max_hold:
                exit_px, reason = cl[j], "time"
            if exit_px is not None:
                break
            j += 1
        if exit_px is None:  # posizione ancora aperta a fine dati
            if not close_open_at_end:
                break
            j, exit_px, reason = n - 1, cl[n - 1], "fine dati (ancora aperta)"
        entry_net, exit_net = entry * (1 + c), exit_px * (1 - c)
        trades.append(
            {
                "symbol": symbol,
                "entry_time": idx[i + 1],
                "exit_time": idx[j],
                "entry": round(float(entry_net), 6),
                "exit": round(float(exit_net), 6),
                "ret_pct": float((exit_net / entry_net - 1) * 100),
                "r": float((exit_net - entry_net) / risk) if risk > 0 else 0.0,
                "reason": reason,
            }
        )
        i = j + 1
    return trades


def metrics(trades: list[dict], risk_pct: float = 1.0) -> dict:
    if not trades:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "expectancy_r": 0.0, "max_dd_pct": 0.0,
                "total_return_pct": 0.0}
    r = np.array([t["r"] for t in trades])
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    equity = np.cumprod(1 + risk_pct / 100 * r)
    peak = np.maximum.accumulate(equity)
    dd = (equity / peak - 1).min() * 100
    return {
        "trades": int(len(r)),
        "win_rate": round(float((r > 0).mean() * 100), 1),
        "profit_factor": round(float(wins / losses), 2) if losses > 0 else 99.0,
        "expectancy_r": round(float(r.mean()), 3),
        "max_dd_pct": round(float(dd), 2),
        "total_return_pct": round(float((equity[-1] - 1) * 100), 2),
    }


def backtest_strategy(name: str, data: dict[str, pd.DataFrame], cfg: dict, eia=None) -> list[dict]:
    p = cfg["strategies"][name]
    b = cfg["backtest"]
    trades: list[dict] = []
    peers = peers_for(name, data, cfg)
    for sym in universe_for(name, cfg):
        df = data.get(sym)
        if df is None or len(df) < 50:
            continue
        cost = b["slippage_bps"] + (b.get("crypto_fee_bps", 25.0) if "/" in sym else b["commission_bps"])
        sig = STRATEGIES[name](df, p, eia=eia, peers=peers, symbol=sym)
        trades += [dict(t, strategy=name) for t in run_symbol(df, sig, p.get("max_hold_bars"), cost, sym)]
    return trades


def validate(cfg: dict, daily: dict, intraday: dict, eia=None) -> dict:
    """Divide ogni storico: primo 70% = nel campione, ultimo 30% = verifica fuori campione.

    I simboli con risultato negativo nel campione vengono esclusi. Poi la strategia è approvata solo se,
    sui simboli rimasti e fuori campione, ha abbastanza operazioni, profit factor sopra la soglia e
    aspettativa positiva.
    """
    bt = cfg["backtest"]
    risk_pct = cfg["risk"]["risk_per_trade_pct"]
    result = {}
    for name, p in cfg["strategies"].items():
        if not p.get("enabled", True):
            continue
        data = intraday if p["horizon"] == "intraday" else daily
        trades = backtest_strategy(name, data, cfg, eia=eia)
        times = [d.index for s, d in data.items() if s in universe_for(name, cfg) and len(d)]
        if not times or not trades:
            result[name] = {"validated": False, "reason": "dati o operazioni insufficienti", "symbols": [],
                            "in_sample": metrics([]), "out_of_sample": metrics([])}
            continue
        start = min(t[0] for t in times)
        end = max(t[-1] for t in times)
        cutoff = start + (end - start) * (1 - bt["oos_fraction"])
        ins = [t for t in trades if t["exit_time"] < cutoff]  # nessuna informazione dal periodo di verifica
        # I mercati si scelgono SOLO sul periodo nel campione: il fuori campione resta una verifica indipendente.
        symbols, per_symbol = [], {}
        for sym in sorted({t["symbol"] for t in trades}):
            ms = metrics([t for t in ins if t["symbol"] == sym], risk_pct)
            per_symbol[sym] = ms
            if not (ms["trades"] >= 5 and ms["expectancy_r"] < 0):
                symbols.append(sym)
        oos = [t for t in trades if t["entry_time"] >= cutoff and t["symbol"] in symbols]
        m_oos = metrics(oos, risk_pct)
        ok = (
            m_oos["trades"] >= p.get("min_trades_oos", bt["min_trades_oos"])
            and m_oos["profit_factor"] >= bt["min_profit_factor"]
            and m_oos["expectancy_r"] > 0
        )
        reason = "ok" if ok else (
            f"fuori campione: {m_oos['trades']} operazioni, PF {m_oos['profit_factor']}, "
            f"aspettativa {m_oos['expectancy_r']}R"
        )
        result[name] = {
            "validated": bool(ok),
            "reason": reason,
            "horizon": p["horizon"],
            "symbols": symbols if ok else [],
            "in_sample": metrics(ins, risk_pct),
            "out_of_sample": m_oos,
            "per_symbol_in_sample": per_symbol,
            "cutoff": cutoff.isoformat(),
        }
    return result
