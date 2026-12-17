"""Strategie. Ognuna restituisce, per ogni barra chiusa, se c'è un segnale di ingresso e i parametri di rischio.

Colonne in uscita:
  entry        bool   segnale alla chiusura della barra (si entra alla barra dopo)
  stop_dist    float  distanza dello stop dal prezzo di ingresso (in prezzo)
  target_dist  float  distanza dell'obiettivo (NaN = nessun obiettivo fisso)
  exit_signal  bool   uscita anticipata alla chiusura della barra
Tutte le strategie sono solo long.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import atr, rsi, session_vwap, sma


def _frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"entry": False, "stop_dist": np.nan, "target_dist": np.nan, "exit_signal": False}, index=df.index
    )


def trend_breakout(df: pd.DataFrame, p: dict, **_) -> pd.DataFrame:
    """Rottura del massimo di N giorni in un trend rialzista."""
    out = _frame(df)
    a = atr(df)
    prior_high = df["high"].rolling(p["lookback"]).max().shift(1)
    trend = df["close"] > sma(df["close"], p["trend_sma"])
    out["entry"] = (df["close"] > prior_high) & trend & a.notna()
    out["stop_dist"] = p["stop_atr"] * a
    out["target_dist"] = p["target_atr"] * a
    out["exit_signal"] = df["close"] < sma(df["close"], 20)
    return out


def rsi2_reversion(df: pd.DataFrame, p: dict, **_) -> pd.DataFrame:
    """Ritorno alla media: forte ribasso di breve (RSI a 2 periodi) dentro un trend di lungo rialzista."""
    out = _frame(df)
    a = atr(df)
    trend = df["close"] > sma(df["close"], p["trend_sma"])
    out["entry"] = trend & (rsi(df["close"], 2) < p["rsi_entry"]) & a.notna()
    out["stop_dist"] = p["stop_atr"] * a
    out["exit_signal"] = df["close"] > sma(df["close"], p["exit_sma"])
    return out


def align_eia(df: pd.DataFrame, eia: pd.DataFrame | None) -> pd.DataFrame:
    """Per ogni barra giornaliera, l'ultimo dato EIA già pubblicato e se è appena uscito."""
    res = pd.DataFrame(index=df.index, data={"surprise": np.nan, "new_report": False})
    if eia is None or eia.empty:
        return res
    rep = eia.rename_axis("period").reset_index()[["period", "available_from", "surprise"]].sort_values("available_from")
    bars = pd.DataFrame({"date": df.index.tz_convert(None).normalize()}, index=df.index)
    merged = pd.merge_asof(
        bars.sort_values("date"), rep, left_on="date", right_on="available_from", direction="backward"
    )
    merged.index = df.index
    res["surprise"] = merged["surprise"].values
    res["new_report"] = (merged["period"] != merged["period"].shift(1)) & merged["period"].notna()
    return res


def eia_inventory(df: pd.DataFrame, p: dict, eia: pd.DataFrame | None = None, **_) -> pd.DataFrame:
    """Calo delle scorte USA di greggio più forte del solito -> rialzo atteso sugli strumenti petroliferi."""
    out = _frame(df)
    if eia is None or eia.empty:
        return out
    ev = align_eia(df, eia)
    a = atr(df)
    out["entry"] = (
        ev["new_report"]
        & (ev["surprise"] <= -p["surprise_threshold_mbbl"])
        & (df["close"] > sma(df["close"], 20))
        & a.notna()
    )
    out["stop_dist"] = p["stop_atr"] * a
    out["target_dist"] = p["target_atr"] * a
    return out


def orb_intraday(df: pd.DataFrame, p: dict, **_) -> pd.DataFrame:
    """Rottura del range dei primi 30 minuti, sopra il VWAP. Una sola entrata al giorno per simbolo.

    Richiede le colonne di add_session_columns (session, ny_time, bar_in_session, eod).
    """
    out = _frame(df)
    n = p["opening_bars"]
    first = df["bar_in_session"] < n
    or_high = df["high"].where(first).groupby(df["session"]).transform("max")
    or_low = df["low"].where(first).groupby(df["session"]).transform("min")
    vwap = session_vwap(df)
    cond = (
        (df["bar_in_session"] >= n)
        & (df["ny_time"] <= p["last_entry_time"])
        & (df["close"] > or_high)
        & (df["close"] > vwap)
        & ~df["eod"]
    )
    # solo la prima rottura della giornata
    first_break = cond & (cond.groupby(df["session"]).cumsum() == 1)
    stop = (df["close"] - or_low).clip(lower=df["close"] * 0.002)
    out["entry"] = first_break
    out["stop_dist"] = stop
    out["target_dist"] = p["target_r"] * stop
    out["exit_signal"] = df["eod"]  # sempre chiuso entro fine giornata
    return out


def trend_weekly(df: pd.DataFrame, p: dict, **_) -> pd.DataFrame:
    """Trend di settimane: rottura del massimo di 55 giorni con medie 50 > 200.
    Si esce quando il prezzo scende sotto il minimo degli ultimi 20 giorni (stop che segue il trend)."""
    out = _frame(df)
    a = atr(df)
    c = df["close"]
    prior_high = df["high"].rolling(p["entry_lookback"]).max().shift(1)
    prior_low = df["low"].rolling(p["exit_lookback"]).min().shift(1)
    out["entry"] = (c > prior_high) & (sma(c, 50) > sma(c, 200)) & a.notna()
    out["stop_dist"] = p["stop_atr"] * a
    out["exit_signal"] = c < prior_low
    return out


def momentum_rotation(df: pd.DataFrame, p: dict, peers: dict | None = None, symbol: str | None = None,
                      **_) -> pd.DataFrame:
    """Rotazione sui mercati più forti: ogni venerdì si tengono i top_n per rendimento degli ultimi ~6 mesi,
    solo se sopra la media a 200 giorni. Si esce quando il mercato scivola fuori dai migliori."""
    out = _frame(df)
    # le crypto servono solo come termine di confronto: il venerdì sera non c'è una routine di apertura
    # per comprarle subito, quindi il bot reale non potrebbe seguire il segnale come nel backtest
    if not peers or symbol not in peers or "/" in symbol:
        return out
    days = df.index.tz_convert(None).normalize()

    def calendar_momentum(c: pd.Series) -> pd.Series:
        """Rendimento su ~6 mesi di CALENDARIO, uguale per azioni (5 giorni a settimana) e crypto (7)."""
        c = c.set_axis(c.index.tz_convert(None).normalize())
        c = c[~c.index.duplicated()]
        past = c.reindex(c.index - pd.Timedelta(days=p["lookback_days"]), method="ffill")
        return c / past.to_numpy() - 1

    mom = pd.DataFrame({s: calendar_momentum(c) for s, c in peers.items()})
    mom = mom[~mom.index.duplicated()].reindex(days, method="ffill")
    mom.index = df.index
    rank = mom.rank(axis=1, ascending=False)[symbol]
    a = atr(df)
    c = df["close"]
    friday = pd.Series(df.index.tz_convert("America/New_York").dayofweek == 4, index=df.index)
    strong = (rank <= p["top_n"]) & (mom[symbol] > 0) & (c > sma(c, 200))
    out["entry"] = friday & strong & a.notna()
    out["stop_dist"] = p["stop_atr"] * a
    out["exit_signal"] = friday & ((rank > p["top_n"] + 1) | (c < sma(c, 200)))
    return out


STRATEGIES = {
    "trend_breakout": trend_breakout,
    "rsi2_reversion": rsi2_reversion,
    "eia_inventory": eia_inventory,
    "orb_intraday": orb_intraday,
    "trend_weekly": trend_weekly,
    "momentum_rotation": momentum_rotation,
}


def universe_for(name: str, cfg: dict) -> list[str]:
    u = cfg["universe"]
    if name == "orb_intraday":
        return u["intraday"]
    if name == "eia_inventory":
        return u["oil"]
    return u["swing_stocks"] + u["swing_crypto"]


def peers_for(name: str, data: dict, cfg: dict) -> dict | None:
    """Prezzi di chiusura di tutti i mercati, per le strategie che confrontano i mercati tra loro."""
    if name != "momentum_rotation":
        return None
    return {s: data[s]["close"] for s in universe_for(name, cfg) if s in data and len(data[s])}
