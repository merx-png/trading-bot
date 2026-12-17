"""Dati di mercato reali: prezzi da Alpaca, scorte di petrolio da EIA, posizioni COT dalla CFTC.

Le funzioni EIA e COT non bloccano mai il bot: se la fonte non risponde restituiscono None.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests

log = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")

EIA_URL = "https://api.eia.gov/v2/petroleum/stoc/wstk/data/"
EIA_SERIES = "WCESTUS1"  # scorte commerciali USA di greggio, escluso SPR, migliaia di barili
COT_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"  # COT disaggregato, solo futures
COT_WTI_CODE = "067651"  # WTI greggio, NYMEX


def is_crypto(symbol: str) -> bool:
    return "/" in symbol


def _clients():
    from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient

    key, secret = os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"]
    return StockHistoricalDataClient(key, secret), CryptoHistoricalDataClient(key, secret)


def _normalize(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out
    for sym, df in raw.groupby(level=0):
        df = df.droplevel(0)[["open", "high", "low", "close", "volume"]].astype(float)
        df.index = pd.to_datetime(df.index, utc=True)
        out[sym] = df.sort_index()
    return out


def get_daily_bars(symbols: list[str], days: int) -> dict[str, pd.DataFrame]:
    """Barre giornaliere. Per le azioni usa il feed IEX gratuito."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import CryptoBarsRequest, StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    stock_c, crypto_c = _clients()
    start = datetime.now(timezone.utc) - timedelta(days=days)
    out: dict[str, pd.DataFrame] = {}
    stocks = [s for s in symbols if not is_crypto(s)]
    cryptos = [s for s in symbols if is_crypto(s)]
    if stocks:
        # prezzi corretti per dividendi e split: altrimenti medie, ATR e rotture risultano falsate
        req = StockBarsRequest(symbol_or_symbols=stocks, timeframe=TimeFrame.Day, start=start, feed=DataFeed.IEX,
                               adjustment=Adjustment.ALL)
        out.update(_normalize(stock_c.get_stock_bars(req).df))
    if cryptos:
        req = CryptoBarsRequest(symbol_or_symbols=cryptos, timeframe=TimeFrame.Day, start=start)
        out.update(_normalize(crypto_c.get_crypto_bars(req).df))
    return out


def add_session_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge sessione (data di New York), ora locale e flag ultima barra della sessione regolare."""
    df = df.copy()
    ny = df.index.tz_convert(NY)
    df["session"] = ny.date
    df["ny_time"] = ny.strftime("%H:%M")
    # solo orario regolare 09:30-16:00
    df = df[(df["ny_time"] >= "09:30") & (df["ny_time"] < "16:00")].copy()
    df["eod"] = df["session"] != df["session"].shift(-1)
    df["bar_in_session"] = df.groupby("session").cumcount()
    return df


def get_intraday_bars(symbols: list[str], days: int) -> dict[str, pd.DataFrame]:
    """Barre da 15 minuti, orario regolare di New York."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    stock_c, _ = _clients()
    start = datetime.now(timezone.utc) - timedelta(days=days)
    req = StockBarsRequest(
        symbol_or_symbols=symbols, timeframe=TimeFrame(15, TimeFrameUnit.Minute), start=start, feed=DataFeed.IEX
    )
    return {s: add_session_columns(df) for s, df in _normalize(stock_c.get_stock_bars(req).df).items()}


def get_eia_crude_stocks(weeks: int = 160) -> pd.DataFrame | None:
    """Scorte settimanali USA di greggio (milioni di barili). Richiede EIA_API_KEY (gratuita)."""
    key = os.environ.get("EIA_API_KEY")
    if not key:
        log.info("EIA_API_KEY assente: strategia scorte disattivata")
        return None
    params = {
        "api_key": key,
        "frequency": "weekly",
        "data[0]": "value",
        "facets[series][]": EIA_SERIES,
        "sort[0][column]": "period",
        "sort[0][direction]": "desc",
        "length": weeks,
    }
    try:
        r = requests.get(EIA_URL, params=params, timeout=30)
        r.raise_for_status()
        rows = r.json()["response"]["data"]
        df = pd.DataFrame(rows)[["period", "value"]]
        df["period"] = pd.to_datetime(df["period"])
        df["stocks_mbbl"] = pd.to_numeric(df["value"]) / 1000.0
        return eia_features(df.drop(columns="value").sort_values("period").set_index("period"))
    except Exception as e:  # la fonte non deve mai fermare il bot
        log.warning("EIA non disponibile: %s", e)
        return None


def eia_features(df: pd.DataFrame) -> pd.DataFrame:
    """Variazione settimanale, media 5 settimane e 'sorpresa'.

    Il dato della settimana che finisce il venerdì esce il mercoledì successivo alle 10:30 ET.
    Lo rendiamo disponibile solo dal giovedì (periodo + 6 giorni) per evitare di usarlo in anticipo.
    """
    df = df.copy()
    df["change"] = df["stocks_mbbl"].diff()
    df["avg5_change"] = df["change"].rolling(5).mean().shift(1)
    df["surprise"] = df["change"] - df["avg5_change"]
    df["available_from"] = df.index + pd.Timedelta(days=6)
    return df.dropna()


def get_cot_wti(rows: int = 8) -> dict | None:
    """Posizione netta dei fondi (managed money) sul WTI, ultime settimane."""
    params = {
        "cftc_contract_market_code": COT_WTI_CODE,
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": rows,
    }
    try:
        r = requests.get(COT_URL, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        if not data:
            return None
        nets = [
            int(float(d["m_money_positions_long_all"])) - int(float(d["m_money_positions_short_all"])) for d in data
        ]
        return {
            "report_date": data[0]["report_date_as_yyyy_mm_dd"][:10],
            "managed_money_net": nets[0],
            "change_1w": nets[0] - nets[1] if len(nets) > 1 else None,
            "change_4w": nets[0] - nets[4] if len(nets) > 4 else None,
        }
    except Exception as e:
        log.warning("COT non disponibile: %s", e)
        return None
