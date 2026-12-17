"""Risk manager. Regole fisse da config.yaml. Ha sempre l'ultima parola sulle decisioni dell'agente."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Sized:
    qty: float
    stop_price: float
    target_price: float | None
    risk_usd: float
    notional: float


def size_position(
    equity: float,
    buying_power: float,
    entry: float,
    stop_dist: float,
    target_dist: float | None,
    cfg: dict,
    crypto: bool = False,
) -> Sized | None:
    """Dimensione della posizione in base al rischio massimo per operazione e ai tetti di esposizione."""
    r = cfg["risk"]
    if entry <= 0 or equity <= 0:
        return None
    stop_dist = max(stop_dist, entry * r["min_stop_distance_pct"] / 100)
    if stop_dist >= entry:
        return None
    qty_risk = equity * r["risk_per_trade_pct"] / 100 / stop_dist
    qty_cap = equity * r["max_position_pct"] / 100 / entry
    qty_bp = max(buying_power, 0) * 0.95 / entry
    qty = min(qty_risk, qty_cap, qty_bp)
    qty = math.floor(qty * 1e6) / 1e6 if crypto else math.floor(qty)
    if qty <= 0 or (crypto and qty * entry < 10):  # Alpaca: ordine crypto minimo 10 $ circa
        return None
    target = entry + target_dist if target_dist and math.isfinite(target_dist) else None
    return Sized(
        qty=qty,
        stop_price=round(entry - stop_dist, 2 if not crypto else 4),
        target_price=round(target, 2 if not crypto else 4) if target else None,
        risk_usd=round(qty * stop_dist, 2),
        notional=round(qty * entry, 2),
    )


def daily_loss_breached(equity: float, last_equity: float, cfg: dict) -> bool:
    if last_equity <= 0:
        return False
    return (equity / last_equity - 1) * 100 <= -cfg["risk"]["max_daily_loss_pct"]


def filter_candidates(candidates: list[dict], open_symbols: set[str], cfg: dict) -> tuple[list[dict], list[dict]]:
    """Tiene al massimo max_open_positions posizioni totali, una per simbolo. Restituisce (accettati, scartati)."""
    max_pos = cfg["risk"]["max_open_positions"]
    held = set(open_symbols)
    accepted, rejected = [], []
    for c in candidates:
        key = c["symbol"].replace("/", "")  # stessa forma usata per le posizioni (BTC/USD -> BTCUSD)
        if key in held:
            rejected.append(dict(c, risk_reason="posizione già aperta sul simbolo"))
        elif len(held) >= max_pos:
            rejected.append(dict(c, risk_reason=f"limite di {max_pos} posizioni raggiunto"))
        else:
            accepted.append(c)
            held.add(key)
    return accepted, rejected
