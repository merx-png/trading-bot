"""Stato del bot (cartella state/) e dati della dashboard (docs/data/). Tutto in JSON leggibile."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import DASH_DATA, STATE_DIR


def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Journal:
    def __init__(self, state_dir: Path = STATE_DIR, dash_dir: Path = DASH_DATA):
        self.state_dir, self.dash_dir = state_dir, dash_dir
        self.positions: dict = _read(state_dir / "positions.json", {})
        self.run: dict = _read(state_dir / "run_state.json", {})
        self.trades: list = _read(dash_dir / "trades.json", [])
        self.events: list = _read(dash_dir / "events.json", [])
        self.equity: list = _read(dash_dir / "equity.json", [])
        self.reviews: list = _read(dash_dir / "reviews.json", [])

    # --- eventi e operazioni ---
    def event(self, kind: str, message: str, **data) -> None:
        self.events.append({"time": now_iso(), "kind": kind, "message": message, **data})
        self.events = self.events[-500:]

    def open_position(self, key: str, info: dict) -> None:
        self.positions[key] = info

    def record_exit(self, key: str, exit_price: float | None, reason: str) -> dict | None:
        pos = self.positions.pop(key, None)
        if pos is None:
            return None
        entry = pos.get("entry_price") or 0.0
        qty = pos.get("qty") or 0.0
        pnl = (exit_price - entry) * qty if exit_price and entry else None
        risk = pos.get("risk_usd") or 0.0
        trade = {
            **{k: pos.get(k) for k in ("symbol", "strategy", "horizon", "entry_time", "entry_price", "qty",
                                         "stop_price", "target_price", "agent_reason")},
            "exit_time": now_iso(),
            "exit_price": exit_price,
            "exit_reason": reason,
            "pnl_usd": round(pnl, 2) if pnl is not None else None,
            "ret_pct": round((exit_price / entry - 1) * 100, 3) if exit_price and entry else None,
            "r": round(pnl / risk, 2) if pnl is not None and risk > 0 else None,
        }
        self.trades.append(trade)
        return trade

    def snapshot_equity(self, day: str, equity: float) -> None:
        self.equity = [e for e in self.equity if e["date"] != day] + [{"date": day, "equity": round(equity, 2)}]

    def add_review(self, day: str, review: dict) -> None:
        self.reviews = [r for r in self.reviews if r["date"] != day] + [{"date": day, **review}]
        self.reviews = self.reviews[-120:]

    def save(self, status: dict | None = None) -> None:
        _write(self.state_dir / "positions.json", self.positions)
        _write(self.state_dir / "run_state.json", self.run)
        _write(self.dash_dir / "trades.json", self.trades)
        _write(self.dash_dir / "events.json", self.events)
        _write(self.dash_dir / "equity.json", self.equity)
        _write(self.dash_dir / "reviews.json", self.reviews)
        if status is not None:
            _write(self.dash_dir / "status.json", {"updated": now_iso(), **status})


def save_validation(result: dict, dash_dir: Path = DASH_DATA) -> None:
    _write(dash_dir / "validation.json", {"updated": now_iso(), "strategies": result})


def load_validation(dash_dir: Path = DASH_DATA) -> dict | None:
    data = _read(dash_dir / "validation.json", None)
    return data["strategies"] if data else None
