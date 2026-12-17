"""Simulazione completa delle routine con un broker finto: nessuna rete, nessun ordine reale."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

import bot.main as m
from bot.agent import Agent
from bot.journal import Journal
from conftest import make_daily


class FakeBroker:
    def __init__(self):
        self.acct = {"equity": 100_000.0, "last_equity": 100_000.0, "buying_power": 200_000.0, "cash": 100_000.0}
        self.pos = {}
        self.orders = []
        self.closed = []
        self.last_px = {}
        self.fail_close = False
        self.bot_entries = {}
        self.stops = []
        self.fills = {}

    def account(self):
        return dict(self.acct)

    def positions(self):
        return {k: dict(v) for k, v in self.pos.items()}

    def buy(self, symbol, qty, stop, target, horizon, cid):
        self.orders.append((symbol, qty, stop, target, horizon, cid))
        key = symbol.replace("/", "")
        self.pos[key] = {"symbol": key, "qty": qty, "avg_entry": 100.0, "current_price": 100.0,
                         "unrealized_pl": 0.0, "market_value": qty * 100.0, "crypto": "/" in symbol}

    def ensure_stop(self, symbol, qty, stop):
        self.stops.append((symbol, stop))
        return True

    def find_bot_entry(self, key):
        return self.bot_entries.get(key)

    def order_fill(self, cid):
        return self.fills.get(cid)

    def close(self, symbol, stop_price=None, qty=None):
        if self.fail_close:
            raise RuntimeError("insufficient qty available")
        self.closed.append(symbol)
        self.pos.pop(symbol.replace("/", ""), None)

    def close_all(self):
        self.pos.clear()

    def exit_fill_price(self, symbol, after, client_id=None):
        return 97.0

    def latest_price(self, symbol):
        return self.last_px.get(symbol)

    def order_exists(self, cid):
        return False

    def clock(self):
        return SimpleNamespace(is_open=True)

    def session_today(self, day):
        return SimpleNamespace(open=datetime(2026, 12, 17, 9, 30), close=datetime(2026, 12, 17, 16, 0))


def breakout_daily(seed=0):
    df = make_daily(n=420, seed=seed, drift=0.001)
    hi = df["high"].max()
    df.iloc[-1, df.columns.get_loc("close")] = hi * 1.02
    df.iloc[-1, df.columns.get_loc("high")] = hi * 1.03
    return df


@pytest.fixture
def env(tmp_path, monkeypatch, cfg):
    j = Journal(tmp_path / "state", tmp_path / "dash")
    b = FakeBroker()
    daily = {"SPY": breakout_daily(), "QQQ": make_daily(n=420, seed=5)}
    validation = {
        "trend_breakout": {"validated": True, "symbols": ["SPY", "QQQ"], "out_of_sample": {"trades": 20}},
        "orb_intraday": {"validated": True, "symbols": ["SPY"], "out_of_sample": {"trades": 20}},
    }
    monkeypatch.setattr(m, "get_daily_bars", lambda symbols, days: {s: daily[s] for s in symbols if s in daily})
    monkeypatch.setattr(m, "get_intraday_bars", lambda symbols, days: {})
    monkeypatch.setattr(m, "get_eia_crude_stocks", lambda: None)
    monkeypatch.setattr(m, "get_cot_wti", lambda: None)
    monkeypatch.setattr(m, "load_validation", lambda: validation)
    monkeypatch.setattr(m, "ny_now", lambda: datetime(2026, 12, 17, 9, 40, tzinfo=m.NY))
    cfg = dict(cfg, agent=dict(cfg["agent"], enabled=False))
    return SimpleNamespace(j=j, b=b, cfg=cfg, factory=lambda: Agent(cfg))


def test_plan(env):
    assert m.plan(env.b, env.cfg, env.j) == "open"
    env.j.run["open_date"] = "2026-12-17"
    assert m.plan(env.b, env.cfg, env.j) == "check"


def test_open_enters_breakout_with_stop(env):
    m.routine_open(env.b, env.factory, env.cfg, env.j)
    spy = [o for o in env.b.orders if o[0] == "SPY"]
    assert len(spy) == 1
    sym, qty, stop, target, horizon, cid = spy[0]
    assert sym == "SPY" and horizon == "swing" and qty > 0 and stop < target
    assert env.j.positions["SPY"]["risk_usd"] <= 1000.01
    assert env.j.run["intraday_allowed"] == ["SPY"]


def test_sync_records_broker_stop(env):
    m.routine_open(env.b, env.factory, env.cfg, env.j)
    m.routine_check(env.b, env.cfg, env.j, market_open=False)
    assert env.j.positions["SPY"]["confirmed"] is True
    env.b.pos.clear()  # lo stop è scattato sul broker
    m.routine_check(env.b, env.cfg, env.j, market_open=False)
    assert "SPY" not in env.j.positions
    t = env.j.trades[-1]
    assert t["exit_price"] == 97.0 and t["pnl_usd"] < 0


def test_daily_loss_halts_and_blocks_entries(env):
    m.routine_open(env.b, env.factory, env.cfg, env.j)
    env.b.acct["equity"] = 96_000.0
    m.routine_check(env.b, env.cfg, env.j, market_open=True)
    assert env.b.pos == {} and env.j.run["halted_date"] == "2026-12-17"
    n = len(env.b.orders)
    env.j.run.pop("open_date")
    m.routine_open(env.b, env.factory, env.cfg, env.j)
    assert len(env.b.orders) == n


def test_close_routine_closes_intraday_and_snapshots(env):
    env.b.buy("QQQ", 10, 99, 102, "intraday", "x")
    env.j.open_position("QQQ", {"symbol": "QQQ", "strategy": "orb_intraday", "horizon": "intraday",
                                "entry_time": datetime.now(timezone.utc).isoformat(), "entry_price": 100.0,
                                "qty": 10, "stop_price": 99, "target_price": 102, "risk_usd": 10,
                                "confirmed": True})
    m.routine_close(env.b, env.factory, env.cfg, env.j)
    assert "QQQ" in env.b.closed and "QQQ" not in env.j.positions
    assert env.j.equity[-1]["date"] == "2026-12-17"
    assert env.j.run["close_date"] == "2026-12-17"
    env.j.save({"mode": "close"})


def test_crypto_stop_managed_by_bot(env):
    env.b.buy("BTC/USD", 0.1, 95, None, "swing", "c")
    env.j.open_position("BTCUSD", {"symbol": "BTC/USD", "strategy": "trend_breakout", "horizon": "swing",
                                   "entry_time": datetime.now(timezone.utc).isoformat(), "entry_price": 100.0,
                                   "qty": 0.1, "stop_price": 95.0, "target_price": None, "risk_usd": 0.5,
                                   "confirmed": True})
    env.b.pos["BTCUSD"]["current_price"] = 94.0
    m.routine_check(env.b, env.cfg, env.j, market_open=False)
    assert "BTC/USD" in env.b.closed and env.j.trades[-1]["exit_reason"] == "stop crypto"


def test_intraday_from_yesterday_closed_at_check(env):
    env.b.buy("SPY", 10, 99, 102, "intraday", "y")
    env.j.open_position("SPY", {"symbol": "SPY", "strategy": "orb_intraday", "horizon": "intraday",
                                "entry_time": "2026-12-16T15:00:00+00:00", "entry_price": 100.0, "qty": 10,
                                "stop_price": 99, "target_price": 102, "risk_usd": 10, "confirmed": True})
    m.routine_check(env.b, env.cfg, env.j, market_open=False)
    assert "SPY" in env.j.positions  # a mercato chiuso non manda ordini
    m.routine_check(env.b, env.cfg, env.j, market_open=True)
    assert "SPY" not in env.j.positions and "SPY" in env.b.closed


def test_late_close_offhours_keeps_intraday_for_tomorrow(env):
    env.b.buy("QQQ", 10, 99, 102, "intraday", "z")
    env.j.open_position("QQQ", {"symbol": "QQQ", "strategy": "orb_intraday", "horizon": "intraday",
                                "entry_time": datetime.now(timezone.utc).isoformat(), "entry_price": 100.0,
                                "qty": 10, "stop_price": 99, "target_price": 102, "risk_usd": 10,
                                "confirmed": True})
    m.routine_close(env.b, env.factory, env.cfg, env.j, market_open=False)
    assert "QQQ" in env.j.positions and env.j.events[-2]["kind"] == "warning"


def test_orphan_position_closed(env):
    env.b.pos["IWM"] = {"symbol": "IWM", "qty": 5, "avg_entry": 200.0, "current_price": 200.0,
                        "unrealized_pl": 0.0, "market_value": 1000.0, "crypto": False}
    m.routine_check(env.b, env.cfg, env.j, market_open=False)
    assert "IWM" in env.b.pos  # borsa chiusa: niente ordini a mercato
    m.routine_check(env.b, env.cfg, env.j, market_open=True)
    assert "IWM" not in env.b.pos


def test_failed_close_retries_instead_of_overnight(env):
    env.b.buy("QQQ", 10, 99, 102, "intraday", "w")
    env.j.open_position("QQQ", {"symbol": "QQQ", "strategy": "orb_intraday", "horizon": "intraday",
                                "entry_time": datetime.now(timezone.utc).isoformat(), "entry_price": 100.0,
                                "qty": 10, "stop_price": 99, "target_price": 102, "risk_usd": 10,
                                "confirmed": True})
    env.b.fail_close = True
    m.routine_close(env.b, env.factory, env.cfg, env.j, market_open=True)
    assert env.j.run.get("close_date") is None and "QQQ" in env.j.positions
    env.b.fail_close = False
    m.routine_close(env.b, env.factory, env.cfg, env.j, market_open=True)
    assert env.j.run["close_date"] == "2026-12-17" and "QQQ" not in env.j.positions


def test_stop_recomputed_on_live_price(env):
    env.b.last_px["SPY"] = 200.0
    m.routine_open(env.b, env.factory, env.cfg, env.j)
    sym, qty, stop, target, horizon, cid = [o for o in env.b.orders if o[0] == "SPY"][0]
    assert stop < 200 < target and env.j.positions["SPY"]["entry_price"] == 200.0


def test_lost_state_adopts_instead_of_closing(env):
    env.b.pos["SPY"] = {"symbol": "SPY", "qty": 50, "avg_entry": 100.0, "current_price": 101.0,
                        "unrealized_pl": 50.0, "market_value": 5050.0, "crypto": False}
    env.b.bot_entries["SPY"] = {"horizon": "swing", "strategy": "trend_breakout",
                                "entry_time": "2026-12-17T14:40:00+00:00", "client_order_id": "sw-trend_breakout-SPY-20261217",
                                "entry_price": 100.0, "stop_price": 96.0, "target_price": 108.0}
    m.routine_check(env.b, env.cfg, env.j, market_open=True)
    assert "SPY" in env.b.pos and env.j.positions["SPY"]["stop_price"] == 96.0
    assert env.b.stops == [("SPY", 96.0)]  # lo stop viene rimesso sul broker se manca
    # e non riapre lo stesso simbolo
    m.routine_open(env.b, env.factory, env.cfg, env.j)
    assert not [o for o in env.b.orders if o[0] == "SPY"]


def test_fast_stop_before_first_sync_is_counted(env):
    env.j.open_position("QQQ", {"symbol": "QQQ", "strategy": "orb_intraday", "horizon": "intraday",
                                "entry_time": "2026-12-17T15:00:00+00:00", "entry_price": 100.0, "qty": 10,
                                "stop_price": 99, "target_price": 102, "risk_usd": 10, "confirmed": False,
                                "client_order_id": "in-orb_intraday-QQQ-20261217"})
    env.b.fills["in-orb_intraday-QQQ-20261217"] = (10, 100.0)
    m.routine_check(env.b, env.cfg, env.j, market_open=True)
    assert env.j.trades and env.j.trades[-1]["symbol"] == "QQQ" and env.j.trades[-1]["pnl_usd"] < 0


def test_daily_loss_ignored_offhours(env):
    env.b.buy("SPY", 10, 90, 120, "swing", "a")
    env.j.open_position("SPY", {"symbol": "SPY", "strategy": "trend_breakout", "horizon": "swing",
                                "entry_time": datetime.now(timezone.utc).isoformat(), "entry_price": 100.0,
                                "qty": 10, "stop_price": 90, "target_price": 120, "risk_usd": 100,
                                "confirmed": True})
    env.b.acct["equity"] = 90_000.0
    m.routine_check(env.b, env.cfg, env.j, market_open=False)
    assert "SPY" in env.b.pos and "halted_date" not in env.j.run


def test_client_order_id_is_daily_and_deterministic(env):
    m.routine_open(env.b, env.factory, env.cfg, env.j)
    cid = [o for o in env.b.orders if o[0] == "SPY"][0][5]
    assert cid == "sw-trend_breakout-SPY-20261217"


def test_failed_liquidation_is_retried(env):
    m.routine_open(env.b, env.factory, env.cfg, env.j)
    env.b.acct["equity"] = 96_000.0
    env.b.fail_close = True
    m.routine_check(env.b, env.cfg, env.j, market_open=True)
    assert env.j.run["halted_date"] == "2026-12-17" and env.b.pos  # chiusura non riuscita
    assert "SPY" in env.j.positions  # non registrata come chiusa
    env.b.fail_close = False
    m.routine_check(env.b, env.cfg, env.j, market_open=True)
    assert env.b.pos == {} and "SPY" not in env.j.positions


def test_live_account_refused(cfg, monkeypatch):
    from bot.broker import Broker, LiveAccountError

    monkeypatch.setenv("ALPACA_PAPER", "false")
    with pytest.raises(LiveAccountError):
        Broker(cfg)
