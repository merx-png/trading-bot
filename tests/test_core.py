import math

import numpy as np
import pandas as pd

from bot.agent import Agent
from bot.backtest import metrics, run_symbol, validate
from bot.data import eia_features
from bot.indicators import atr, rsi
from bot.risk import daily_loss_breached, filter_candidates, size_position
from bot.strategies import STRATEGIES, align_eia, orb_intraday, trend_breakout
from conftest import make_daily, make_intraday


def test_indicators_ranges():
    df = make_daily()
    r = rsi(df["close"], 2).dropna()
    assert ((r >= 0) & (r <= 100)).all()
    assert (atr(df).dropna() > 0).all()


def test_no_lookahead_trend_breakout(cfg):
    df = make_daily(seed=3)
    p = cfg["strategies"]["trend_breakout"]
    full = trend_breakout(df, p)
    cut = trend_breakout(df.iloc[:300], p)
    # i segnali fino alla barra 299 non cambiano se aggiungo dati futuri
    pd.testing.assert_series_equal(full["entry"].iloc[:300], cut["entry"], check_names=False)


def test_backtest_stop_first_and_costs():
    idx = pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC")
    df = pd.DataFrame({"open": [100, 100, 100, 100], "high": [101, 112, 101, 101],
                       "low": [99, 94, 99, 99], "close": [100, 100, 100, 100], "volume": 1}, index=idx)
    sig = pd.DataFrame({"entry": [True, False, False, False], "stop_dist": [5.0] * 4,
                        "target_dist": [10.0] * 4, "exit_signal": [False] * 4}, index=idx)
    t = run_symbol(df, sig, 5, cost_bps=0, symbol="X")
    assert t[0]["reason"] == "stop" and math.isclose(t[0]["exit"], 95)  # stop e obiettivo nella stessa barra: vince lo stop
    t2 = run_symbol(df, sig, 5, cost_bps=10, symbol="X")
    assert t2[0]["ret_pct"] < t[0]["ret_pct"]


def test_backtest_gap_below_stop():
    idx = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
    df = pd.DataFrame({"open": [100, 100, 90], "high": [100, 101, 91], "low": [100, 99, 88],
                       "close": [100, 100, 90], "volume": 1}, index=idx)
    sig = pd.DataFrame({"entry": [True, False, False], "stop_dist": [5.0] * 3,
                        "target_dist": [np.nan] * 3, "exit_signal": [False] * 3}, index=idx)
    t = run_symbol(df, sig, 5, 0, "X")
    assert t[0]["exit"] == 90  # gap: esce all'apertura, peggio dello stop


def test_metrics_empty_and_basic():
    assert metrics([])["trades"] == 0
    m = metrics([{"r": 2.0}, {"r": -1.0}])
    assert m["profit_factor"] == 2.0 and m["win_rate"] == 50.0


def test_sizing_respects_limits(cfg):
    s = size_position(100_000, 400_000, 100.0, 2.0, 4.0, cfg)
    assert s.qty == 200  # tetto 20% dell'equity (500 azioni a rischio 1% superano il tetto)
    assert s.risk_usd <= 1000 + 1e-6
    s2 = size_position(100_000, 400_000, 100.0, 10.0, None, cfg)
    assert s2.qty == 100 and s2.target_price is None  # 1% di rischio con stop a 10$
    assert size_position(100_000, 0, 100.0, 2.0, None, cfg) is None  # niente buying power
    c = size_position(100_000, 400_000, 60_000.0, 1500.0, None, cfg, crypto=True)
    assert c.qty == round(c.qty, 6) and c.qty * 60_000 <= 20_000 + 1


def test_min_stop_distance(cfg):
    s = size_position(100_000, 400_000, 100.0, 0.01, None, cfg)
    assert math.isclose(100 - s.stop_price, 0.3, abs_tol=0.01)


def test_daily_loss(cfg):
    assert daily_loss_breached(96_900, 100_000, cfg)
    assert not daily_loss_breached(97_100, 100_000, cfg)


def test_filter_candidates(cfg):
    cands = [{"symbol": s, "strategy": "x"} for s in ["A", "B", "BTC/USD", "C", "D", "E"]]
    acc, rej = filter_candidates(cands, {"BTCUSD"}, cfg)
    assert [c["symbol"] for c in acc] == ["A", "B", "C", "D"]
    assert len(rej) == 2


def test_eia_alignment_has_no_lookahead():
    weeks = pd.date_range("2026-01-02", periods=12, freq="W-FRI")
    df = pd.DataFrame({"stocks_mbbl": [430 - i * (3 if i == 10 else 0.5) for i in range(12)]}, index=weeks)
    eia = eia_features(df)
    daily = make_daily(n=120, start="2026-01-01")
    ev = align_eia(daily, eia)
    # nessun dato disponibile prima di periodo + 6 giorni
    first_avail = eia["available_from"].min()
    before = ev[daily.index.tz_convert(None).normalize() < first_avail]
    assert before["surprise"].isna().all()
    assert ev["new_report"].sum() == len(eia)


def test_orb_one_entry_per_day(cfg):
    df = make_intraday()
    sig = orb_intraday(df, cfg["strategies"]["orb_intraday"])
    per_day = sig["entry"].groupby(df["session"]).sum()
    assert per_day.max() <= 1
    assert not (sig["entry"] & df["eod"]).any()


def test_validate_runs_end_to_end(cfg):
    daily = {s: make_daily(n=900, seed=i, drift=0.0008) for i, s in
             enumerate(cfg["universe"]["swing_stocks"] + cfg["universe"]["swing_crypto"])}
    intraday = {s: make_intraday(days=60, seed=i) for i, s in enumerate(cfg["universe"]["intraday"])}
    res = validate(cfg, daily, intraday, eia=None)
    assert set(res) == set(cfg["strategies"])
    for r in res.values():
        assert "validated" in r and "out_of_sample" in r
    assert res["eia_inventory"]["validated"] is False  # senza dati EIA non può essere approvata


def test_agent_fallback(cfg):
    cfg = dict(cfg, agent=dict(cfg["agent"], enabled=False))
    a = Agent(cfg)
    out = a.review_candidates([{"id": "x:SPY", "symbol": "SPY"}], {}, ["SPY"])
    assert out["source"] == "fallback" and out["decisions"]["x:SPY"][0] == "approve"
    cfg2 = dict(cfg, agent=dict(cfg["agent"], enabled=False, fallback="skip_all"))
    out2 = Agent(cfg2).review_candidates([{"id": "x:SPY", "symbol": "SPY"}], {}, ["SPY"])
    assert out2["decisions"]["x:SPY"][0] == "skip" and out2["intraday_allowed"] == []


def test_agent_sanitize_rejects_invented_ids(cfg):
    a = Agent(dict(cfg, agent=dict(cfg["agent"], enabled=False)))
    raw = {"market_view": "ok", "decisions": [{"id": "fake:XYZ", "action": "approve", "reason": "r"},
                                              {"id": "x:SPY", "action": "skip", "reason": "no"}],
           "intraday_allowed": ["SPY", "TSLA"]}
    out = a._sanitize(raw, [{"id": "x:SPY"}], ["SPY"])
    assert set(out["decisions"]) == {"x:SPY"} and out["intraday_allowed"] == ["SPY"]


def test_all_strategies_return_same_index(cfg):
    df = make_daily()
    for name in ("trend_breakout", "rsi2_reversion", "eia_inventory"):
        out = STRATEGIES[name](df, cfg["strategies"][name], eia=None)
        assert out.index.equals(df.index)


def test_symbol_selection_uses_in_sample_only(cfg):
    """Un simbolo pessimo solo fuori campione NON deve essere escluso (altrimenti la verifica è truccata)."""
    from bot import backtest as bt

    trades = []
    base = pd.Timestamp("2026-01-01", tz="UTC")
    for k in range(10):  # nel campione: A e B buoni
        for s in ("A", "B"):
            trades.append({"symbol": s, "entry_time": base + pd.Timedelta(days=k),
                           "exit_time": base + pd.Timedelta(days=k + 1), "r": 1.0})
    for k in range(10):  # fuori campione: B pessimo
        trades.append({"symbol": "B", "entry_time": base + pd.Timedelta(days=100 + k),
                       "exit_time": base + pd.Timedelta(days=101 + k), "r": -1.0})
    orig = bt.backtest_strategy
    bt.backtest_strategy = lambda name, data, cfg, eia=None: [dict(t, strategy=name) for t in trades]
    try:
        idx = pd.date_range(base, periods=140, freq="D")
        data = {s: pd.DataFrame(index=idx, data={"close": 1.0}) for s in cfg["universe"]["swing_stocks"]}
        res = bt.validate(cfg, data, {}, None)["trend_breakout"]
    finally:
        bt.backtest_strategy = orig
    assert "B" in res["per_symbol_in_sample"] and res["out_of_sample"]["expectancy_r"] < 0


def test_weekly_strategies_no_lookahead(cfg):
    from bot.strategies import peers_for

    data = {s: make_daily(n=500, seed=i, drift=0.0006) for i, s in
            enumerate(cfg["universe"]["swing_stocks"] + cfg["universe"]["swing_crypto"])}
    for name in ("trend_weekly", "momentum_rotation"):
        p = cfg["strategies"][name]
        full = STRATEGIES[name](data["SPY"], p, peers=peers_for(name, data, cfg), symbol="SPY")
        cut_data = {s: d.iloc[:400] for s, d in data.items()}
        cut = STRATEGIES[name](cut_data["SPY"], p, peers=peers_for(name, cut_data, cfg), symbol="SPY")
        pd.testing.assert_series_equal(full["entry"].iloc[:400], cut["entry"], check_names=False)
        pd.testing.assert_series_equal(full["exit_signal"].iloc[:400], cut["exit_signal"], check_names=False)


def test_momentum_picks_strongest(cfg):
    from bot.strategies import momentum_rotation, peers_for

    data = {s: make_daily(n=400, seed=i, drift=0.0) for i, s in enumerate(["A", "B", "C", "D", "E"])}
    data["A"] = make_daily(n=400, seed=99, drift=0.004)  # di gran lunga il più forte
    p = dict(cfg["strategies"]["momentum_rotation"], top_n=1)
    peers = {s: d["close"] for s, d in data.items()}
    sig_a = momentum_rotation(data["A"], p, peers=peers, symbol="A")
    assert sig_a["entry"].sum() > 10
    for s in "BCDE":
        assert momentum_rotation(data[s], p, peers=peers, symbol=s)["entry"].iloc[300:].sum() == 0


def test_momentum_never_enters_crypto(cfg):
    from bot.strategies import momentum_rotation

    data = {"BTC/USD": make_daily(n=400, seed=1, drift=0.01), "SPY": make_daily(n=400, seed=2)}
    peers = {s: d["close"] for s, d in data.items()}
    sig = momentum_rotation(data["BTC/USD"], cfg["strategies"]["momentum_rotation"], peers=peers, symbol="BTC/USD")
    assert sig["entry"].sum() == 0
