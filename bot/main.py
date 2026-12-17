"""Punto di ingresso. Uso:

  python -m bot.main plan       stampa la routine da eseguire ora (open / check / close / offhours)
  python -m bot.main run        esegue la routine giusta per l'orario attuale
  python -m bot.main run --mode check
  python -m bot.main validate   rifà il backtest e la validazione delle strategie

Routine:
  open      dopo l'apertura di Wall Street: segnali swing, revisione LLM, ingressi, lista intraday del giorno
  check     ogni 15 minuti: limite di perdita, stop crypto, ingressi intraday, sincronizzazione uscite
  close     prima della chiusura: chiude l'intraday, uscite swing a tempo/segnale, revisione LLM, equity
  offhours  a mercato chiuso: solo controlli su crypto e sincronizzazione
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .config import KILL_SWITCH_FILE, load_config
from .data import (
    NY,
    get_cot_wti,
    get_daily_bars,
    get_eia_crude_stocks,
    get_intraday_bars,
    is_crypto,
)
from .indicators import atr, sma
from .journal import Journal, load_validation, save_validation
from .risk import daily_loss_breached, filter_candidates, size_position
from .strategies import STRATEGIES, peers_for

log = logging.getLogger("bot")


# ---------------------------------------------------------------- utilità

def ny_now() -> datetime:
    return datetime.now(timezone.utc).astimezone(NY)


def completed(df: pd.DataFrame, bar: timedelta, now: datetime | None = None) -> pd.DataFrame:
    """Tiene solo le barre già chiuse."""
    now = now or datetime.now(timezone.utc)
    return df[df.index + bar <= now]


def _as_ny(dt: datetime) -> datetime:
    return dt.replace(tzinfo=NY) if dt.tzinfo is None else dt.astimezone(NY)


def disabled() -> bool:
    return KILL_SWITCH_FILE.exists() or os.environ.get("BOT_DISABLED", "").lower() == "true"


# ---------------------------------------------------------------- scelta della routine

def plan(broker, cfg: dict, journal: Journal) -> str:
    clock = broker.clock()
    now = ny_now()
    today = now.date().isoformat()
    if not clock.is_open:
        # GitHub può avviare i job in ritardo: se oggi c'è stata l'apertura ma non la chiusura, la recuperiamo.
        if journal.run.get("open_date") == today and journal.run.get("close_date") != today:
            return "close"
        return "offhours"
    cal = broker.session_today(now.date())
    if cal is None:
        return "offhours"
    open_t = datetime.combine(now.date(), cal.open.time() if hasattr(cal.open, "time") else cal.open, NY)
    close_t = datetime.combine(now.date(), cal.close.time() if hasattr(cal.close, "time") else cal.close, NY)
    if (close_t - now) <= timedelta(minutes=cfg["schedule"]["close_routine_before_min"]):
        return "close" if journal.run.get("close_date") != today else "check"
    if (now - open_t) >= timedelta(minutes=cfg["schedule"]["open_routine_after_min"]) and \
            journal.run.get("open_date") != today:
        return "open"
    return "check"


# ---------------------------------------------------------------- validazione

def run_validation(cfg: dict) -> dict:
    u = cfg["universe"]
    daily = get_daily_bars(sorted(set(u["swing_stocks"] + u["swing_crypto"] + u["oil"])),
                           days=int(cfg["backtest"]["daily_years"] * 365))
    daily = {s: completed(d, timedelta(days=1)) for s, d in daily.items()}
    intraday = get_intraday_bars(u["intraday"], days=cfg["backtest"]["intraday_days"])
    eia = get_eia_crude_stocks()
    result = validate_and_save(cfg, daily, intraday, eia)
    return result


def validate_and_save(cfg, daily, intraday, eia):
    from .backtest import validate

    result = validate(cfg, daily, intraday, eia)
    save_validation(result)
    for name, r in result.items():
        log.info("Validazione %s: %s (%s)", name, "OK" if r["validated"] else "NO", r["reason"])
    return result


# ---------------------------------------------------------------- contesto per l'agente

def market_context(daily: dict, eia: pd.DataFrame | None, cot: dict | None, account: dict, positions: dict) -> dict:
    ctx: dict = {"account_equity": round(account["equity"], 2), "open_positions": sorted(positions)}
    spy = daily.get("SPY")
    if spy is not None and len(spy) > 200:
        c = spy["close"]
        ret = c.pct_change()
        ctx["spy"] = {
            "close": round(float(c.iloc[-1]), 2),
            "above_sma50": bool(c.iloc[-1] > sma(c, 50).iloc[-1]),
            "above_sma200": bool(c.iloc[-1] > sma(c, 200).iloc[-1]),
            "ret_5d_pct": round(float((c.iloc[-1] / c.iloc[-6] - 1) * 100), 2),
            "vol_20d_annual_pct": round(float(ret.tail(20).std() * math.sqrt(252) * 100), 1),
        }
    if eia is not None and len(eia):
        last = eia.iloc[-1]
        ctx["eia_crude_stocks"] = {
            "week_ending": str(eia.index[-1].date()),
            "stocks_mbbl": round(float(last["stocks_mbbl"]), 1),
            "change_mbbl": round(float(last["change"]), 2),
            "change_vs_5w_avg_mbbl": round(float(last["surprise"]), 2),
        }
    if cot:
        ctx["cot_wti_managed_money"] = cot
    return ctx


# ---------------------------------------------------------------- routine di apertura

def routine_open(broker, agent_factory, cfg: dict, journal: Journal) -> None:
    today = ny_now().date().isoformat()
    validation = load_validation()
    if validation is None:
        journal.event("validation", "Prima validazione delle strategie")
        validation = run_validation(cfg)

    u = cfg["universe"]
    symbols = sorted(set(u["swing_stocks"] + u["swing_crypto"] + u["oil"]))
    daily = {s: completed(d, timedelta(days=1)) for s, d in get_daily_bars(symbols, days=420).items()}
    eia = get_eia_crude_stocks()
    cot = get_cot_wti()
    account = broker.account()
    positions = broker.positions()

    candidates = []
    for name, v in validation.items():
        p = cfg["strategies"].get(name)
        if not v.get("validated") or not p or not p.get("enabled", True) or p["horizon"] not in ("swing", "weekly"):
            continue
        for sym in v["symbols"]:
            df = daily.get(sym)
            if df is None or len(df) < 60:
                continue
            sig = STRATEGIES[name](df, p, eia=eia, peers=peers_for(name, daily, cfg), symbol=sym)
            last = sig.iloc[-1]
            if not bool(last["entry"]):
                continue
            price = float(df["close"].iloc[-1])
            candidates.append({
                "id": f"{name}:{sym}",
                "strategy": name,
                "symbol": sym,
                "horizon": p["horizon"],
                "price": round(price, 4),
                "stop_dist": float(last["stop_dist"]),
                "target_dist": float(last["target_dist"]) if pd.notna(last["target_dist"]) else None,
                "stop_pct": round(float(last["stop_dist"]) / price * 100, 2),
                "target_pct": round(float(last["target_dist"]) / price * 100, 2) if pd.notna(last["target_dist"]) else None,
                "backtest_oos": v["out_of_sample"],
            })

    orb = validation.get("orb_intraday", {})
    intraday_symbols = orb.get("symbols", []) if orb.get("validated") else []

    agent = agent_factory()
    ctx = market_context(daily, eia, cot, account, positions)
    review = agent.review_candidates(candidates, ctx, intraday_symbols)
    journal.run.update({
        "open_date": today,
        "market_view": review["market_view"],
        "intraday_allowed": review["intraday_allowed"],
        "agent_source": review["source"],
        "context": ctx,
    })
    journal.event("open", f"Routine di apertura: {len(candidates)} segnali swing", source=review["source"],
                  market_view=review["market_view"])

    approved = []
    for c in candidates:
        action, reason = review["decisions"].get(c["id"], ("skip", "nessuna decisione"))
        c["agent_reason"] = reason
        if action == "approve":
            approved.append(c)
        else:
            journal.event("skip", f"{c['symbol']} {c['strategy']} scartato dall'agente", reason=reason)
    if journal.run.get("halted_date") == today:
        journal.event("halt", "Nessun ingresso: limite di perdita giornaliera già scattato oggi")
        return
    enter(broker, approved, account, positions, cfg, journal)


def enter(broker, candidates: list[dict], account: dict, positions: dict, cfg: dict, journal: Journal) -> None:
    from .broker import canon

    held = set(positions) | set(journal.positions)
    accepted, rejected = filter_candidates(candidates, held, cfg)
    for r in rejected:
        journal.event("risk", f"{r['symbol']} {r['strategy']} non aperto", reason=r["risk_reason"])
    bp = account["buying_power"]
    bp_crypto = account.get("crypto_buying_power", account["cash"] if "cash" in account else bp)
    for c in accepted:
        key = canon(c["symbol"])
        crypto = is_crypto(c["symbol"])
        # stop e dimensione sul prezzo attuale, non sulla chiusura di ieri (gap in apertura)
        live = broker.latest_price(c["symbol"])
        if live:
            c["price"] = live
        sized = size_position(account["equity"], bp_crypto if crypto else bp, c["price"], c["stop_dist"],
                              c.get("target_dist"), cfg, crypto=crypto)
        if sized is None:
            journal.event("risk", f"{c['symbol']} dimensione nulla o stop non valido")
            continue
        # id deterministico per giorno: se lo stato va perso, Alpaca rifiuta un secondo ordine identico
        prefix = {"intraday": "in", "weekly": "wk"}.get(c["horizon"], "sw")
        cid = f"{prefix}-{c['strategy']}-{key}-{ny_now():%Y%m%d}"
        try:
            broker.buy(c["symbol"], sized.qty, sized.stop_price, sized.target_price, c["horizon"], cid)
        except Exception as e:
            if not broker.order_exists(cid):  # errore vero: l'ordine non è arrivato
                journal.event("error", f"Ordine {c['symbol']} rifiutato", error=str(e)[:300])
                continue
            journal.event("warning", f"Ordine {c['symbol']} accettato nonostante un errore di rete")
        if crypto:
            bp_crypto -= sized.notional
        bp -= sized.notional
        held.add(key)
        journal.open_position(key, {
            "symbol": c["symbol"], "strategy": c["strategy"], "horizon": c["horizon"],
            "entry_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "entry_price": c["price"], "qty": sized.qty, "stop_price": sized.stop_price,
            "target_price": sized.target_price, "risk_usd": sized.risk_usd,
            "agent_reason": c.get("agent_reason", ""), "confirmed": False, "client_order_id": cid,
        })
        journal.event("entry", f"Acquisto {sized.qty} {c['symbol']} ({c['strategy']})", stop=sized.stop_price,
                      target=sized.target_price, risk_usd=sized.risk_usd, reason=c.get("agent_reason", ""))
        journal.save()  # salva subito: se il job viene interrotto, il prossimo sa di questa posizione


# ---------------------------------------------------------------- controlli ricorrenti

def sync_positions(broker, journal: Journal, positions: dict, market_open: bool = True) -> None:
    """Allinea lo stato con il broker: conferma gli ingressi eseguiti, registra le uscite da stop/obiettivo
    e chiude le posizioni 'orfane' (presenti sul broker ma non nel diario: nessuno le gestirebbe)."""
    now = datetime.now(timezone.utc)
    warned = journal.run.setdefault("orphan_warned", {})
    for key, bp in positions.items():
        if key in journal.positions:
            continue
        found = None
        try:
            found = broker.find_bot_entry(key)
        except Exception as e:  # nel dubbio non chiudere: si riprova al prossimo controllo
            log.warning("Ricerca ordine per %s fallita: %s", key, e)
            continue
        if found:  # aperta dal bot ma lo stato è andato perso: la riprende in gestione
            entry = found["entry_price"]
            stop = found["stop_price"] or round(entry * 0.95, 4)
            journal.open_position(key, {
                "symbol": bp["symbol"] if not bp.get("crypto") else bp["symbol"][:-3] + "/" + bp["symbol"][-3:],
                "strategy": found["strategy"], "horizon": found["horizon"], "entry_time": found["entry_time"],
                "entry_price": entry, "qty": bp["qty"], "stop_price": stop, "target_price": found["target_price"],
                "risk_usd": round(max(entry - stop, 0) * bp["qty"], 2), "agent_reason": "ripresa dopo stato perso",
                "confirmed": True, "client_order_id": found["client_order_id"]})
            journal.event("warning", f"Posizione {key} ripresa in gestione dagli ordini del broker")
            if not bp.get("crypto"):
                try:
                    if broker.ensure_stop(bp["symbol"], bp["qty"], stop):
                        journal.event("warning", f"Stop di {key} reinserito sul broker a {stop}")
                except Exception as e:
                    journal.event("error", f"Stop di {key} non reinserito", error=str(e)[:300])
            continue
        if market_open or bp.get("crypto"):
            journal.event("warning", f"Posizione {key} non aperta dal bot: la chiudo per sicurezza")
            try:
                broker.close(key)
            except Exception as e:
                journal.event("error", f"Chiusura della posizione {key} fallita", error=str(e)[:300])
        elif warned.get(key) != now.date().isoformat():
            warned[key] = now.date().isoformat()
            journal.event("warning", f"Posizione {key} non aperta dal bot: chiusa alla prossima apertura")
    for key, pos in list(journal.positions.items()):
        if key in positions:
            bp = positions[key]
            pos.update(confirmed=True, entry_price=round(bp["avg_entry"], 6), qty=bp["qty"])
            continue
        entry_time = datetime.fromisoformat(pos["entry_time"])
        if not pos.get("confirmed"):
            if now - entry_time <= timedelta(minutes=30):
                continue
            fill = broker.order_fill(pos["client_order_id"]) if pos.get("client_order_id") else None
            if not fill:
                journal.positions.pop(key)
                journal.event("unfilled", f"Ordine {pos['symbol']} non eseguito, rimosso")
                continue
            # eseguito e già uscito (stop rapido) prima della prima sincronizzazione: va contato
            pos.update(confirmed=True, qty=fill[0], entry_price=round(fill[1], 6))
        price = broker.exit_fill_price(pos["symbol"], entry_time, pos.get("client_order_id"))
        reason = "uscita eseguita dal broker"
        if price and pos.get("target_price") and price >= pos["target_price"] * 0.999:
            reason = "obiettivo raggiunto"
        elif price and pos.get("stop_price") and price <= pos["stop_price"] * 1.001:
            reason = "stop"
        trade = journal.record_exit(key, price, reason)
        journal.event("exit", f"Uscita {pos['symbol']} dal broker", pnl_usd=trade and trade["pnl_usd"])


def close_position(broker, journal: Journal, key: str, positions: dict, reason: str) -> None:
    pos = journal.positions.get(key)
    price = positions.get(key, {}).get("current_price")
    try:
        if pos:
            broker.close(pos["symbol"], stop_price=pos.get("stop_price"), qty=pos.get("qty"))
        else:
            broker.close(key)
    except Exception as e:
        journal.event("error", f"Chiusura {key} fallita", error=str(e)[:300])
        return
    trade = journal.record_exit(key, price, reason)
    journal.event("exit", f"Chiusura {key}: {reason}", pnl_usd=trade and trade["pnl_usd"])


def liquidate(broker, journal: Journal, reason: str, market_open: bool = True) -> None:
    """Chiude le posizioni una per una (aspettando la cancellazione di stop/obiettivo) e registra solo
    le uscite riuscite. A borsa chiusa chiude solo le crypto: le azioni restano protette dai loro stop."""
    positions = broker.positions()
    for key, bp in positions.items():
        if not market_open and not bp.get("crypto"):
            continue
        if key in journal.positions:
            close_position(broker, journal, key, positions, reason)
        else:
            try:
                broker.close(key)
                journal.event("exit", f"Chiusura {key}: {reason}")
            except Exception as e:
                journal.event("error", f"Chiusura {key} fallita", error=str(e)[:300])
    # posizioni del diario già sparite dal broker: le sistema sync_positions al prossimo giro


def guard_daily_loss(broker, cfg: dict, journal: Journal, account: dict, market_open: bool = True) -> bool:
    """True se il bot deve fermarsi per oggi.

    Vale solo a borsa aperta: fuori orario il riferimento di Alpaca (equity alla chiusura precedente) non
    rappresenta "oggi", e le crypto sono già protette dai loro stop.
    """
    today = ny_now().date().isoformat()
    if journal.run.get("halted_date") == today:
        if market_open and broker.positions():  # una chiusura precedente non è riuscita: si riprova
            liquidate(broker, journal, "limite di perdita giornaliera (nuovo tentativo)")
        return True
    if market_open and daily_loss_breached(account["equity"], account["last_equity"], cfg):
        liquidate(broker, journal, "limite di perdita giornaliera")
        journal.run["halted_date"] = today
        journal.event("halt", "Perdita giornaliera oltre il limite: tutto chiuso, stop fino a domani",
                      equity=account["equity"], last_equity=account["last_equity"])
        return True
    return False


def crypto_stops(broker, journal: Journal, positions: dict) -> None:
    """Le crypto non hanno ordini bracket su Alpaca: stop e obiettivo li controlla il bot."""
    for key, pos in list(journal.positions.items()):
        if not is_crypto(pos["symbol"]) or key not in positions:
            continue
        px = positions[key]["current_price"]
        if px <= pos["stop_price"]:
            close_position(broker, journal, key, positions, "stop crypto")
        elif pos.get("target_price") and px >= pos["target_price"]:
            close_position(broker, journal, key, positions, "obiettivo crypto")


def intraday_entries(broker, cfg: dict, journal: Journal, account: dict, positions: dict) -> None:
    today = ny_now().date().isoformat()
    if journal.run.get("open_date") != today or journal.run.get("halted_date") == today:
        return
    allowed = journal.run.get("intraday_allowed", [])
    p = cfg["strategies"]["orb_intraday"]
    if not allowed or not p.get("enabled", True):
        return
    if ny_now().strftime("%H:%M") > p["last_entry_time"]:
        return
    bars = get_intraday_bars(allowed, days=3)
    candidates = []
    for sym, df in bars.items():
        df = completed(df, timedelta(minutes=15))
        df = df[df["session"] == ny_now().date()]
        if len(df) <= p["opening_bars"]:
            continue
        # la barra appena chiusa non è l'ultima della sessione: ricalcoliamo eod sul giorno in corso
        df = df.assign(eod=False)
        sig = STRATEGIES["orb_intraday"](df, p)
        if not bool(sig["entry"].iloc[-1]):
            continue
        if any(t.get("symbol") == sym and t.get("strategy") == "orb_intraday" and
               str(t.get("entry_time", "")).startswith(today) for t in journal.trades):
            continue  # una sola entrata al giorno per simbolo
        price = float(df["close"].iloc[-1])
        candidates.append({
            "id": f"orb_intraday:{sym}", "strategy": "orb_intraday", "symbol": sym, "horizon": "intraday",
            "price": price, "stop_dist": float(sig["stop_dist"].iloc[-1]),
            "target_dist": float(sig["target_dist"].iloc[-1]),
            "agent_reason": "simbolo approvato dall'agente per l'intraday di oggi",
        })
    if candidates:
        enter(broker, candidates, account, positions, cfg, journal)


INTRADAY_EXIT_TIME = "15:15"  # ora di New York: da qui ogni controllo chiude l'intraday rimasto aperto


def close_stale_intraday(broker, journal: Journal, positions: dict, market_open: bool) -> None:
    """Chiude l'intraday dopo le 15:15 o rimasto da un giorno precedente. Solo a mercato aperto:
    fuori orario un ordine a mercato resterebbe in attesa senza stop."""
    if not market_open:
        return
    now = ny_now()
    for key, pos in list(journal.positions.items()):
        if pos["horizon"] != "intraday" or key not in positions:
            continue
        entry_day = datetime.fromisoformat(pos["entry_time"]).astimezone(NY).date()
        if entry_day < now.date():
            close_position(broker, journal, key, positions, "intraday rimasto aperto dal giorno prima")
        elif now.strftime("%H:%M") >= INTRADAY_EXIT_TIME:
            close_position(broker, journal, key, positions, "fine giornata (intraday)")


def routine_check(broker, cfg: dict, journal: Journal, market_open: bool = True) -> None:
    positions = broker.positions()
    sync_positions(broker, journal, positions, market_open)
    account = broker.account()
    if guard_daily_loss(broker, cfg, journal, account, market_open):
        return
    positions = broker.positions()
    close_stale_intraday(broker, journal, positions, market_open)
    positions = broker.positions()
    crypto_stops(broker, journal, positions)
    if market_open:
        intraday_entries(broker, cfg, journal, account, broker.positions())


# ---------------------------------------------------------------- routine di chiusura

def routine_close(broker, agent_factory, cfg: dict, journal: Journal, market_open: bool = True) -> None:
    now = ny_now()
    today = now.date().isoformat()
    positions = broker.positions()
    sync_positions(broker, journal, positions, market_open)
    crypto_stops(broker, journal, broker.positions())
    positions = broker.positions()

    # 1) chiude tutto l'intraday (solo a mercato aperto; altrimenti ci pensa il primo controllo di domani)
    intraday_left = [k for k, p in journal.positions.items() if p["horizon"] == "intraday" and k in positions]
    if market_open:
        for key in intraday_left:
            close_position(broker, journal, key, positions, "fine giornata (intraday)")
    elif intraday_left:
        journal.event("warning", "Chiusura saltata per ritardo di GitHub: intraday chiuso alla prossima apertura",
                      symbols=intraday_left)

    # 2) uscite swing: segnale della strategia o tempo massimo (solo a mercato aperto, tranne le crypto)
    swing = {k: v for k, v in journal.positions.items() if v["horizon"] in ("swing", "weekly") and k in positions
             and (market_open or is_crypto(v["symbol"]))}
    if swing:
        needed = {v["symbol"] for v in swing.values()}
        if any(v["strategy"] == "momentum_rotation" for v in swing.values()):  # serve il confronto tra mercati
            needed |= set(cfg["universe"]["swing_stocks"] + cfg["universe"]["swing_crypto"])
        daily = get_daily_bars(sorted(needed), days=420)
        eia = get_eia_crude_stocks() if any(v["strategy"] == "eia_inventory" for v in swing.values()) else None
        for key, pos in swing.items():
            p = cfg["strategies"].get(pos["strategy"], {"max_hold_bars": 5})
            df = daily.get(pos["symbol"])
            reason = None
            if df is not None and len(df) > 60 and pos["strategy"] in STRATEGIES:
                sig = STRATEGIES[pos["strategy"]](df, p, eia=eia, peers=peers_for(pos["strategy"], daily, cfg),
                                                  symbol=pos["symbol"])  # include la barra di oggi quasi completa
                if bool(sig["exit_signal"].iloc[-1]):
                    reason = "segnale di uscita della strategia"
                entry_day = datetime.fromisoformat(pos["entry_time"]).astimezone(NY).date()
                held = int((df.index.tz_convert(NY).date > entry_day).sum())
                # come nel backtest: il giorno di ingresso conta come prima barra
                if p.get("max_hold_bars") and held >= p["max_hold_bars"] - 1:
                    reason = reason or f"tempo massimo ({p['max_hold_bars']} barre)"
            if reason:
                close_position(broker, journal, key, positions, reason)

    # 3) gli stop GTC di Alpaca scadono dopo un certo periodo: per le posizioni lunghe su azioni li ricontrolla
    if market_open:
        for key, pos in journal.positions.items():
            if pos["horizon"] == "intraday" or is_crypto(pos["symbol"]) or not pos.get("confirmed"):
                continue
            try:
                if broker.ensure_stop(pos["symbol"], pos["qty"], pos["stop_price"]):
                    journal.event("warning", f"Stop di {key} reinserito sul broker a {pos['stop_price']}")
            except Exception as e:
                journal.event("error", f"Controllo stop di {key} fallito", error=str(e)[:300])

    # 4) equity e revisione dell'agente
    account = broker.account()
    journal.snapshot_equity(today, account["equity"])
    todays = [t for t in journal.trades if t.get("exit_time") and
              datetime.fromisoformat(t["exit_time"]).astimezone(NY).date().isoformat() == today]
    summary = {
        "date": today,
        "equity": account["equity"],
        "day_change_pct": round((account["equity"] / account["last_equity"] - 1) * 100, 2)
        if account["last_equity"] else None,
        "closed_trades_today": todays,
        "open_positions": list(journal.positions.values()),
        "market_view_this_morning": journal.run.get("market_view"),
    }
    review = agent_factory().daily_review(summary)
    journal.add_review(today, review)
    still_open = [k for k, p in journal.positions.items() if p["horizon"] == "intraday" and k in broker.positions()]
    if market_open and still_open:
        # chiusura non riuscita: la routine si ripete al prossimo job invece di lasciare l'intraday overnight
        journal.event("warning", "Intraday ancora aperto: riprovo la chiusura al prossimo controllo",
                      symbols=still_open)
        return
    journal.run["close_date"] = today
    journal.event("close", "Routine di chiusura completata", equity=account["equity"])


# ---------------------------------------------------------------- esecuzione

def status_payload(journal: Journal, account: dict | None, mode: str, cfg: dict | None = None) -> dict:
    return {
        "mode": mode,
        "starting_equity": (cfg or load_config())["account"]["starting_equity"],
        "open_date": journal.run.get("open_date"),
        "equity": account and account["equity"],
        "halted_today": journal.run.get("halted_date") == ny_now().date().isoformat(),
        "disabled": disabled(),
        "market_view": journal.run.get("market_view"),
        "agent_source": journal.run.get("agent_source"),
        "intraday_allowed": journal.run.get("intraday_allowed", []),
        "open_positions": list(journal.positions.values()),
        "context": journal.run.get("context"),
    }


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["plan", "run", "validate"])
    ap.add_argument("--mode", choices=["open", "check", "close", "offhours"])
    args = ap.parse_args(argv)
    cfg = load_config()

    missing = [k for k in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY") if not os.environ.get(k, "").strip()]
    if missing:
        msg = f"Secret {', '.join(missing)} mancante o vuoto: vedi README, passo 3. Il bot non fa nulla."
        print(f"::warning::{msg}")
        if args.command == "validate":
            return 1
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a") as f:
                f.write("mode=nokeys\n")
        return 0

    if args.command == "validate":
        run_validation(cfg)
        return 0

    from .agent import Agent
    from .broker import Broker

    broker = Broker(cfg)
    journal = Journal()

    if args.command == "plan":
        mode = "disabled" if disabled() else plan(broker, cfg, journal)
        print(mode)
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a") as f:
                f.write(f"mode={mode}\n")
        return 0

    if disabled():
        liquidate(broker, journal, "kill switch", market_open=bool(broker.clock().is_open))
        if not journal.run.get("disabled_logged"):
            journal.run["disabled_logged"] = True
            journal.event("halt", "Kill switch attivo: posizioni chiuse, nessuna operazione")
        journal.save(status_payload(journal, broker.account(), "disabled", cfg))
        return 0
    journal.run.pop("disabled_logged", None)

    mode = args.mode or plan(broker, cfg, journal)
    log.info("Routine: %s", mode)
    events_before = len(journal.events)
    positions_before = {k: dict(v) for k, v in journal.positions.items()}
    agent_factory = lambda: Agent(cfg)  # noqa: E731  l'LLM si carica solo quando serve
    is_open = bool(broker.clock().is_open)
    if mode == "open" and not is_open:  # avvio manuale a borsa chiusa: niente ordini in coda per l'apertura
        mode = "offhours"
    try:
        if mode == "open":
            routine_check(broker, cfg, journal, market_open=is_open)
            if journal.run.get("halted_date") != ny_now().date().isoformat():
                routine_open(broker, agent_factory, cfg, journal)
            else:
                journal.run["open_date"] = ny_now().date().isoformat()
        elif mode == "close":
            routine_close(broker, agent_factory, cfg, journal, market_open=is_open)
        elif mode == "check":
            routine_check(broker, cfg, journal, market_open=is_open)
        else:
            routine_check(broker, cfg, journal, market_open=False)
    except BaseException as e:  # anche interruzioni e timeout: lo stato va salvato comunque
        journal.event("error", f"Errore nella routine {mode}", error=str(e)[:500] or type(e).__name__)
        journal.save(status_payload(journal, None, mode, cfg))
        raise
    try:
        account = broker.account()
    except Exception:
        account = None
    status = status_payload(journal, account, mode, cfg)
    # a borsa chiusa, se non è successo niente, aggiorna lo stato solo ogni 3 ore (meno commit nella repo)
    if mode == "offhours" and len(journal.events) == events_before and journal.positions == positions_before:
        last = _read_status_time()
        if last and datetime.now(timezone.utc) - last < timedelta(hours=3):
            status = None
    journal.save(status)
    return 0


def _read_status_time() -> datetime | None:
    import json

    from .config import DASH_DATA

    try:
        return datetime.fromisoformat(json.loads((DASH_DATA / "status.json").read_text())["updated"])
    except Exception:
        return None


if __name__ == "__main__":
    sys.exit(main())
