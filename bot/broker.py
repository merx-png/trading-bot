"""Esecuzione ordini su Alpaca. SOLO conto paper: ogni altro caso blocca il bot."""
from __future__ import annotations

import logging
import os
from datetime import datetime

log = logging.getLogger(__name__)


class LiveAccountError(RuntimeError):
    pass


def canon(symbol: str) -> str:
    """Alpaca restituisce le crypto senza '/' nelle posizioni (BTCUSD). Usiamo sempre questa forma come chiave."""
    return symbol.replace("/", "")


class Broker:
    def __init__(self, cfg: dict):
        from alpaca.trading.client import TradingClient

        if not cfg["account"].get("paper_only", True) or os.environ.get("ALPACA_PAPER", "true").lower() != "true":
            raise LiveAccountError("Questa versione funziona solo sul conto paper. Operatività reale disattivata.")
        self.client = TradingClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"], paper=True)
        acct = self.client.get_account()
        # I conti paper di Alpaca hanno il numero che inizia con "PA".
        if not str(acct.account_number).startswith("PA"):
            raise LiveAccountError(f"Il conto {acct.account_number} non risulta paper: mi fermo.")

    # --- lettura ---
    def account(self) -> dict:
        a = self.client.get_account()
        return {
            "equity": float(a.equity),
            "last_equity": float(a.last_equity),
            "buying_power": float(a.buying_power),
            # le crypto non usano il margine: per loro vale solo questo potere d'acquisto
            "crypto_buying_power": float(a.non_marginable_buying_power or a.cash),
            "cash": float(a.cash),
        }

    def latest_price(self, symbol: str) -> float | None:
        """Ultimo prezzo scambiato, per calcolare stop e dimensione sul prezzo vero di ingresso."""
        try:
            from alpaca.data.enums import DataFeed
            from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
            from alpaca.data.requests import CryptoLatestTradeRequest, StockLatestTradeRequest

            key, secret = os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"]
            if "/" in symbol:
                res = CryptoHistoricalDataClient(key, secret).get_crypto_latest_trade(
                    CryptoLatestTradeRequest(symbol_or_symbols=symbol))
            else:
                res = StockHistoricalDataClient(key, secret).get_stock_latest_trade(
                    StockLatestTradeRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))
            return float(res[symbol].price)
        except Exception as e:
            log.warning("Ultimo prezzo di %s non disponibile: %s", symbol, e)
            return None

    def order_exists(self, client_id: str) -> bool:
        """Dopo un errore di invio: l'ordine è arrivato lo stesso al broker?"""
        try:
            o = self.client.get_order_by_client_id(client_id)
            # un ordine già eseguito di un giro precedente non conta: evita posizioni fantasma
            return str(getattr(o.status, "value", o.status)) in ("new", "accepted", "pending_new", "partially_filled")
        except Exception:
            return False

    def positions(self) -> dict[str, dict]:
        out = {}
        for p in self.client.get_all_positions():
            out[canon(p.symbol)] = {
                "symbol": p.symbol,
                "qty": float(p.qty),
                "avg_entry": float(p.avg_entry_price),
                "current_price": float(p.current_price),
                "unrealized_pl": float(p.unrealized_pl),
                "market_value": float(p.market_value),
                "crypto": str(getattr(p.asset_class, "value", p.asset_class)) == "crypto",
            }
        return out

    def clock(self):
        return self.client.get_clock()

    def session_today(self, day):
        from alpaca.trading.requests import GetCalendarRequest

        cal = self.client.get_calendar(GetCalendarRequest(start=day, end=day))
        return cal[0] if cal else None

    def exit_fill_price(self, symbol: str, after: datetime, client_id: str | None = None) -> float | None:
        """Prezzo della vendita eseguita (stop o obiettivo del bracket).

        Prima cerca le 'gambe' dell'ordine originale tramite il suo client_order_id; altrimenti scorre gli
        ordini chiusi da poco prima dell'ingresso (il filtro 'after' di Alpaca è esclusivo).
        """
        from datetime import timedelta

        from alpaca.trading.enums import OrderSide, QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = []
        if client_id:
            try:
                orders = [self.client.get_order_by_client_id(client_id)]
            except Exception as e:
                log.warning("Ordine %s non trovato: %s", client_id, e)
        orders += list(self.client.get_orders(GetOrdersRequest(
            status=QueryOrderStatus.CLOSED, symbols=[symbol], after=after - timedelta(minutes=10),
            nested=True, limit=100)))
        fills = []
        for o in orders:
            for leg in [o] + list(o.legs or []):
                if leg.side == OrderSide.SELL and leg.filled_avg_price and leg.filled_at:
                    fills.append((leg.filled_at, float(leg.filled_avg_price)))
        return max(fills)[1] if fills else None

    # --- scrittura ---
    def buy(self, symbol: str, qty: float, stop: float, target: float | None, horizon: str, client_id: str):
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest, StopLossRequest, TakeProfitRequest

        if "/" in symbol:  # crypto: niente bracket su Alpaca, lo stop è gestito dal bot a ogni controllo
            req = MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC,
                                     client_order_id=client_id)
        else:
            tif = TimeInForce.DAY if horizon == "intraday" else TimeInForce.GTC
            kwargs = dict(symbol=symbol, qty=int(qty), side=OrderSide.BUY, time_in_force=tif,
                          client_order_id=client_id, stop_loss=StopLossRequest(stop_price=stop))
            if target:
                kwargs.update(order_class=OrderClass.BRACKET, take_profit=TakeProfitRequest(limit_price=target))
            else:
                kwargs.update(order_class=OrderClass.OTO)
            req = MarketOrderRequest(**kwargs)
        return self.client.submit_order(req)

    def _open_orders(self, symbol: str) -> list:
        """Ordini ancora attivi sul simbolo, comprese le gambe stop/obiettivo dei bracket."""
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        done = {"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"}
        out = []
        # nested=False: le gambe stop/obiettivo arrivano come ordini separati
        for o in self.client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol], nested=False)):
            for leg in [o] + list(o.legs or []):
                if str(getattr(leg.status, "value", leg.status)) not in done:
                    out.append(leg)
        return out

    def close(self, symbol: str, wait_s: float = 10.0, stop_price: float | None = None, qty: float | None = None):
        """Cancella stop/obiettivo, aspetta che la cancellazione sia confermata, poi chiude a mercato.

        Finché le gambe del bracket bloccano le azioni, Alpaca rifiuta la vendita: per questo si aspetta.
        """
        import time

        for o in self._open_orders(symbol):
            try:
                self.client.cancel_order_by_id(o.id)
            except Exception as e:
                log.warning("Cancellazione ordine %s fallita: %s", o.id, e)
        deadline = time.monotonic() + wait_s
        while self._open_orders(symbol) and time.monotonic() < deadline:
            time.sleep(1)
        last_err = None
        for _ in range(3):
            try:
                return self.client.close_position(canon(symbol))
            except Exception as e:  # di solito: cancellazione non ancora registrata
                last_err = e
                time.sleep(2)
        # chiusura fallita: se la posizione esiste ancora, rimettiamo lo stop sul broker
        if stop_price and qty and "/" not in symbol:
            try:
                self.client.get_open_position(canon(symbol))  # errore se la posizione non c'è più
                self.ensure_stop(symbol, qty, stop_price)
            except Exception as e:
                log.error("Stop su %s non ripristinato: %s", symbol, e)
        raise last_err

    def ensure_stop(self, symbol: str, qty: float, stop_price: float) -> bool:
        """Se sul broker non c'è nessuno stop di vendita per il simbolo, ne inserisce uno (solo azioni)."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import StopOrderRequest

        if "/" in symbol or not stop_price or not qty:
            return False
        if any(o.side == OrderSide.SELL and o.stop_price for o in self._open_orders(symbol)):
            return False
        try:
            self.client.submit_order(StopOrderRequest(symbol=symbol, qty=int(qty), side=OrderSide.SELL,
                                                      time_in_force=TimeInForce.GTC, stop_price=round(stop_price, 2)))
            return True
        except Exception as e:
            log.error("Inserimento stop su %s fallito: %s", symbol, e)
            return False

    def order_fill(self, client_id: str) -> tuple[float, float] | None:
        """(quantità eseguita, prezzo medio) dell'ordine di ingresso, se eseguito."""
        try:
            o = self.client.get_order_by_client_id(client_id)
        except Exception:
            return None
        qty = float(o.filled_qty or 0)
        return (qty, float(o.filled_avg_price)) if qty > 0 and o.filled_avg_price else None

    def find_bot_entry(self, key: str) -> dict | None:
        """Per una posizione che il diario non conosce: cerca l'ordine d'acquisto del bot che l'ha aperta.

        Gli ordini del bot hanno client_order_id = <sw|wk|in>-<strategia>-<SIMBOLO>-<AAAAMMGG>.
        """
        import re
        from datetime import datetime, timedelta, timezone

        from alpaca.trading.enums import OrderSide, QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        pat = re.compile(rf"^(sw|wk|in)-([a-z0-9_]+)-{re.escape(key)}-(\d{{8}})$")
        # le posizioni "weekly" possono durare 3-4 mesi: si cerca fino a 150 giorni indietro
        sym = None if len(key) > 5 and key.endswith("USD") else key
        orders = self.client.get_orders(GetOrdersRequest(
            status=QueryOrderStatus.ALL, after=datetime.now(timezone.utc) - timedelta(days=150), nested=True,
            limit=500, symbols=[sym] if sym else None))
        for o in sorted(orders, key=lambda o: o.submitted_at or datetime.min.replace(tzinfo=timezone.utc),
                        reverse=True):
            m = pat.match(o.client_order_id or "")
            if not m or o.side != OrderSide.BUY or not o.filled_avg_price:
                continue
            stop = target = None
            for leg in o.legs or []:
                if leg.stop_price:
                    stop = float(leg.stop_price)
                if leg.limit_price:
                    target = float(leg.limit_price)
            horizon = {"sw": "swing", "wk": "weekly", "in": "intraday"}[m.group(1)]
            return {"horizon": horizon, "strategy": m.group(2),
                    "entry_time": (o.filled_at or o.submitted_at).isoformat(), "client_order_id": o.client_order_id,
                    "entry_price": float(o.filled_avg_price), "stop_price": stop, "target_price": target}
        return None

    def close_all(self):
        return self.client.close_all_positions(cancel_orders=True)
