"""Agente LLM open-weight (Qwen3-4B quantizzato, su CPU con llama.cpp).

Ruolo: legge contesto e segnali già validati, approva o scarta, spiega. Non calcola prezzi, non dimensiona
le posizioni e non può proporre simboli nuovi: quelle decisioni restano a strategie e risk manager.
Se il modello non è disponibile o risponde male, si applica il fallback di config.yaml.
"""
from __future__ import annotations

import json
import logging
import os
import re

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior risk-aware trading analyst. You review trade candidates produced by tested quantitative strategies on a paper trading account.

Rules:
- You MUST only approve or skip the candidates you receive. Never invent symbols, prices or numbers.
- Base every reason only on the data in the message. If data is missing, say so.
- Skip a candidate when the context clearly contradicts it: e.g. broad market in sharp decline for a long breakout, oil candidate against a large inventory build, very high recent volatility versus its stop.
- Approve when the context does not contradict the strategy. Do not skip only out of generic caution.
- Each reason is one short sentence in Italian, max 25 words.
- market_view is max 2 short sentences in Italian.
- Output ONLY the JSON object, no other text."""

OPEN_SCHEMA = {
    "type": "object",
    "properties": {
        "market_view": {"type": "string"},
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "action": {"type": "string", "enum": ["approve", "skip"]},
                    "reason": {"type": "string"},
                },
                "required": ["id", "action", "reason"],
            },
        },
        "intraday_allowed": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["market_view", "decisions", "intraday_allowed"],
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {"review": {"type": "string"}, "lessons": {"type": "array", "items": {"type": "string"}}},
    "required": ["review", "lessons"],
}

REVIEW_INSTRUCTIONS = """Write the end-of-day review of the paper account in Italian.
review: max 4 short sentences on what happened today and why, using only the data provided.
lessons: 0 to 3 short, concrete observations for the strategies (no generic advice).
Output ONLY the JSON object."""


class Agent:
    def __init__(self, cfg: dict):
        self.cfg = cfg["agent"]
        self._llm = None
        self.available = False
        if not self.cfg.get("enabled", True):
            return
        try:
            from huggingface_hub import hf_hub_download
            from llama_cpp import Llama

            path = hf_hub_download(self.cfg["model_repo"], self.cfg["model_file"])
            self._llm = Llama(
                model_path=path, n_ctx=self.cfg["context_tokens"], n_threads=os.cpu_count(), verbose=False
            )
            self.available = True
        except Exception as e:
            log.warning("LLM non disponibile, uso il fallback '%s': %s", self.cfg["fallback"], e)

    def _chat(self, system: str, user: str, schema: dict) -> dict | None:
        if not self.available:
            return None
        try:
            res = self._llm.create_chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user + "\n/no_think"}],
                response_format={"type": "json_object", "schema": schema},
                temperature=self.cfg["temperature"],
                max_tokens=self.cfg["max_output_tokens"],
            )
            text = res["choices"][0]["message"]["content"]
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            return json.loads(text)
        except Exception as e:
            log.warning("Risposta LLM non valida: %s", e)
            return None

    def review_candidates(self, candidates: list[dict], context: dict, intraday_symbols: list[str]) -> dict:
        """Restituisce {market_view, decisions{id: (action, reason)}, intraday_allowed, source}."""
        payload = {
            "context": context,
            "candidates": [
                {k: c[k] for k in ("id", "strategy", "symbol", "horizon", "price", "stop_pct", "target_pct",
                                   "backtest_oos") if k in c}
                for c in candidates
            ],
            "intraday_symbols": intraday_symbols,
            "task": "Decide approve or skip for every candidate id. In intraday_allowed list which "
                    "intraday_symbols may be traded today (subset of intraday_symbols).",
        }
        out = self._chat(SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False, default=str), OPEN_SCHEMA)
        return self._sanitize(out, candidates, intraday_symbols)

    def _sanitize(self, out: dict | None, candidates: list[dict], intraday_symbols: list[str]) -> dict:
        ids = {c["id"] for c in candidates}
        approve_default = self.cfg["fallback"] == "approve_all"
        if not out:
            action = "approve" if approve_default else "skip"
            return {
                "market_view": "LLM non disponibile: decidono solo regole e risk manager.",
                "decisions": {i: (action, "fallback: LLM non disponibile") for i in ids},
                "intraday_allowed": list(intraday_symbols) if approve_default else [],
                "source": "fallback",
            }
        decisions = {}
        for d in out.get("decisions", []):
            if d.get("id") in ids and d.get("action") in ("approve", "skip"):
                decisions[d["id"]] = (d["action"], str(d.get("reason", ""))[:200])
        for i in ids - decisions.keys():  # candidati dimenticati dal modello
            decisions[i] = ("approve" if approve_default else "skip", "nessuna risposta dell'LLM: fallback")
        allowed = [s for s in out.get("intraday_allowed", []) if s in intraday_symbols]
        return {
            "market_view": str(out.get("market_view", ""))[:400],
            "decisions": decisions,
            "intraday_allowed": allowed,
            "source": "llm",
        }

    def daily_review(self, day_summary: dict) -> dict:
        out = self._chat(REVIEW_INSTRUCTIONS, json.dumps(day_summary, ensure_ascii=False, default=str), REVIEW_SCHEMA)
        if not out:
            return {"review": "Revisione LLM non disponibile oggi.", "lessons": [], "source": "fallback"}
        return {"review": str(out.get("review", ""))[:800],
                "lessons": [str(x)[:200] for x in out.get("lessons", [])][:3], "source": "llm"}
