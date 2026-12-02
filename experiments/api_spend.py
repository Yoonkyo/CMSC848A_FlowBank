"""API spend ledger -> results/api_spend.csv (list-price cost computed from returned token usage).

Budget rule (project brief): $30 total; print the estimate before any run estimated > $10.
"""
import csv
import datetime as _dt
import os

from common import RESULTS, ensure_dir

LEDGER = os.path.join(RESULTS, "api_spend.csv")
BUDGET_USD = 30.0
FIELDS = ["timestamp_utc", "phase", "item", "model", "n_items", "input_tokens", "output_tokens",
          "cost_usd", "cumulative_usd", "note"]
# USD per 1M tokens (OpenAI list prices; gpt-4o-mini identical to DiverseFlow's price table)
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.00), "text-embedding-3-small": (0.02, 0.0)}


def spent() -> float:
    if not os.path.exists(LEDGER):
        return 0.0
    with open(LEDGER) as f:
        return sum(float(r["cost_usd"]) for r in csv.DictReader(f))


def price(model, in_tok, out_tok) -> float:
    pin, pout = PRICES[model]
    return in_tok / 1e6 * pin + out_tok / 1e6 * pout


def check_budget(estimate_usd: float, what: str) -> None:
    cur = spent()
    msg = f"[budget] {what}: estimate ${estimate_usd:.2f}; spent so far ${cur:.2f}; cap ${BUDGET_USD:.2f}"
    if estimate_usd > 10:
        msg = "!!! ESTIMATE > $10 !!! " + msg
    print(msg, flush=True)
    if cur + estimate_usd > BUDGET_USD:
        raise SystemExit(f"[budget] refusing to run: would exceed ${BUDGET_USD} cap")


def log(phase, item, model, n_items, input_tokens, output_tokens, cost_usd, note=""):
    ensure_dir(RESULTS)
    new = not os.path.exists(LEDGER)
    cum = spent() + cost_usd
    with open(LEDGER, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(dict(timestamp_utc=_dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), phase=phase, item=item,
                        model=model, n_items=n_items, input_tokens=input_tokens, output_tokens=output_tokens,
                        cost_usd=round(cost_usd, 6), cumulative_usd=round(cum, 6), note=note))
    return cum
