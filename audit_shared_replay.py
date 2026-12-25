"""Audit closed shared-account research ledgers independently of the simulator."""
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path


def audit_marks(run, initial):
    """Check all UTC quarter hours during positions and recompute sampled drawdown."""
    peak = initial
    worst = 0.
    previous = -1
    seen = set()
    for timestamp, equity in run["trace"]:
        if not isfinite(timestamp) or timestamp < previous or not isfinite(equity):
            raise ValueError("Invalid mark")
        previous = timestamp
        seen.add(timestamp)
        peak = max(peak, equity)
        worst = max(worst, 100 * (1 - equity / peak))
    for position in run["ledger"]:
        first = (int(position["open"] // 900000) + 1) * 900000
        for t in range(first, int(position["end"]) + 1, 900000):
            if t < position["end"] and t not in seen:
                raise ValueError("Missing quarter-hour mark")
    if not seen or not isclose(worst, run["dd"], abs_tol=1e-8):
        raise ValueError("Drawdown mismatch")
    if not isclose(run["trace"][-1][1], initial * (1 + run["pct"] / 100), abs_tol=1e-8):
        raise ValueError("Final equity mismatch")


def audit(run, initial=130., caps=None):
    caps = caps or {"crypto": 4, "stocks": 1}
    held = {}
    counts = Counter()
    wins = Counter()
    pnl = Counter()
    peak = 0
    last = -1
    for p in run["ledger"]:
        start, end = p["open"], p["end"]
        bot, symbol = p["bot"], p["s"]
        if not all(map(isfinite, (start, end, p["margin"], p["net"], p["fee"]))):
            raise ValueError("Non-finite ledger field")
        if start < last or end <= start or p["margin"] <= 0 or p["fee"] < 0:
            raise ValueError("Invalid clock, margin or fee")
        last = start
        held = {s: q for s, q in held.items() if q["end"] > start}
        if symbol in held or bot not in caps or sum(q["bot"] == bot for q in held.values()) >= caps[bot]:
            raise ValueError("Duplicate position or capacity violation")
        held[symbol] = p
        peak = max(peak, len(held))
        counts[bot] += 1
        wins[bot] += int(p["net"] > 0)
        pnl[bot] += p["net"]
    result = {b: 100 * pnl[b] / initial for b in caps}
    if peak != run["peak"] or not isclose(sum(result.values()), run["pct"], abs_tol=1e-8):
        raise ValueError("Peak or total mismatch")
    for b in caps:
        if not isclose(result[b], run["contribution"][b], abs_tol=1e-8):
            raise ValueError("Contribution mismatch")
    if "trace" in run:
        audit_marks(run, initial)
    return dict(peak=peak, counts=dict(counts), wins=dict(wins), contribution=result)


if __name__ == "__main__":
    import sys
    for arg in sys.argv[1:]:
        for rule, runs in json.loads(Path(arg).read_bytes()).items():
            for i, run in enumerate(runs):
                print(rule, i, json.dumps(audit(run, caps=run.get("caps"))))
