"""Forward-only observation of a second close across a prior breakout level."""
import math
import threading
from bisect import bisect_left

from src.crypto_breadth import relative_four_hour


def reclaim(asset, btc, bar, origin, side, level):
    """Return evidence only on the first recross after a close back inside."""
    age = bar - origin
    if side not in ("LONG", "SHORT") or bar % 900 or age not in (1800, 2700, 3600):
        return None
    if not math.isfinite(level) or level <= 0:
        return None
    evidence = relative_four_hour(asset, btc, side, bar)
    if not evidence.get("four_hour_btc_aligned_lag"):
        return None
    sign = 1 if side == "LONG" else -1
    inside = False
    for i in range(bisect_left(asset["time"], origin), bisect_left(asset["time"], bar)):
        stamp, close = asset["time"][i], asset["close"][i]
        move = sign * (close - level)
        if inside and move > 0:
            return evidence if stamp == bar - 900 else None
        inside |= move < 0
    return None


class ReclaimObserver:
    """Bounded process-local watch list. Never route a candidate to trading."""

    def __init__(self):
        self.pending = {}
        self.lock = threading.Lock()

    def observe(self, frames, bar, seeds):
        if not bar or bar % 900 or "BTCUSDT" not in frames:
            return []
        found = []
        with self.lock:
            for key, (side, level, risk) in list(self.pending.items()):
                symbol, origin = key
                if origin + 3600 < bar:
                    del self.pending[key]
                    continue
                frame = frames.get(symbol)
                if not frame or frame["time"][-1] != bar - 900:
                    continue
                ev = reclaim(frame, frames["BTCUSDT"], bar, origin, side, level)
                if ev:
                    found.append((symbol, origin, side, level, risk, frame["close"][-1], ev))
                    del self.pending[key]
            for symbol, setup in seeds:
                if setup.get("entry_time") != bar or setup.get("family") != "breakout":
                    continue
                level = setup.get("breakout_level")
                if level is None or not math.isfinite(level) or level <= 0:
                    continue
                risk = abs(setup["entry"] - setup["sl"])
                if math.isfinite(risk) and risk > 0:
                    self.pending.setdefault((symbol, bar), (setup["direction"], level, risk))
        return found


observer = ReclaimObserver()
