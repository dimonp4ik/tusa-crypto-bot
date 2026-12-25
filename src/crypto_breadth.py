"""Direction evidence from contemporaneous closed candles; no trading decisions."""
from bisect import bisect_left
from math import isfinite
from statistics import median


def _closed_move(frame, at, bars):
    try:
        times = frame["time"]
        end = bisect_left(times, at)
        if end <= bars or any(times[end-i] != at-900*i for i in range(1, bars+2)):
            return None
        prices = frame["close"]
        volume = frame.get("volume_contracts", frame.get("volume"))
        for index in range(end-bars-1, end):
            if not all(isfinite(x) and x > 0 for x in (prices[index], volume[index])):
                return None
            if "confirmed" in frame and frame["confirmed"][index] not in (True, "1"):
                return None
        change = prices[end-1]/prices[end-bars-1]-1
        return change if isfinite(change) else None
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        return None


def relative_four_hour(asset, btc, direction, at):
    """Signed BTC momentum and asset lag for audit only, independently of peer coverage."""
    if direction not in ("LONG", "SHORT") or type(at) not in (int, float) or not isfinite(at) or at % 900:
        return {}
    market = _closed_move(btc, at, 16)
    own = _closed_move(asset, at, 16)
    if market is None or own is None:
        return {}
    side = 1 if direction == "LONG" else -1
    return dict(four_hour_asset_signed=side*own, four_hour_btc_signed=side*market,
                four_hour_btc_aligned_lag=int(side*market >= 0 and side*own <= side*market))


def breadth_evidence(frames, symbol, direction, at):
    if direction not in ("LONG", "SHORT") or not isinstance(at, (int, float)) or not isfinite(at) or at % 900:
        return {}
    side = 1 if direction == "LONG" else -1
    moves = {name: side*value for name, frame in frames.items()
             if (value := _closed_move(frame, at, 4)) is not None}
    peers = [move for name, move in moves.items() if name not in (symbol, "BTCUSDT")]
    if symbol not in moves or "BTCUSDT" not in moves or len(peers) < 6:
        return {}
    opposed = sum(move < 0 for move in peers)
    return dict(hour_peer_count=len(peers), hour_peer_against=opposed,
                hour_peer_median=median(peers), hour_asset_signed=moves[symbol],
                hour_btc_signed=moves["BTCUSDT"],
                hour_opposed=int(moves[symbol] < 0 and moves["BTCUSDT"] < 0
                                 and 3*opposed >= 2*len(peers)))
