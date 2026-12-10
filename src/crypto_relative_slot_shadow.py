"""Observe relative strength for a filled crypto entry sharing its direction."""

import logging
import math


_LOG = logging.getLogger(__name__)
_BAR = 900


def _closed_hour(frame, entry_time):
    try:
        times = frame['time'][-5:]
        closes = [float(value) for value in frame['close'][-5:]]
        volumes = [float(value) for value in frame['volume'][-4:]]
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    expected = [entry_time - bar * _BAR for bar in range(5, 0, -1)]
    if (list(times) != expected or len(closes) != 5 or len(volumes) != 4
            or any(not math.isfinite(value) or value <= 0 for value in closes)
            or any(not math.isfinite(value) or value < 0 for value in volumes)
            or volumes[-1] == 0 or sum(value > 0 for value in volumes) < 3):
        return None
    return closes[-1] / closes[0] - 1


def signed_relative_hour(candles, btc, entry_time, direction):
    """Measure the last completed hour versus BTC in the trade direction."""
    own = _closed_hour(candles, entry_time)
    reference = _closed_hour(btc, entry_time)
    if own is None or reference is None or direction not in ('LONG', 'SHORT'):
        return None
    sign = 1 if direction == 'LONG' else -1
    strength = sign * (own - reference)
    return strength if math.isfinite(strength) else None


def record(position, signal, instrument, snapshot, local_instruments):
    """Log the candidate rule after protection and durable position tracking."""
    if '_relative_hour_shadow' not in signal:
        return
    direction = signal['direction'].lower()
    sides = snapshot.get('side_by_inst', {})
    held = [sides.get(member) for member in local_instruments]
    same = held.count(direction)
    unknown = sum(side not in ('long', 'short') for side in held)
    strength = signal['_relative_hour_shadow']
    if same and strength is not None:
        decision = 'would_block' if strength <= 0 else 'would_allow'
    elif unknown or same:
        decision = 'unknown'
    else:
        decision = 'would_allow'
    _LOG.info('crypto relative slot shadow position=%d signal=%d inst=%s direction=%s '
              'same=%d unknown=%d relative_hour=%s decision=%s',
              position, signal['id'], instrument, direction, same, unknown, strength, decision)
