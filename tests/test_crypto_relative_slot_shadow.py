import logging

import pytest

from src.crypto_relative_slot_shadow import record, signed_relative_hour


def candles(last, volume=None, timestamp=3600):
    return {'time': [0, 900, 1800, 2700, timestamp],
            'close': [100, 100, 100, 100, last],
            'volume': [1, *(volume or [1, 1, 1, 1])]}


def test_relative_strength_aligns_closed_activity_and_trade_direction():
    assert signed_relative_hour(candles(102), candles(101), 4500, 'LONG') == pytest.approx(.01)
    assert signed_relative_hour(candles(102), candles(101), 4500, 'SHORT') == pytest.approx(-.01)
    assert signed_relative_hour(candles(102), candles(102), 4500, 'LONG') == 0
    assert signed_relative_hour(candles(102), candles(101, timestamp=4500), 4500, 'LONG') is None
    assert signed_relative_hour(candles(102, [1, 1, 1, 0]), candles(101), 4500, 'LONG') is None


@pytest.mark.parametrize(('relative', 'side', 'expected'), [
    (-.01, 'long', 'would_block'), (0, 'long', 'would_block'),
    (.01, 'long', 'would_allow'), (None, 'long', 'unknown'),
    (-.01, None, 'unknown'), (-.01, 'short', 'would_allow'),
])
def test_observation_counts_own_crypto_positions_and_uses_verified_sides(caplog, relative, side, expected):
    signal = dict(id=19, direction='LONG', _relative_hour_shadow=relative)
    snapshot = dict(side_by_inst={'BTC': side, 'UNRELATED_STOCK': 'long'})
    with caplog.at_level(logging.INFO):
        record(12, signal, 'ETH', snapshot, {'BTC'})
    assert f'decision={expected}' in caplog.text
    assert 'position=12 signal=19' in caplog.text
    assert 'UNRELATED_STOCK' not in caplog.text


def test_other_signal_routes_emit_no_observation(caplog):
    with caplog.at_level(logging.INFO):
        record(12, {'id': 19, 'direction': 'LONG'}, 'ETH', {}, set())
    assert not caplog.records
