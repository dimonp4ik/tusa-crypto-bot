import json

from src.crypto_breadth import breadth_evidence
from src.decision_context import context_json


def frame(last):
    return dict(time=list(range(0, 5400, 900)), close=[100]*4+[last, 1],
                volume_contracts=[1]*6, confirmed=[1]*5+[0])


def test_excludes_traded_asset_and_btc_and_ignores_forming_bar():
    frames = {str(i):frame(101 if i < 4 else 99) for i in range(6)}
    frames.update(BTCUSDT=frame(102), SOLUSDT=frame(104))
    evidence = breadth_evidence(frames, 'SOLUSDT', 'SHORT', 4500)
    assert evidence['hour_peer_against'] == 4 and evidence['hour_peer_count'] == 6
    assert evidence['hour_opposed'] == 1
    assert json.loads(context_json(evidence))['decision_evidence'] == evidence
    assert breadth_evidence(frames, 'SOLUSDT', 'LONG', 4500)['hour_opposed'] == 0
    frames['BTCUSDT'] = frame(98)
    assert breadth_evidence(frames, 'SOLUSDT', 'SHORT', 4500)['hour_opposed'] == 0


def test_missing_or_untraded_peers_do_not_assert_a_market_direction():
    for field, invalid in [('volume_contracts', 0), ('confirmed', 0), ('time', 3599), ('close', float('nan'))]:
        frames = {str(i):frame(101) for i in range(6)}
        frames.update(BTCUSDT=frame(102), SOLUSDT=frame(104))
        frames['1'][field][4] = invalid
        assert breadth_evidence(frames, 'SOLUSDT', 'SHORT', 4500) == {}


def test_relative_four_hour_is_signed_closed_and_serializable():
    from src.crypto_breadth import relative_four_hour
    at = 17 * 900
    def series(last):
        return dict(time=list(range(0, at+900, 900)), close=[100]*16+[last, 100000],
                    volume=[1]*17+[0], confirmed=[1]*17+[0])
    for side, asset, btc, expected in [('LONG', 99, 102, 1), ('SHORT', 101, 98, 1),
                                       ('LONG', 105, 102, 0), ('LONG', 96, 98, 0),
                                       ('SHORT', 98, 98, 1), ('SHORT', 97, 98, 0)]:
        result = relative_four_hour(series(asset), series(btc), side, at)
        assert result['four_hour_btc_aligned_lag'] == expected
        assert json.loads(context_json(result))['decision_evidence'] == result
    for field in ('confirmed', 'volume', 'close', 'time'):
        asset = series(101)
        asset[field][6] = 0
        assert relative_four_hour(asset, series(102), 'LONG', at) == {}
    assert relative_four_hour(series(99), series(102), 'LONG', at+300) == {}
