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
