import pytest
from src.breakout_reclaim import ReclaimObserver, reclaim


def sample(last):
    close = [100.] * 17 + last
    return dict(time=[i*900 for i in range(len(close))], close=close, volume=[1]*len(close),
                confirmed=[1]*len(close))


@pytest.mark.parametrize('side,sign', [('LONG', 1), ('SHORT', -1)])
def test_first_recross_is_causal_and_does_not_repeat(side, sign):
    origin = 17*900
    asset = sample([100-sign, 100+sign, 100-2*sign, 100+sign])
    btc = sample([100+2*sign]*4)
    assert reclaim(asset, btc, origin+1800, origin, side, 100)
    assert not reclaim(asset, btc, origin+3600, origin, side, 100)
    assert not reclaim(asset, btc, origin+4500, origin, side, 100)
    assert not reclaim(asset, sample([100-sign]*4), origin+1800, origin, side, 100)
    asset["confirmed"][17] = 0
    assert not reclaim(asset, btc, origin+1800, origin, side, 100)


def test_scan_observation_expires_and_is_not_duplicated():
    obs = ReclaimObserver()
    t = 17*900
    seed = dict(family='breakout', entry_time=t, direction='LONG', entry=101., sl=99., breakout_level=100.)
    initial = dict(BTCUSDT=sample([]), X=sample([]))
    assert not obs.observe(initial,t,[('X',seed)]*2)
    assert len(obs.pending)==1
    later = dict(BTCUSDT=sample([100,103]), X=sample([99,101]))
    assert len(obs.observe(later,t+1800,[]))==1
    assert not obs.observe(later,t+1800,[])
    obs.observe(initial,t,[('X',seed)])
    assert not obs.observe(later,t+4500,[])
    assert not obs.pending
