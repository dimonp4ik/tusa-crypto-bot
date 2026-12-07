from dataclasses import replace
from unittest.mock import patch

import pytest

from src import db, rpi_entry_observer as rpi, swap_entry_observer as swap


BAR = 1_796_648_400_000
STAMP = BAR + 10_000
NATIVE = 'AVAX-USD_UM_XPERP-310530'
OTHER = 'AVAX-USDT-SWAP'
OBS = rpi.Observation('publication', 91, NATIVE, 'LONG', 11.88, 12.06, 12.24,
                      STAMP, STAMP + 2_000, 'spread exceeds limit')
XPERP_SPEC = dict(ctVal=10., lotSz=.1, minSz=.1, tickSz=.001)
SWAP_SPEC = dict(XPERP_SPEC, ctVal=1.)


def book(center, gap, *, at=STAMP + 25):
    return {'ts': at, 'bids': [[center - gap / 2, 100]], 'asks': [[center + gap / 2, 100]]}


def bars(price):
    return [[str(at), '0', '0', '0', str(price), '1', '0', '0', '1']
            for at in range(BAR - 8 * swap.BAR_MS, BAR, swap.BAR_MS)]


def test_basis_uses_only_complete_traded_intervals():
    a, b = bars(12.), bars(12.012)
    b += [[BAR, 0, 0, 0, 200, 1, 0, 0, '0']]
    assert swap.prior_basis(a,b,BAR) == pytest.approx(1.001)
    b[0][-1] = '0'
    assert swap.prior_basis(a,b,BAR) is None
    b[0][-1] = '1'
    b[-2][5] = '0'
    assert swap.prior_basis(a,b,BAR) is None


def test_basis_aligned_swap_passes_and_can_bank_a_valid_partial():
    result = swap.compare(OBS, book(12.,.01), book(12.012,.002), XPERP_SPEC, SWAP_SPEC,
                          STAMP + 100, 1.001)
    assert result['primary']['status'] == 'spread exceeds limit'
    assert result['alternative']['status'] == 'eligible'
    assert result['alternative']['tp1_actual_pct'] == pytest.approx(3.125)
    assert result['swap_levels'] == {'stop': 11.892, 'tp1': 12.072, 'tp2': 12.252}
    assert result['rescued']
    assert 'client_margin' not in result


def test_market_pass_is_neither_a_rescue_nor_a_basis_override():
    native, alt = book(12.,.002), book(12.012,.002)
    result = swap.compare(OBS,native,alt,XPERP_SPEC,SWAP_SPEC,STAMP+100,1.001)
    assert not result['rescued']
    result = swap.compare(OBS,native,alt,XPERP_SPEC,SWAP_SPEC,STAMP+100,1.)
    assert result['alternative']['status'] == 'basis_changed'
    assert not result['rescued']
    result = swap.compare(OBS,native,alt,XPERP_SPEC,SWAP_SPEC,STAMP+100,None)
    assert result['alternative']['status'] == 'basis_reference_unavailable'
    assert not result['rescued']


@pytest.mark.parametrize(('snapshot','observed'), [(STAMP-501,STAMP+100),(STAMP+25,STAMP+2_000)])
def test_pair_requires_fresh_and_close_book_timestamps(snapshot,observed):
    with pytest.raises(ValueError,match='contemporaneous'):
        swap.compare(OBS,book(12.,.01),book(12.012,.002,at=snapshot),XPERP_SPEC,SWAP_SPEC,observed,1.001)


def test_first_complete_comparison_is_persisted_under_its_own_stage(tmp_path,monkeypatch):
    monkeypatch.setattr(db,'DB_PATH',str(tmp_path/'swap.sqlite'))
    db.init_db()
    assert db.record_swap_entry_observation('publication',9,0,{'rescued':False})
    books = {NATIVE:book(12.,.01),OTHER:book(12.012,.002)}
    candles = {NATIVE:bars(12.),OTHER:bars(12.012)}
    with (patch.object(swap.okx,'get_order_book',side_effect=lambda inst, **_:books[inst]),
          patch.object(swap.okx,'get_xperp_spec',return_value=XPERP_SPEC),
          patch.object(swap,'_spec',return_value=SWAP_SPEC),
          patch.object(swap,'_candles',side_effect=lambda inst:candles[inst])):
        assert swap.observe(OBS,clock=lambda:(STAMP+100)/1000)
        assert not swap.observe(OBS,clock=lambda:(STAMP+100)/1000)
        assert swap.observe(replace(OBS,stage='execution'),clock=lambda:(STAMP+100)/1000)
    assert db.get_swap_entry_counts(0) == (2,2)
    assert db.get_rpi_entry_counts(0) == {}


def test_excludes_other_routes_and_expired_observations():
    with patch.object(swap.okx,'get_order_book') as public_book:
        assert not swap.observe(OBS,clock=lambda:(STAMP+2_000)/1000)
        assert not swap.observe(replace(OBS,instrument='BILL-USD_UM_XPERP-310718'),clock=lambda:STAMP/1000)
    public_book.assert_not_called()


def test_rpi_enqueue_removes_account_specific_margin_for_swap():
    with (patch.object(rpi.time,'time',return_value=STAMP/1000),
          patch.object(rpi,'_worker') as worker,
          patch.object(rpi,'_QUEUE') as rpi_queue,
          patch.object(swap,'enqueue') as observe):
        worker.is_alive.return_value = True
        rpi.record('execution',91,NATIVE,'LONG',stop=11.88,tp1=12.06,tp2=12.24,
                   reason='spread exceeds limit',deadline_ms=STAMP+2_000,client_margin=3.31)
    assert rpi_queue.put_nowait.call_args.args[0].client_margin == 3.31
    assert observe.call_args.args[0].client_margin is None
