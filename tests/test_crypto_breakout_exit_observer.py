from unittest.mock import Mock

import pytest

from src import crypto_breakout_exit_observer as observer, db


BOUNDARY = 1800900
INSTRUMENT = 'BTC-USD_UM_XPERP-310404'


def minutes(start, end, *, high=101, low=93, close=94):
    return [(str(t*1000), '99', str(high), str(low), str(close), '1', '1', '1', '1')
            for t in range(start,end,60)]


@pytest.fixture
def position(tmp_path, monkeypatch):
    monkeypatch.setattr(db,'DB_PATH',str(tmp_path/'observer.sqlite3'))
    db.init_db()
    db.at_add_allowed(7,1)
    signal = db.log_signal(dict(symbol='BTCUSDT',direction='LONG',current_price=100.),105.,120.,90.)
    intent = db.at_create_entry_intent(signal,7,INSTRUMENT,'LONG',1.,100.,10.,90.,'observer1')
    with db._conn() as conn:
        conn.execute('UPDATE signals SET strategy_entry_bar_ts=? WHERE id=?',(BOUNDARY-900,signal))
        conn.execute("UPDATE autotrade_positions SET status='OPEN', sl_algo_id='oco1', entry_filled_sz=1, "
                     'entry_last_fill_ms=? WHERE id=?',((BOUNDARY-885)*1000,intent))
    row, = db.breakout_exit_positions(BOUNDARY)
    return row


def test_confirmed_weak_path_and_executable_quote_are_recorded_once(position,monkeypatch):
    monkeypatch.setattr(db,'get_profit_first_signal_family',lambda signal: 'breakout')
    monkeypatch.setattr(observer,'get_xperp_instruments',lambda: {'BTC':INSTRUMENT})
    monkeypatch.setattr(observer,'get_xperp_entry_minutes',lambda symbol,start,end: minutes(start,end))
    quote = Mock(return_value=dict(ts=(BOUNDARY+17)*1000,bids=[[94,2]],asks=[[94.01,2]]))
    monkeypatch.setattr(observer.okx_trader,'get_order_book',quote)
    submit = Mock(side_effect=AssertionError('shadow cannot send an order'))
    monkeypatch.setattr(observer.okx_trader,'place_market_entry',submit)
    observer.observe_breakout_exits(clock=lambda: BOUNDARY+18)
    observer.observe_breakout_exits(clock=lambda: BOUNDARY+19)
    quote.assert_called_once_with(INSTRUMENT,timeout=1.)
    submit.assert_not_called()
    assert db.get_breakout_exit_counts(BOUNDARY)==(1,1,0)
    assert db.get_signal_by_id(position['signal_id'])['status']=='OPEN'


@pytest.mark.parametrize(('kwargs','expected'), [({'low':89},'original_bracket_touched'),
    ({'high':105},'original_bracket_touched'), ({'close':99},'hold'), ({'high':103},'hold')])
def test_older_bracket_and_favorable_progress_take_precedence(position,kwargs,expected):
    assert observer.assess(position,BOUNDARY,lambda start,end:minutes(start,end,**kwargs))['status']==expected


def test_late_job_never_loads_positions(monkeypatch):
    select = Mock(side_effect=AssertionError('outside the quote window'))
    monkeypatch.setattr(db,'breakout_exit_positions',select)
    observer.observe_breakout_exits(clock=lambda: BOUNDARY+31)
    select.assert_not_called()


def test_concurrent_close_prevents_storing_a_late_quote(position):
    db.at_close_position(position['id'],'EXCHANGE_FLAT')
    assert not db.record_breakout_exit_observation(position['id'],BOUNDARY,BOUNDARY+18,{'status':'quoted'})
    assert db.get_breakout_exit_counts(BOUNDARY)==(0,0,0)


def test_counts_only_confirmed_outcome_after_observation(position):
    assert db.record_breakout_exit_observation(position['id'],BOUNDARY,BOUNDARY+18,{'status':'quoted'})
    db.at_close_position(position['id'],'EXCHANGE_FLAT')
    with db._conn() as conn:
        conn.execute('UPDATE autotrade_positions SET exit_receipt_json=json_object('
                     "'last_exit_ms',?,'pnl_after_fees_usdc',-0.1) WHERE id=?",
                     ((BOUNDARY+17)*1000,position['id']))
    assert db.get_breakout_exit_counts(BOUNDARY)==(1,1,0)
    with db._conn() as conn:
        conn.execute("UPDATE autotrade_positions SET exit_receipt_json=json_set(exit_receipt_json,'$.last_exit_ms',?) "
                     'WHERE id=?',((BOUNDARY+19)*1000,position['id']))
    assert db.get_breakout_exit_counts(BOUNDARY)==(1,1,1)
