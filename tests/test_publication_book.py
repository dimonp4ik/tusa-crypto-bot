import logging
from unittest.mock import Mock, patch

import pytest

import main
from src import db
from src.crypto_venue_router import family_signals
from src.execution_guard import execution_quote_with_retry
from src.publication_book import publication_book


def book(spread_bps, stamp=100_000):
    offset = spread_bps / 200
    return dict(ts=stamp, asks=[[100 + offset, 10]], bids=[[100 - offset, 10]])


@pytest.mark.parametrize('second,blocked', [
    (book(80, 100_100), True), (book(3, 100_100), False),
    (book(80), False), (book(80, 10), False), (None, False),
])
def test_only_two_distinct_fresh_wide_books_block_publication(second, blocked):
    fetch = Mock(side_effect=[book(80), second])
    wait = Mock()
    assert publication_book(fetch, clock=lambda: 100.2, sleep=wait)[0] is blocked
    wait.assert_called_once_with(.35)


def test_execution_rechecks_are_staggered_and_cannot_run_past_the_deadline():
    fetch = Mock(side_effect=[book(80), book(80, 100_200), book(3, 100_800)])
    now = 100_000
    elapsed = []

    def sleep(seconds):
        nonlocal now
        elapsed.append(seconds)
        now += seconds * 1000

    with pytest.raises(ValueError, match='entry deadline elapsed'):
        execution_quote_with_retry(fetch, 'LONG', 1, clock_ms=lambda: now, sleep=sleep,
                                   deadline_ms=100_500)
    assert fetch.call_count == 2
    assert elapsed == pytest.approx([.2, .6])


def test_wide_candidate_does_not_take_the_remaining_signal_slot(caplog):
    caplog.set_level(logging.INFO, logger=main.log.name)
    stock = hasattr(main, '_publish_stock_venue_candidates')
    publish = main._publish_stock_venue_candidates if stock else main._publish_venue_candidates
    source = 'stock_xperp_native_shadow' if stock else 'venue_shadow_profit_first_2r'
    candidates = [(dict(symbol=f'{s}USDT', direction='LONG', source=source,
                        _shadow_only=False, strategy_entry_bar_ts=980.), i)
                  for i, s in enumerate(('BILL', 'LINK'), 1)]
    books = [book(80, 999_100), book(79, 999_200), book(2, 999_300)]
    with patch.object(main.time, 'time', return_value=1000.), \
            patch('src.publication_book.time.sleep'), \
            patch.object(main, 'get_recent_signals', return_value=[]), \
            patch.object(main, 'send_signal', return_value=True) as send, \
            patch.object(main, 'mark_setup_blocked') as blocked, \
            patch.object(main, 'mark_setup_sent') as sent, \
            patch.object(main, '_cache_signal'), \
            patch.object(main._okx_trade, 'get_order_book', side_effect=books):
        if stock:
            with patch.object(main, 'is_earnings_blackout', return_value=(False, '')):
                result = publish(candidates, instruments={'BILL': 'BILL-X', 'LINK': 'LINK-X'})
        else:
            result = publish(candidates, instruments={'BILL': 'BILL-X', 'LINK': 'LINK-X'})
    assert result == 1
    blocked.assert_called_once_with(1, 'spread_at_publish')
    sent.assert_called_once_with(2)
    assert send.call_args.args[0]['symbol'] == 'LINKUSDT'
    if not stock:
        assert 'setup=1 symbol=BILLUSDT bar=980.0 started_ms=1000000 receipts_ms=1000000,1000000 wide=True' in caplog.text
        assert 'setup=2 symbol=LINKUSDT bar=980.0 started_ms=1000000 receipts_ms=1000000 wide=False' in caplog.text


def test_rpi_observation_of_wide_route_cannot_publish_or_trade():
    candidate = dict(symbol='AAVEUSDT', direction='LONG', source='venue_shadow_profit_first_2r',
                     _shadow_only=False, _profit_first_material_shadow=True, strategy_entry_bar_ts=980.,
                     _decision_context={'family': 'breakout'}, current_price=100., atr=.75,
                     fixed_stop_atr=2., fixed_target_r=.5, fixed_runner_target_r=2.)
    with patch.object(main.time, 'time', return_value=1000.), \
         patch('src.publication_book.time.sleep'), \
         patch.object(main, 'get_recent_signals', return_value=[]), \
         patch.object(main, 'send_signal') as send, \
         patch.object(main, 'mark_setup_blocked') as blocked, \
         patch.object(main._okx_trade, 'get_order_book', side_effect=[book(80, 999_100), book(79, 999_200)]), \
         patch('src.rpi_entry_observer.record') as observe, \
         patch.object(main.autotrader, 'open_positions_for_signal') as order:
        assert main._publish_venue_candidates([(candidate, 8)], instruments={'AAVE': 'AAVE-X'}) == 0
    blocked.assert_called_once_with(8, 'spread_at_publish')
    observe.assert_called_once_with('publication', 8, 'AAVE-X', 'LONG', stop=98.5,
                                    tp1=100.75, tp2=103., reason='spread exceeds limit',
                                    deadline_ms=int((980+main._MAX_VENUE_ENTRY_DELAY_SEC)*1000))
    send.assert_not_called()
    order.assert_not_called()


@pytest.mark.parametrize("side,close,high,low,expected", [
    ("LONG", 102., 104., 99., 101.),
    ("SHORT", 98., 101., 96., 99.),
])
def test_breakout_level_comes_from_bars_before_the_signal(side, close, high, low, expected):
    candles = dict(close=[100.] * 99 + [close], high=[101.] * 99 + [high], low=[99.] * 99 + [low])
    breakout = next(row for row in family_signals(candles) if row["family"] == "breakout")
    assert breakout["direction"] == side
    assert breakout["breakout_level"] == expected


def test_breakout_audit_preserves_publication_quote_and_counts_closed_signals(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "audit.db"))
    db.init_db()
    now = main.time.time()
    controls = [
        ("LONG", 100.02, 99.99, 100.01, "SL_HIT", -1.05),
        ("SHORT", 100., 100.01, 100.03, "SL_HIT", -1.),
        ("LONG", 99.98, 99.99, 100.01, "OPEN", None),
        ("SHORT", 100., 99.97, 99.99, "TP2_HIT", 2.),
        ("LONG", 100., 100., 100.01, "SL_HIT", -1.),
        ("SHORT", 100., 99.99, 100., "TP2_HIT", 2.),
    ]
    for side, boundary, bid, ask, status, rr in controls:
        analysis = dict(source="venue_shadow_profit_first_2r", symbol="TEST", direction=side,
                        current_price=100., _decision_context=dict(family="breakout", breakout_level=boundary))
        setup = db.log_setup_candidate(analysis)
        signal = db.log_signal(analysis, 101., 102., 99.)
        db.link_setup_to_signal(setup, signal)
        db.record_breakout_publication_quote(setup, bid=bid, ask=ask, observed_at=now)
        db.record_breakout_publication_quote(setup, bid=110., ask=111., observed_at=now)
        if status != "OPEN":
            db.update_signal_status(signal, status, exit_price=100., realized_r=rr)

    empty = dict(source="venue_shadow_profit_first_2r", symbol="TEST", direction="LONG",
                 current_price=100., _decision_context=dict(family="breakout", breakout_level=100.))
    setup = db.log_setup_candidate(empty)
    signal = db.log_signal(empty, 101., 102., 99.)
    db.link_setup_to_signal(setup, signal)
    db.record_breakout_publication_quote(setup, bid=101., ask=99., observed_at=now)
    assert db.breakout_publication_outcomes(now - 60) == {
        "back_inside": dict(observed=2, closed=2, stops=2, gross_r=-2.05),
        "across_boundary": dict(observed=2, closed=2, stops=1, gross_r=1.),
        "outside": dict(observed=2, closed=1, stops=0, gross_r=2.),
    }


def test_breakout_audit_keeps_preflight_distinct_from_research_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "audit.db"))
    db.init_db()
    now = main.time.time()
    ctx = dict(family="breakout", breakout_level=100.02)
    analysis = dict(source="venue_shadow_profit_first_2r", symbol="TESTUSDT", direction="LONG",
                    current_price=100., _decision_context=ctx)
    _, snap, observed = publication_book(lambda: book(2., now * 1000), clock=lambda: now)
    first = db.log_setup_candidate(analysis)
    second = db.log_setup_candidate(analysis)
    for setup in (first, second):
        db.link_setup_to_signal(setup, db.log_signal(analysis, 101., 102., 99.))
    with patch.object(main, "get_xperp_instruments", return_value={"TEST": "TEST-X"}), \
            patch.object(main._okx_trade, "get_xperp_spec", return_value={"ctVal": 1.}), \
            patch.object(main._okx_trade, "get_order_book", return_value=book(2.)):
        main._record_candidate_decision_books([
            (dict(analysis, _publication_book=(snap, observed)), first),
            (analysis, second),
        ])
    assert db.breakout_publication_outcomes(now - 60)["back_inside"]["observed"] == 1
