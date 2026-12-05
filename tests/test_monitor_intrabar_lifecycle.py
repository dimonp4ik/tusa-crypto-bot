from unittest.mock import patch
from types import SimpleNamespace

import pytest

import main
from src import telegram_notifier as notifier
from src import db


def signal(**overrides):
    row = {
        "id": 77,
        "symbol": "TESTUSDT",
        "direction": "LONG",
        "entry_price": 100.0,
        "tp1": 101.0,
        "tp2": 102.0,
        "sl": 99.0,
        "opened_at": 1000.0,
        "status": "OPEN",
        "atr": 1.0,
        "strategy_bar_seconds": 300,
        "strategy_entry_bar_ts": 1000.0,
        "strategy_runner_mode": "fixed_be",
        "strategy_tp1_close_frac": .7,
        "strategy_stop_on_close": 0,
        "strategy_max_bars": 0,
        "strategy_expire_at": 0,
    }
    row.update(overrides)
    return row


def candle(*, high, low, close, confirmed=False):
    return {
        "time": [1000.0],
        "open": [100.0],
        "high": [high],
        "low": [low],
        "close": [close],
        "confirmed": [confirmed],
    }


def run_monitor(row, bars, *, deep_breached=True):
    with patch.object(main, "get_open_signals", return_value=[row]), \
         patch.object(main, "get_klines_xperp", return_value=bars), \
         patch.object(main, "update_signal_status") as update, \
         patch.object(main, "send_signal_update", return_value=True) as notify, \
         patch.object(main.autotrader, "mirror_transition") as mirror, \
         patch.object(main, "_deep_feed_breached", return_value=deep_breached), \
         patch.object(main, "time", SimpleNamespace(time=lambda: 2000.0)):
        main._check_open_signals()
    return update, notify, mirror


def test_one_poll_crossing_both_targets_records_and_notifies_both():
    update, notify, mirror = run_monitor(
        signal(), candle(high=102.4, low=99.5, close=102.2))

    assert [item.args[1] for item in update.call_args_list] == [
        "TP1_PARTIAL", "TP2_HIT"]
    assert [item.args[1] for item in notify.call_args_list] == [
        "TP1_PARTIAL", "TP2_HIT"]
    assert [item.args[1] for item in mirror.call_args_list] == [
        "TP2_HIT"]


def native_fixed_runner(**overrides):
    values = dict(reason='Forward X-Perp shadow module: profit_first_material_2r',
                  opened_at=900., strategy_entry_bar_ts=900., strategy_bar_seconds=900,
                  strategy_tp1_close_frac=.05)
    return signal(**(values | overrides))


def contested_strategy_bar(opening=100., high=102.2, low=98.8, close=102.1):
    return dict(time=[1800.], open=[opening], high=[high], low=[low], close=[close], confirmed=[0])


def minute(stamp, opening, high, low, close, volume=1):
    return [str(stamp * 1000), *map(str, (opening, high, low, close, volume, volume)), '0', '1']


def test_native_runner_records_tp1_then_original_stop_before_later_tp2():
    bars = contested_strategy_bar()
    minutes = [minute(1800, 100, 101.2, 100, 101.1), minute(1860, 98.8, 99.3, 98.8, 99.3),
               minute(1920, 100, 102.2, 100, 102.1)]
    with patch('src.binance_client.get_xperp_entry_minutes', return_value=minutes) as load:
        update, notify, mirror = run_monitor(native_fixed_runner(), bars)

    load.assert_called_once_with('TESTUSDT', 1800, 1980)
    assert [call.args[1] for call in update.call_args_list] == ['TP1_PARTIAL', 'TP1_STOP']
    assert [call.args[1] for call in notify.call_args_list] == ['TP1_PARTIAL', 'TP1_STOP']
    assert update.call_args.args[2] == 98.8
    assert update.call_args.kwargs['realized_r'] == pytest.approx(-1.09)
    assert mirror.call_args.args[1:3] == ('TP1_STOP', 98.8)


@pytest.mark.parametrize(('direction', 'open_px', 'target_print', 'reverse_print', 'target', 'stop'), [
    ('LONG', 100.6, 102.2, 99.8, 102., 99.),
    ('SHORT', 99.4, 97.8, 100.2, 98., 101.),
])
def test_native_runner_later_tp2_beats_breakeven_when_okx_traded_target_first(
        direction, open_px, target_print, reverse_print, target, stop):
    bars = contested_strategy_bar(open_px, max(target_print, reverse_print), min(target_print, reverse_print),
                                  reverse_print)
    minutes = [minute(1800, open_px, max(open_px, target_print), min(open_px, target_print), target_print),
               minute(1860, *([reverse_print] * 4)), minute(1920, *([reverse_print] * 4))]
    row = native_fixed_runner(direction=direction, tp1=(100 + target) / 2, tp2=target, sl=stop,
                              status='TP1_PARTIAL', runner_activation_bar_ts=900.)
    with patch('src.binance_client.get_xperp_entry_minutes', return_value=minutes):
        update, notify, mirror = run_monitor(row, bars)

    assert update.call_args.args[1:3] == ('TP2_HIT', target)
    assert update.call_args.kwargs['realized_r'] == pytest.approx(1.95)
    assert notify.call_args.args[1:3] == mirror.call_args.args[1:3] == ('TP2_HIT', target)


def test_native_runner_does_not_close_on_incomplete_ambiguous_evidence():
    with patch('src.binance_client.get_xperp_entry_minutes', return_value=[]) as load:
        update, notify, mirror = run_monitor(native_fixed_runner(), contested_strategy_bar())
    load.assert_called_once_with('TESTUSDT', 1800, 1980)
    update.assert_not_called()
    notify.assert_not_called()
    mirror.assert_not_called()


def test_native_runner_uses_trade_order_when_tp1_sl_and_tp2_share_one_second():
    bars = contested_strategy_bar(close=98.8)
    minutes = [minute(1800, 100, 102.2, 98.8, 98.8, 3), minute(1860, 98.8, 98.8, 98.8, 98.8, 0),
               minute(1920, 98.8, 98.8, 98.8, 98.8, 0)]
    seconds = [minute(t, 100, 100, 100, 100, 0) for t in range(1800, 1860)]
    seconds[5] = minute(1805, 100, 102.2, 98.8, 98.8, 3)
    tape = [dict(ts=1_805_100, tradeId=9, px=102.2, sz=1), dict(ts=1_805_200, tradeId=10, px=98.8, sz=1),
            dict(ts=1_805_000, tradeId=8, px=100, sz=1)]
    with patch('src.binance_client.get_xperp_entry_minutes', return_value=minutes), \
            patch('src.binance_client.get_xperp_entry_seconds', return_value=seconds), \
            patch('src.binance_client.get_xperp_entry_second_trades', return_value=tape) as load:
        update, notify, mirror = run_monitor(native_fixed_runner(), bars)

    load.assert_called_once_with('TESTUSDT', 1805)
    assert [call.args[1] for call in update.call_args_list] == ['TP1_PARTIAL', 'TP2_HIT']
    assert [call.args[1] for call in notify.call_args_list] == ['TP1_PARTIAL', 'TP2_HIT']
    assert mirror.call_args.args[1:3] == ('TP2_HIT', 102.)


def test_monitor_prioritizes_all_exchange_actions_over_telegram_delivery():
    actions = []
    with patch.object(main, "get_open_signals", return_value=[signal(), signal(id=78)]), \
         patch.object(main, "get_klines_xperp", return_value=candle(high=101.1, low=99.5, close=101.1)), \
         patch.object(main, "update_signal_status"), \
         patch.object(main, "send_signal_update", side_effect=lambda row, *args: actions.append(("channel", row["id"]))), \
         patch.object(main.autotrader, "_dm", side_effect=lambda uid, message: actions.append(("dm", uid))), \
         patch.object(main, "time", SimpleNamespace(time=lambda: 2000.0)):
        def mirror(row, status, price, *, notify):
            assert status == "TP1_PARTIAL" and row["tp1_hit_at"] == 2000.0
            actions.append(("exchange", row["id"]))
            notify(row["id"], "updated")

        with patch.object(main.autotrader, "mirror_transition", side_effect=mirror):
            main._check_open_signals()

    assert actions == [("exchange", 77), ("exchange", 78), ("channel", 77), ("dm", 77),
                       ("channel", 78), ("dm", 78)]


def test_tp1_channel_update_describes_model_fraction():
    with patch.object(notifier, "_send_message", return_value=True) as send:
        notifier.send_signal_update(signal(), "TP1_PARTIAL", 101.)
    msg = send.call_args.args[0]
    assert "Доля TP1 в расчёте сигнала — 70%" in msg
    assert "Зафиксировано 70% позиции" not in msg


def test_native_router_defers_exit_until_its_own_market_returns():
    external = candle(high=103.0, low=98.0, close=102.0)
    for reason in ("Frozen X-Perp module: example", "Forward X-Perp shadow module: example"):
        for unavailable in (None, {"time": [], "close": []}):
            with patch.object(main, "get_klines", return_value=external) as fallback:
                update, notify, mirror = run_monitor(signal(reason=reason), unavailable)
            fallback.assert_not_called()
            update.assert_not_called()
            notify.assert_not_called()
            mirror.assert_not_called()

    update, notify, mirror = run_monitor(
        signal(reason="Forward X-Perp shadow module: example"),
        candle(high=100.2, low=98.0, close=98.5))
    for transition in (update, notify, mirror):
        assert transition.call_args.args[1] == "SL_HIT"


def test_legacy_signal_keeps_its_global_fallback():
    with patch.object(main, "get_klines",
                      return_value=candle(high=100.2, low=98.0, close=98.5)) as fallback:
        update, notify, mirror = run_monitor(signal(reason="Legacy setup"), None)
    fallback.assert_called_once()
    for transition in (update, notify, mirror):
        assert transition.call_args.args[1] == "SL_HIT"


def test_exchange_backstop_wins_over_tp2_inside_same_candle():
    # Even an optional deep-feed disagreement cannot undo a real exchange
    # backstop fill on the traded X-Perp venue.
    with patch.object(main, "STOP_EXCHANGE_BACKSTOP_R", 1.5), \
         patch("config.STOP_REQUIRE_GLOBAL_CONFIRM", True):
        update, notify, _ = run_monitor(
            signal(strategy_stop_on_close=1),
            candle(high=102.4, low=98.4, close=101.5),
            deep_breached=False)

    assert [item.args[1] for item in update.call_args_list] == ["SL_HIT"]
    assert update.call_args.args[2] == 98.5
    assert [item.args[1] for item in notify.call_args_list] == ["SL_HIT"]


def test_single_target_does_not_invent_intermediate_tp1_transition():
    update, notify, mirror = run_monitor(
        signal(tp1=102.0, tp2=102.0, strategy_runner_mode="single_target",
               strategy_tp1_close_frac=1.0),
        candle(high=102.4, low=99.5, close=102.2))

    assert [item.args[1] for item in update.call_args_list] == ["TP2_HIT"]
    assert [item.args[1] for item in notify.call_args_list] == ["TP2_HIT"]
    assert [item.args[1] for item in mirror.call_args_list] == ["TP2_HIT"]


def test_gap_through_stop_uses_later_bar_open_and_real_loss_r():
    row = signal(
        direction="SHORT", entry_price=100.0, sl=101.0,
        tp1=97.5, tp2=97.5, strategy_runner_mode="single_target",
        strategy_tp1_close_frac=1.0,
    )
    bars = {
        "time": [1000.0, 1300.0],
        "open": [100.0, 102.5], "high": [100.4, 103.0],
        "low": [99.8, 102.0], "close": [100.1, 102.7],
        "confirmed": [True, False],
    }
    update, notify, mirror = run_monitor(row, bars)

    assert update.call_args.args[1] == "SL_HIT"
    assert update.call_args.args[2] == 102.5
    assert update.call_args.kwargs["realized_r"] == -2.5
    assert notify.call_args.args[2] == 102.5
    assert mirror.call_args.args[2] == 102.5


def test_stop_notification_shows_gap_adjusted_r():
    sent = []
    row = signal(direction="SHORT", entry_price=100.0, sl=101.0)
    with patch.object(notifier, "_send_message",
                      side_effect=lambda message: sent.append(message) or True):
        assert notifier.send_signal_update(row, "SL_HIT", 102.5)

    assert "-2.50R" in sent[0]


def test_single_target_update_uses_single_target_wording():
    sent = []
    row = signal(tp1=102.0, tp2=102.0,
                 strategy_runner_mode="single_target",
                 strategy_tp1_close_frac=1.0)
    with patch.object(notifier, "_send_message",
                      side_effect=lambda message: sent.append(message) or True):
        assert notifier.send_signal_update(row, "TP2_HIT", 102.0)

    assert "ЦЕЛЬ ДОСТИГНУТА" in sent[0]
    assert "TP2 ДОСТИГНУТ" not in sent[0]


def test_fixed_runner_update_reports_its_actual_strategy_interval():
    sent = []
    row = signal(strategy_bar_seconds=900)
    with patch.object(notifier, "_send_message",
                      side_effect=lambda message: sent.append(message) or True):
        assert notifier.send_signal_update(row, "TP1_PARTIAL", 101.0)

    assert "следующей 15m свечи" in sent[0]
    assert "следующей 5m свечи" not in sent[0]


def test_original_stop_after_observed_tp1_wins_over_same_bar_tp2():
    row = signal(
        status="TP1_PARTIAL", tp1=100.5, tp2=102.0, sl=99.0,
        strategy_tp1_close_frac=.05, runner_activation_bar_ts=1000.0,
        tp1_hit_at=1050.0)
    update, notify, mirror = run_monitor(
        row, candle(high=102.4, low=98.8, close=99.2))

    assert [item.args[1] for item in update.call_args_list] == ["TP1_STOP"]
    assert update.call_args.kwargs["realized_r"] == -.925
    assert [item.args[1] for item in notify.call_args_list] == ["TP1_STOP"]
    assert [item.args[1] for item in mirror.call_args_list] == ["TP1_STOP"]
    assert "TP1_STOP" in db.FINAL_STATUSES
    assert "TP1_STOP" in db.TP1_STATUSES
    assert "TP1_STOP" not in db.PROFIT_STATUSES


def test_short_runner_uses_the_same_post_tp1_stop_ordering():
    row = signal(
        direction="SHORT", status="TP1_PARTIAL", tp1=99.5, tp2=98.0,
        sl=101.0, strategy_tp1_close_frac=.05,
        runner_activation_bar_ts=1000.0, tp1_hit_at=1050.0)
    update, notify, mirror = run_monitor(
        row, candle(high=101.2, low=97.6, close=100.8))

    assert update.call_args.args[1] == "TP1_STOP"
    assert update.call_args.kwargs["realized_r"] == -.925
    assert notify.call_args.args[1] == "TP1_STOP"
    assert mirror.call_args.args[1] == "TP1_STOP"


def test_tp1_stop_notification_reports_blended_result():
    sent = []
    row = signal(tp1=100.5, strategy_tp1_close_frac=.05)
    with patch.object(notifier, "_send_message",
                      side_effect=lambda message: sent.append(message) or True):
        assert notifier.send_signal_update(row, "TP1_STOP", 99.0)

    assert "ОСТАТОК ЗАКРЫТ ПО СТОПУ" in sent[0]
    assert "-0.925R" in sent[0]
