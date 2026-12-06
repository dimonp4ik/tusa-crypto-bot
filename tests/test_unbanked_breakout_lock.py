from contextlib import ExitStack
from unittest.mock import patch

import pytest

from src import autotrader as at


def breakout_setup(direction):
    sign = 1 if direction == "LONG" else -1
    entry = 100. - sign * .1
    boundary = 1800000000
    pos = dict(id=19, direction=direction, inst_id="TEST-SWAP", sl_algo_id="linked-stop",
               sl_px=entry, entry_order_avg_px=entry, tp1_skipped_minimum=1, tp1_sz=0)
    sig = dict(id=18, direction=direction, symbol="TESTUSDT", entry_price=100.,
               sl=100. - sign * 2, tp2=100. + sign * 4, tp1_hit_at=boundary - 55.)
    minute = [str((boundary - 60) * 1000), "100", "104", "96", str(entry + sign * 2.1),
              "3", "3", "300", "1"]
    return pos, sig, minute, boundary


@pytest.mark.parametrize("direction", ("LONG", "SHORT"))
def test_tightens_verified_stop_using_real_fill(direction):
    pos, sig, minute, boundary = breakout_setup(direction)
    sign = 1 if direction == "LONG" else -1
    target = round(pos["entry_order_avg_px"] + sign * .5, 1)
    creds = {}
    with ExitStack() as stack:
        stack.enter_context(patch.object(at, "_inst_id_of", return_value=pos["inst_id"]))
        stack.enter_context(patch.object(at, "get_profit_first_signal_family", return_value="breakout"))
        stack.enter_context(patch.object(at.time, "time", return_value=boundary + 8.))
        candles = stack.enter_context(patch.object(at, "get_xperp_entry_minutes", return_value=(minute,)))
        stack.enter_context(patch.object(at.okx, "get_xperp_spec", return_value={"tickSz": .1}))
        stack.enter_context(patch.object(at.okx, "get_live_protection_sl", side_effect=[
            (True, pos["sl_px"]), (True, target)]))
        stack.enter_context(patch.object(at.okx, "get_latest_public_fill", return_value=(
            pos["entry_order_avg_px"] + sign, boundary + 6.)))
        amend = stack.enter_context(patch.object(at.okx, "amend_protection_sl", return_value=(True, [])))
        save = stack.enter_context(patch.object(at, "at_update_position_sl"))
        at._lock_unbanked_breakout_profit(pos, sig, creds)
    candles.assert_called_once_with("TESTUSDT", boundary - 60, boundary)
    amend.assert_called_once_with(creds, pos["inst_id"], pos["sl_algo_id"], target)
    save.assert_called_once_with(pos["id"], target)


@pytest.mark.parametrize("blocked", (
    "banked", "no_fill", "not_breakout", "empty_minute", "unconfirmed_minute", "below_1r",
    "new_tp1", "stale_trade", "crossed_target", "past_stop", "live_sl_missing", "live_sl_below_be",
))
def test_leaves_the_existing_stop_when_evidence_is_incomplete(blocked):
    pos, sig, minute, boundary = breakout_setup("LONG")
    family, error = "breakout", None
    trade = (101., boundary + 6.)
    live = (True, pos["sl_px"])
    if blocked == "banked":
        pos["tp1_algo_id"] = "partial"
    elif blocked == "no_fill":
        pos["entry_order_avg_px"] = None
    elif blocked == "not_breakout":
        family = "trend_pullback"
    elif blocked == "empty_minute":
        minute[5] = "0"
    elif blocked == "unconfirmed_minute":
        error = ValueError("unconfirmed entry data")
    elif blocked == "below_1r":
        minute[4] = "101.8"
    elif blocked == "new_tp1":
        sig["tp1_hit_at"] = boundary + 1.
    elif blocked == "stale_trade":
        trade = (101., boundary + 1.)
    elif blocked == "crossed_target":
        trade = (sig["tp2"], boundary + 6.)
    elif blocked == "past_stop":
        trade = (100.3, boundary + 6.)
    elif blocked == "live_sl_missing":
        live = (False, "position no longer protected by this algo")
    elif blocked == "live_sl_below_be":
        live = (True, sig["sl"])
    with ExitStack() as stack:
        stack.enter_context(patch.object(at, "_inst_id_of", return_value=pos["inst_id"]))
        stack.enter_context(patch.object(at, "get_profit_first_signal_family", return_value=family))
        stack.enter_context(patch.object(at.time, "time", return_value=boundary + 8.))
        stack.enter_context(patch.object(at, "get_xperp_entry_minutes", return_value=(minute,), side_effect=error))
        stack.enter_context(patch.object(at.okx, "get_xperp_spec", return_value={"tickSz": .1}))
        stack.enter_context(patch.object(at.okx, "get_live_protection_sl", return_value=live))
        stack.enter_context(patch.object(at.okx, "get_latest_public_fill", return_value=trade))
        amend = stack.enter_context(patch.object(at.okx, "amend_protection_sl"))
        at._lock_unbanked_breakout_profit(pos, sig, {})
    amend.assert_not_called()


@pytest.mark.parametrize("broker_status", ("active", "only_acknowledged"))
def test_exchange_reconciliation_uses_confirmed_breakeven_in_the_same_poll(broker_status):
    pos, sig, _, _ = breakout_setup("LONG")
    pos.update(status="OPEN", user_id=10, signal_id=sig["id"])
    sig.update(status="TP1_PARTIAL", strategy_runner_mode="fixed_be")
    target = pos["sl_px"]
    pos['sl_px'] = sig['sl']
    creds = {"key": "fixture"}
    with ExitStack() as stack:
        stack.enter_context(patch.object(at, "AUTOTRADE_ENABLED", True))
        stack.enter_context(patch.object(at, "at_all_open_positions", return_value=[pos]))
        stack.enter_context(patch.object(at, "at_get", return_value={"user_id": 10}))
        stack.enter_context(patch.object(at, "_creds_of", return_value=creds))
        stack.enter_context(patch.object(at.okx, "get_position_size", return_value=(True, 1)))
        stack.enter_context(patch.object(at, "get_signal_by_id", return_value=sig))
        stack.enter_context(patch.object(at.okx, "get_xperp_spec", return_value={"tickSz": .1}))
        on_exchange = target if broker_status == 'active' else pos['sl_px']
        stack.enter_context(patch.object(at.okx, "get_live_protection_sl", return_value=(True, on_exchange)))
        amend = stack.enter_context(patch.object(at.okx, "amend_protection_sl", return_value=(True, [])))
        persist = stack.enter_context(patch.object(at, "at_update_position_sl"))
        lock = stack.enter_context(patch.object(at, "_lock_unbanked_breakout_profit"))
        at.poll_exchange_closes()
    if broker_status == 'active':
        persist.assert_called_once_with(pos['id'], target)
        amend.assert_not_called()
        lock.assert_called_once_with(dict(pos, sl_px=target), sig, creds)
    else:
        persist.assert_not_called()
        amend.assert_called_once_with(creds, pos['inst_id'], pos['sl_algo_id'], target)
        lock.assert_called_once_with(pos, sig, creds)
