import logging
from unittest.mock import patch

import pytest

from src import autotrader as at


def test_exchange_ack_and_protective_readback_are_separate(caplog):
    position = dict(id=7, direction='LONG', inst_id='TEST-X', sl_algo_id='algo', entry_px=100., sl_px=99.)
    signal = dict(id=8, entry_price=100.02, tp1_hit_at=1.)
    with (caplog.at_level(logging.INFO, logger=at.log.name),
          patch.object(at.okx, 'get_xperp_spec', return_value={'tickSz': .01}),
          patch.object(at.okx, 'get_live_protection_sl', side_effect=[(True, 99.), (True, 100.)]),
          patch.object(at.okx, 'amend_protection_sl', return_value=(True, {})) as amend,
          patch.object(at, 'at_update_position_sl') as write):
        at._move_stop_to_breakeven(position, signal, {})
        write.assert_not_called()
        at._move_stop_to_breakeven(position, signal, {})

    amend.assert_called_once_with({}, 'TEST-X', 'algo', 100.)
    write.assert_called_once_with(7, 100.)
    assert 'stage=acknowledged' in caplog.text and 'stage=confirmed' in caplog.text


@pytest.mark.parametrize("direction,original,fill", [("LONG", 99., 100.12), ("SHORT", 101., 99.87)])
def test_breakeven_uses_verified_order_average_and_never_relaxes_protection(direction, original, fill):
    position = dict(id=7, direction=direction, inst_id="TEST-X", sl_algo_id="algo",
                    entry_px=100., entry_order_avg_px=fill, sl_px=original)
    signal = dict(id=8, entry_price=100.02, tp1_hit_at=1.)
    with (patch.object(at.okx, "get_xperp_spec", return_value={"tickSz": .01}),
          patch.object(at.okx, "get_live_protection_sl", return_value=(True, original)),
          patch.object(at.okx, "amend_protection_sl", return_value=(True, {})) as amend):
        at._move_stop_to_breakeven(position, signal, {})
        tighter = 100.5 if direction == "LONG" else 99.5
        at._move_stop_to_breakeven(dict(position, sl_px=tighter), signal, {})
    assert [request.args[-1] for request in amend.call_args_list] == [fill, tighter]


@pytest.mark.parametrize("side,original,better", [("LONG", 99., 100.3), ("SHORT", 101., 99.7)])
def test_cached_entry_does_not_hide_a_stale_exchange_trigger(side, original, better):
    position = dict(id=7, direction=side, inst_id="TEST-X", sl_algo_id="algo", entry_px=100., sl_px=100.)
    signal = dict(entry_price=100.)
    with (patch.object(at.okx, "get_xperp_spec", return_value={"tickSz": .01}),
          patch.object(at.okx, "get_live_protection_sl", side_effect=[(False, "timeout"), (True, original), (True, better)]),
          patch.object(at.okx, "amend_protection_sl", return_value=(True, {})) as amend,
          patch.object(at, "at_update_position_sl") as write):
        at._move_stop_to_breakeven(position, signal, {})
        amend.assert_not_called()
        at._move_stop_to_breakeven(position, signal, {})
        write.assert_not_called()
        assert at._move_stop_to_breakeven(position, signal, {}) == better
    amend.assert_called_once_with({}, "TEST-X", "algo", 100.)
    write.assert_called_once_with(7, better)
