from decimal import Decimal
import json
import os
import sqlite3
from unittest.mock import patch

os.environ["BOT_STARTUP_ENABLED"] = "0"

import main
from src import okx_closed_pnl as pnl
from src import db


NOW = 1_795_312_000_000
INSTRUMENT = "LINK-USD_UM_XPERP-310613"


def position(index, *, pnl_value, currency="USDC", kind="2", instrument=INSTRUMENT):
    return dict(instId=instrument, instType="FUTURES", type=kind, ccy=currency,
                cTime=str(NOW - 100_000 - index*200_000), uTime=str(NOW - 10_000 - index*200_000),
                mgnMode="isolated", posId="reused-id", posSide="net", direction="long",
                openMaxPos="2", closeTotalPos="2", realizedPnl=pnl_value)


def trade(number, instrument, timestamp, *, kind, size, order, client=""):
    return dict(instType="FUTURES", instId=instrument, posSide="net", billId=str(number),
                fillTime=str(timestamp), subType=kind, fillSz=size, ordId=order, clOrdId=client,
                side="buy" if kind=="3" else "sell")


def lifecycle(row, client, high):
    instrument, opened, closed = row["instId"], int(row["cTime"]), int(row["uTime"])
    order = str(high)
    return [trade(high+3, instrument, closed, kind="5", size="1.5", order=order+"sl"),
            trade(high+2, instrument, closed-2000, kind="5", size="0.5", order=order+"tp"),
            trade(high+1, instrument, opened+1, kind="3", size="1", order=order, client=client),
            trade(high, instrument, opened, kind="3", size="1", order=order, client=client)]


def test_repeated_position_id_and_multiple_closes_are_not_counted_twice():
    ours = position(0, pnl_value="-0.755")
    peer = position(1, pnl_value="2.0001", currency="USD")
    partial = position(2, pnl_value="3000", kind="1")

    def read(path, params):
        assert params["instType"] == "FUTURES"
        return True, [ours, peer, partial] if path == pnl._HISTORY else lifecycle(ours, "local", 101)

    report = pnl.reconcile(read, {"local": (INSTRUMENT, "LONG")}, now_ms=NOW)
    assert report["account"] == {"USDC": Decimal("-0.755"), "USD": Decimal("2.0001")}
    assert report["bot"] == {"USDC": Decimal("-0.755")}
    assert report["positions"] == 2 and report["matched"] == 1 and report["partial"] == 1
    assert "-0.7550 USDC" in pnl.format_closed_pnl(report)


def test_full_adl_does_not_hide_report_and_partial_adl_does_not_count_as_closed():
    full = position(0, pnl_value="-1.25", kind="6")
    open_adl = position(1, pnl_value="100", kind="5")
    normal = position(2, pnl_value="0.50")
    fills = lifecycle(full, "local-adl", 200) + lifecycle(normal, "local-normal", 100)
    fills[0]["subType"] = "125"
    registered = {"local-adl": (INSTRUMENT, "LONG"), "local-normal": (INSTRUMENT, "LONG")}
    report = pnl.reconcile(lambda path, _: (True, [full, open_adl, normal] if path == pnl._HISTORY else fills),
                           registered, now_ms=NOW)
    assert report["account"] == report["bot"] == {"USDC": Decimal("-0.75")}
    assert report["positions"] == report["matched"] == 2
    assert report["partial"] == 1


def test_mixed_entry_identity_preserves_account_only():
    row = position(0, pnl_value="0.90")
    fills = lifecycle(row, "local", 101)
    fills[-1]["clOrdId"] = "external"
    report = pnl.reconcile(lambda p, _: (True, [row] if p == pnl._HISTORY else fills),
                           {"local": (INSTRUMENT, "LONG")}, now_ms=NOW)
    assert report["account"] == {"USDC": Decimal("0.90")}
    assert not report["matched"] and not report["bot"]


def test_actual_filter_pnl_uses_only_exchange_confirmed_entry_orders():
    known = position(0, pnl_value="-1.25")
    legacy = position(1, pnl_value="0.80")
    peer = position(2, pnl_value="10")
    rows = [known, legacy, peer]
    fills = lifecycle(known, "known", 300) + lifecycle(legacy, "legacy", 200) + lifecycle(peer, "peer", 100)
    identities = {"known": (INSTRUMENT, "LONG", "trend_pullback", None, .8),
                  "legacy": (INSTRUMENT, "LONG", None)}
    report = pnl.reconcile(lambda path, _: (True, rows if path == pnl._HISTORY else fills),
                           identities, now_ms=NOW)
    assert report["account"] == {"USDC": Decimal("9.55")}
    assert report["bot"] == {"USDC": Decimal("-0.45")}
    assert report["by_filter"]["trend_pullback"]["net"] == {"USDC": Decimal("-1.25")}
    assert report["by_filter"][None]["count"] == 1
    assert report["by_filter"][None]["compared"] == 0
    assert report["by_filter"]["trend_pullback"]["model_wins_actual_losses"] == 1
    result = pnl.format_closed_pnl(report)
    assert "Откат по тренду · -1.2500 USDC · позиций 1" in result
    assert "Фильтр не определён · +0.8000 USDC · позиций 1" in result
    assert "в плюс 1/1" in result
    assert "Сверка с моделью · сделок 1 · в плюс по модели 1, на OKX 0" in result


def test_breakout_report_separates_verified_long_and_short_on_the_shared_account():
    long = position(0, pnl_value="-1.10")
    short = dict(position(1, pnl_value="2.30"), direction="short")
    other = position(2, pnl_value="20")
    shorts = lifecycle(short, "short", 200)
    for fill in shorts:
        opening = fill["subType"] == "3"
        fill.update(subType="4" if opening else "6", side="sell" if opening else "buy")
    fills = lifecycle(long, "long", 300) + shorts + lifecycle(other, "external", 100)
    registered = {"long": (INSTRUMENT, "LONG", "breakout"), "short": (INSTRUMENT, "SHORT", "breakout")}
    report = pnl.reconcile(lambda path, _: (True, [long, short, other] if path == pnl._HISTORY else fills),
                           registered, now_ms=NOW)
    assert report["account"] == {"USDC": Decimal("21.20")}
    assert report["bot"] == {"USDC": Decimal("1.20")}
    by_side = report["by_filter"]["breakout"]["by_side"]
    assert by_side["LONG"] == dict(count=1, wins=0, net={"USDC": Decimal("-1.10")})
    assert by_side["SHORT"] == dict(count=1, wins=1, net={"USDC": Decimal("2.30")})
    result = pnl.format_closed_pnl(report)
    assert "LONG · -1.1000 USDC · в плюс 0/1" in result
    assert "SHORT · +2.3000 USDC · в плюс 1/1" in result


def test_entry_identity_uses_this_users_submitted_orders_and_consensus_family(tmp_path, monkeypatch):
    path = str(tmp_path / "pnl.db")
    monkeypatch.setattr(db, "DB_PATH", path)
    db.init_db()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO signals (symbol,direction,entry_price,tp1,tp2,sl,opened_at,status,closed_at,realized_r) "
            "VALUES ('LINKUSDT','LONG',100,102,102,99,100,'TP2_HIT',200,1)"
        )
        connection.executemany(
            "INSERT INTO autotrade_positions (signal_id, user_id, inst_id, direction, sz, opened_at, "
            "client_order_id, entry_submit_started_at) VALUES (?, ?, ?, 'LONG', 1, 100, ?, ?)",
            [(1, 20, INSTRUMENT, "local", 101), (2, 20, INSTRUMENT, "conflict", 101),
             (1, 21, INSTRUMENT, "peer", 101), (1, 20, INSTRUMENT, "unsent", 0)],
        )
        for signal_id, family in [(1, "breakout"), (2, "range_reversion"), (2, "breakout")]:
            connection.execute(
                "INSERT INTO setup_log (ts,symbol,direction,source,signal_id,decision_context_json) "
                "VALUES (100, 'LINKUSDT', 'LONG', 'venue_shadow_profit_first_2r', ?, ?)",
                (signal_id, db.context_json({"family": family})),
            )
    assert db.at_entry_order_identities(20) == {
        "local": (INSTRUMENT, "LONG", "breakout"), "conflict": (INSTRUMENT, "LONG", None),
    }
    compared = db.at_entry_order_identities(20, include_model=True)
    assert compared["local"][-1] > 0 and compared["conflict"][-1] is None
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE signals SET realized_r = NULL")
    assert db.at_entry_order_identities(20, include_model=True)["local"][-1] is None


def test_real_result_for_minimum_tp1_uses_only_owned_positions_marked_while_open():
    rows = [position(i, pnl_value=value) for i, value in enumerate(("-0.20", "2.20", "3.20", "4.20"))]
    fills = [f for i, row in enumerate(rows) for f in lifecycle(row, f"entry{i}", 400 - i * 100)]
    stamps = [(int(r["cTime"]) + 5000) / 1000 for r in rows]
    registered = {
        "entry0": (INSTRUMENT, "LONG", "breakout", stamps[0]),
        "entry1": (INSTRUMENT, "LONG", "breakout", int(rows[1]["cTime"]) / 1000 - 1),
        "entry2": (INSTRUMENT, "LONG", "breakout", int(rows[2]["uTime"]) / 1000 + 1),
    }
    report = pnl.reconcile(lambda path, _: (True, rows if path == pnl._HISTORY else fills),
                           registered, now_ms=NOW)
    assert report["matched"] == 3
    assert report["bot"] == {"USDC": Decimal("5.20")}
    assert report["tp1_below_minimum"] == dict(count=1, losses=1, net={"USDC": Decimal("-0.20")})
    assert "объём ниже минимума OKX* — -0.2000 USDC" in pnl.format_closed_pnl(report)


def test_real_tp1_counts_separate_fills_zero_and_unverified_receipts():
    rows = [position(i, pnl_value=value) for i, value in enumerate(('1.25', '-.65', '2.10', '7.00'))]
    fills = [f for i, row in enumerate(rows) for f in lifecycle(row, f'entry{i}', 400-i*100)]

    def receipt(i, quantity, **extra):
        return json.dumps(dict(contracts=2, tp1_contracts=quantity, last_exit_ms=int(rows[i]['uTime']), **extra))

    identities = {f'entry{i}': (INSTRUMENT, 'LONG', 'breakout', None, None, proof)
                  for i, proof in enumerate(((True, 1, receipt(0, .5, tp1_net_usdc=.31)),
                                             (True, 1, receipt(1, 0)),
                                             (True, .5, receipt(2, 1))))}

    report = pnl.reconcile(lambda path,_: (True, rows if path == pnl._HISTORY else fills),
                           identities, now_ms=NOW)
    assert report['matched'] == 3
    execution = report['tp1_execution']
    assert (execution['placed'], execution['checked'], execution['filled']) == (3, 2, 1)
    assert execution['fraction_sum'] == Decimal('.25')
    assert execution['filled_position_net'] == {'USDC': Decimal('1.25')}
    assert execution['filled_position_losses'] == 0
    text = pnl.format_closed_pnl(report)
    assert 'выставлено для 3 позиций · сверено 2 · часть закрылась в 1 · без исполнения 1' in text
    assert '25.0%' in text and '+0.3100 USDC' in text
    assert 'Итог этих позиций целиком — *+1.2500 USDC* · в минус 0/1' in text


def test_tp1_evidence_is_persisted_at_activation_and_legacy_rows_are_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "pnl.db"))
    db.init_db()
    signal = db.log_signal(dict(symbol="LINKUSDT", direction="LONG", current_price=100.), 101., 102., 99.)
    db.update_signal_status(signal, "TP1_PARTIAL", exit_price=101.)
    observed = db.get_signal_by_id(signal)["tp1_hit_at"]
    intent = db.at_create_entry_intent(signal, 20, INSTRUMENT, "LONG", 2., 100., 3., 99., "documented")
    assert db.at_mark_entry_submitting(intent)
    assert db.at_activate_entry_intent(intent, 2., 100., 3., "oco", 99., tp1_skipped_minimum=True)

    with db._conn() as connection:
        connection.execute(
            """INSERT INTO autotrade_positions
               (signal_id, user_id, inst_id, direction, sz, opened_at, client_order_id, entry_submit_started_at)
               VALUES (?, 20, ?, 'LONG', 1, 100, 'legacy', 101)""", (signal, INSTRUMENT))
    assert db.at_entry_order_identities(20, include_tp1=True) == {
        "documented": (INSTRUMENT, "LONG", None, observed),
        "legacy": (INSTRUMENT, "LONG", None, None),
    }


def test_pagination_reads_older_rows_and_rejects_a_nonadvancing_cursor():
    one = position(0, pnl_value="1")
    two = position(1, pnl_value="2")
    calls = []

    def read(path, params):
        calls.append(params.get("after"))
        return True, {None: [one], one["uTime"]: [two], two["uTime"]: []}[calls[-1]]

    with patch.object(pnl, "_PAGE", 1):
        report = pnl.reconcile(read, {}, now_ms=NOW)
        assert report["account"] == {"USDC": Decimal("3")}
        assert calls == [None, one["uTime"], two["uTime"]]
        assert pnl.reconcile(lambda *_: (True, [one]), {}, now_ms=NOW) is None


def test_missing_exchange_fills_keep_signed_account_data_but_no_bot_value():
    row = position(0, pnl_value="-3")
    report = pnl.reconcile(lambda p, _: (True, [row]) if p==pnl._HISTORY else (False, "network"),
                           {"local": (INSTRUMENT, "LONG")}, now_ms=NOW)
    assert report["account"] == {"USDC": Decimal("-3")}
    assert not report["attribution_available"]
    assert "пока не подтверждён" in pnl.format_closed_pnl(report)


def test_short_liquidation_and_fills_pagination_keep_the_actual_loss():
    row = dict(position(0, pnl_value="-2.41", kind="3"), direction="short")
    opened, closed = int(row["cTime"]), int(row["uTime"])
    fill_one = dict(trade(42, INSTRUMENT, opened, kind="4", size="2",
                          order="short", client="local"), side="sell")
    fill_two = dict(trade(43, INSTRUMENT, closed, kind="105", size="2",
                          order="liquidation"), side="buy")
    fill_calls = []

    def read(path, params):
        if path == pnl._HISTORY:
            return True, [row] if not params.get("after") else []
        fill_calls.append(params.get("after"))
        return True, {None: [fill_two], "43": [fill_one], "42": []}[fill_calls[-1]]

    with patch.object(pnl, "_PAGE", 1):
        report = pnl.reconcile(read, {"local": (INSTRUMENT, "SHORT")}, now_ms=NOW)
    assert fill_calls == [None, "43", "42"]
    assert report["matched"] == 1 and report["bot"] == {"USDC": Decimal("-2.41")}


def test_real_results_button_and_worker_are_private():
    user = dict(allowed=True, api_key_enc="encrypted-place-holder")
    with patch.object(main, "at_get", return_value=user), \
         patch.object(main, "_paper_results_text", return_value="paper"), \
         patch.object(main, "_at_reply_kb") as keyboard, \
         patch.object(main, "_reply") as reply, \
         patch.object(main, "_answer_callback") as ack, \
         patch.object(pnl, "start_user_report", return_value=True) as start:
        main._send_paper_results(-20, 20)
        reply.assert_called_once_with(-20, "paper")
        keyboard.assert_not_called()
        main._at_handle_callback("cb", -20, 20, "at_closed_results")
        start.assert_not_called()
        main._send_paper_results(20, 20)
        assert keyboard.call_args.args[2][0][0]["callback_data"] == "at_closed_results"
        assert main._at_handle_callback("cb", 20, 20, "at_closed_results")
        assert start.call_args.args[:2] == (20, user)
        ack.assert_called_with("cb", "Проверяю историю OKX.")
