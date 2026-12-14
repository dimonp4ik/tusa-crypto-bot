import sqlite3
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src import db
from src.result_summary import format_filter_result, format_results_message


def _insert(path: str, status: str, realized_r: float, opened_at: float,
            size_mult: float = 1.0):
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            """INSERT INTO signals
               (symbol,direction,entry_price,tp1,tp2,sl,opened_at,status,
                closed_at,realized_r,size_mult)
               VALUES ('TESTUSDT','LONG',100,101,102,99,?,?,?,?,?)""",
            (opened_at, status, opened_at + 60, realized_r, size_mult),
        )
        connection.commit()
    finally:
        connection.close()


def test_stats_explain_gross_outcomes_and_client_deposit_model():
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "stats.db")
        with patch.object(db, "DB_PATH", path):
            db.init_db()
            now = time.time()
            _insert(path, "TP2_HIT", 2.0, now - 300, size_mult=.5)
            _insert(path, "SL_HIT", -1.0, now - 200, size_mult=2.0)
            _insert(path, "EXPIRED", 0.0, now - 100)
            stats = db.get_stats(days=1, margin_pct=3, leverage=10)

    assert stats["closed"] == 3
    assert (stats["wins"], stats["losses"], stats["flat"]) == (1, 1, 1)
    assert stats["win_rate"] == 33.3
    # User results ignore legacy strategy sizing: each client uses one setting.
    assert stats["unit_total_r"] == 1.0
    # +0.6%, then -0.3%, then flat, compounded.
    assert stats["account_return_pct"] == 0.298
    assert stats["account_max_drawdown_pct"] == 0.3
    assert stats["account_model_n"] == 3
    assert stats["max_loss_streak"] == 1


def test_result_message_names_denominators_and_excludes_open_trades():
    base = {
        "since": time.time() - 86400,
        "total": 4, "closed": 3, "open": 1, "tp1_partial_open": 0,
        "wins": 2, "losses": 1, "flat": 0, "win_rate": 66.7,
        "tp1_hit": 2, "tp1_rate": 50.0,
        "unit_total_r": 2.0, "unit_r_per_trade": .667,
        "account_return_pct": .61, "account_max_drawdown_pct": .3,
        "account_model_n": 3, "account_model_missing": 0,
        "max_loss_streak": 1,
    }
    text = format_results_message(
        base, base, base, ZoneInfo("Europe/Riga"), 3, 10, configured=True)
    assert "66.7%* из 3 закрытых" in text
    assert "TP1 достигнут: 2/4" in text
    assert "Открытые сделки не входят" in text
    assert "3% маржи на сделку" in text
    assert "макс. просадка 0.30%" in text


def test_family_results_count_each_linked_signal_once_and_require_measured_r(tmp_path, monkeypatch):
    path = str(tmp_path / "signals.db")
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr(db, "LIVE_HIST_EPOCH_TS", 0)
    db.init_db()
    now = time.time()
    for status, rr, stamp in [
        ("TP2_HIT", 2.0, now - 240),
        ("TP2_HIT", None, now - 180),
        ("SL_HIT", -1.0, now - 120),
        ("OPEN", None, now - 100),
        ("SL_HIT", -1.0, now + 60),
    ]:
        _insert(path, status, rr, stamp)
    with sqlite3.connect(path) as connection:
        for signal_id, family in [
            (1, "breakout"), (1, "breakout"), (2, "trend_pullback"),
            (3, "breakout"), (3, "range_reversion"), (4, "range_reversion"),
            (5, "range_reversion"),
        ]:
            context = db.context_json({"family": family})
            connection.execute(
                "INSERT INTO setup_log (ts,symbol,direction,source,signal_id,decision_context_json) "
                "VALUES (?, 'TESTUSDT', 'LONG', 'venue_shadow_profit_first_2r', ?, ?)",
                (now - 100, signal_id, context),
            )
    results = db.get_profit_first_family_results(now - 86400, now=now)
    assert len(results["breakout"]) == 1
    assert results["breakout"][0][1] > 0
    assert results["trend_pullback"] == [("TP2_HIT", None)]
    assert results["trend_pullback_long"] == results["trend_pullback"]
    assert results["trend_pullback_short"] == []
    assert results["unknown"][0][0] == "SL_HIT"
    assert results["range_reversion"] == []
    assert "без оценки 1" in format_filter_result("Откат", "LIVE", results["trend_pullback"])
    assert "стопы 1" in format_filter_result("?", "—", results["unknown"])


def test_long_pullback_btc_audit_uses_only_consistent_entry_evidence(tmp_path, monkeypatch):
    path = str(tmp_path / "signals.db")
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr(db, "LIVE_HIST_EPOCH_TS", 0)
    db.init_db()
    now = time.time()
    for status, realized in [("SL_HIT", -1), ("TP2_HIT", 2), ("EXPIRED", 0), ("SL_HIT", -1)]:
        _insert(path, status, realized, now - 120)
    with sqlite3.connect(path) as connection:
        for signal_id, regime, gap in [
            (1, "bear", -1.0), (1, "bear", -1.1),
            (2, "bear_rally", -1.5), (3, "bear", None),
            (4, "bear", -1.2), (4, "bear", -.9),
        ]:
            context = db.context_json({
                "family": "trend_pullback", "btc_regime": regime, "btc_fast_slow_atr": gap,
            })
            connection.execute(
                "INSERT INTO setup_log (ts,symbol,direction,source,signal_id,decision_context_json) "
                "VALUES (?, 'TESTUSDT', 'LONG', 'venue_shadow_profit_first_2r', ?, ?)",
                (now - 120, signal_id, context),
            )

    results = db.get_profit_first_family_results(now - 86400, now=now)
    assert results["btc_pullback_skipped"] == [results["trend_pullback"][0]]
    assert results["btc_pullback_skipped"][0][1] < -1
    assert results["btc_pullback_kept"] == [results["trend_pullback"][1]]
    assert results["btc_pullback_kept"][0][1] > 0
    assert results["btc_pullback_unknown"] == results["trend_pullback"][2:]


def test_range_reversion_short_has_its_own_paper_result(tmp_path, monkeypatch):
    import main

    path = str(tmp_path / "signals.db")
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr(db, "LIVE_HIST_EPOCH_TS", 0)
    monkeypatch.setattr(main, "DEPLOYMENT_MODE", "live")
    monkeypatch.setattr(main, "AUTOTRADE_ENABLED", True)
    monkeypatch.setattr(main, "CRYPTO_RANGE_REVERSION_AUTOTRADE_ENABLED", False)
    db.init_db()
    now = time.time()
    _insert(path, "SL_HIT", -1, now - 120)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE signals SET direction='SHORT', sl=101 WHERE id=1")
        connection.execute(
            "INSERT INTO setup_log (ts,symbol,direction,source,signal_id,decision_context_json) "
            "VALUES (?, 'TESTUSDT', 'SHORT', 'venue_shadow_profit_first_2r', 1, ?)",
            (now - 100, db.context_json({'family': 'range_reversion'})),
        )

    report = main._crypto_filter_results()
    assert "Возврат в диапазон LONG · PAPER · закрыто 0" in report
    assert "Возврат в диапазон SHORT · PAPER · закрыто 1 · стопы 1" in report
    assert "Откат по тренду LONG · LIVE/PAPER · закрыто 0" in report


def test_breakout_long_report_separates_historical_order_eligibility(tmp_path, monkeypatch):
    import main

    path = str(tmp_path / "signals.db")
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr(db, "LIVE_HIST_EPOCH_TS", 0)
    monkeypatch.setattr(main, "DEPLOYMENT_MODE", "live")
    monkeypatch.setattr(main, "AUTOTRADE_ENABLED", True)
    db.init_db()
    now = time.time()
    _insert(path, "SL_HIT", -1, now - 120)
    _insert(path, "TP2_HIT", 2, now - 120)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE signals SET autotrade_eligible=0 WHERE id=2")
        connection.executemany(
            "INSERT INTO setup_log (ts,symbol,direction,source,signal_id,decision_context_json) "
            "VALUES (?, 'TESTUSDT', 'LONG', 'venue_shadow_profit_first_2r', ?, ?)",
            [(now - 100, signal_id, db.context_json({"family": "breakout"})) for signal_id in (1, 2, 2)],
        )

    report = main._crypto_filter_results()
    assert "Пробой LONG · все сигналы · закрыто 2 · стопы 1" in report
    assert "Пробой LONG · был допуск к ордеру · закрыто 1 · стопы 1" in report
    assert "Пробой LONG · только PAPER · закрыто 1 · стопы 0" in report


def test_short_breakout_phase_comparison_deduplicates_and_excludes_conflicting_context(tmp_path, monkeypatch):
    path = str(tmp_path / "signals.db")
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr(db, "LIVE_HIST_EPOCH_TS", 0)
    db.init_db()
    now = time.time()
    for status, realized in [("SL_HIT", -1), ("TP2_HIT", 2), ("EXPIRED", 0), ("SL_HIT", -1), ("TP2_HIT", 2)]:
        _insert(path, status, realized, now - 120)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE signals SET direction='SHORT', sl=101 WHERE id <= 4")
        for signal_id, phase in [(1, 'bear_rally'), (1, 'bear_rally'), (2, 'bear'),
                                 (3, 'missing'), (4, 'bear_rally'), (4, 'bull'), (5, 'bear_rally')]:
            context = db.context_json({'family': 'breakout', 'btc_regime': phase})
            connection.execute(
                "INSERT INTO setup_log (ts,symbol,direction,source,signal_id,decision_context_json) "
                "VALUES (?, 'TESTUSDT', ?, 'venue_shadow_profit_first_2r', ?, ?)",
                (now - 120, 'SHORT' if signal_id <= 4 else 'LONG', signal_id, context),
            )

    results = db.get_profit_first_family_results(now - 86400, now=now)
    assert len(results['breakout']) == 5
    assert results['breakout_short'] == results['breakout'][:4]
    assert results['breakout_long'] == results['breakout'][4:]
    assert results['breakout_short_btc_rebound'] == [results['breakout'][0]]
    assert results['breakout_short_other_regime'] == [results['breakout'][1]]
    assert results['breakout_short_unknown_regime'] == results['breakout'][2:4]
    assert results['breakout_short_btc_rebound'][0][1] < -1
    assert results['breakout_short_other_regime'][0][1] > 0


def test_short_breakout_rebound_size_requires_consistent_numeric_evidence(tmp_path, monkeypatch):
    path = str(tmp_path / "signals.db")
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr(db, "LIVE_HIST_EPOCH_TS", 0)
    db.init_db()
    now = time.time()
    for rr in (-1, 2, 0, -1, 2):
        _insert(path, "SL_HIT" if rr < 0 else "TP2_HIT", rr, now - 120)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE signals SET direction='SHORT', sl=101")
        for signal_id, phase, move in [
            (1, "bear_rally", 1.), (1, "bear_rally", 2.), (2, "bear_rally", .99),
            (3, "bear_rally", None), (4, "bear_rally", 1.2), (4, "bear_rally", .8), (5, "bull", 1.5),
        ]:
            context = db.context_json(dict(family="breakout", btc_regime=phase, btc_return20_atr=move))
            connection.execute(
                "INSERT INTO setup_log (ts,symbol,direction,source,signal_id,decision_context_json) "
                "VALUES (?, 'TESTUSDT', 'SHORT', 'venue_shadow_profit_first_2r', ?, ?)",
                (now - 120, signal_id, context),
            )
    groups = db.get_profit_first_family_results(now - 86400, now=now)
    rebound = groups['breakout_short_btc_rebound']
    assert len(rebound) == 4
    assert groups['breakout_short_btc_strong_rebound'] == rebound[:1]
    assert groups['breakout_short_btc_small_rebound'] == rebound[1:2]
    assert groups['breakout_short_unknown_rebound_size'] == rebound[2:]
