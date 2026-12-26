import os
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

os.environ["BOT_STARTUP_ENABLED"] = "0"

import config
import main
from src import telegram_notifier as notifier


class ShadowDeploymentTests(unittest.TestCase):
    def test_execution_label_matches_real_order_configuration(self):
        with patch.object(main, "DEPLOYMENT_MODE", "live"), \
             patch.object(main, "AUTOTRADE_ENABLED", True):
            self.assertIn("LIVE", main._execution_state_text())
            self.assertIn("реальные ордера доступны",
                          main._execution_state_text())
        with patch.object(main, "DEPLOYMENT_MODE", "shadow"), \
             patch.object(main, "AUTOTRADE_ENABLED", False):
            self.assertIn("PAPER", main._execution_state_text())

    def test_status_exposes_deployed_build_and_entry_age_contract(self):
        with patch.dict(os.environ, {"RAILWAY_GIT_COMMIT_SHA": "1234567890abcdef"}), \
             patch.object(main, "_crypto_scan_status_text", return_value="scan ok"):
            body, code = main.status()
        self.assertEqual(code, 200)
        self.assertIn("Build: 12345678", body)
        self.assertIn("Max entry delay: 180s", body)
        self.assertIn(
            "Entry contract: forming 15m open model / current X-Perp market",
            body)
        self.assertIn(
            "Shared account cap: 12 positions / 90% margin / 2 writers", body)

    def test_scan_status_explains_every_candidate_stage(self):
        audit = {
            "ts": main.time.time(), "result": "qualified_but_not_published",
            "targets": 12, "fetched": 12, "raw_setups": 2,
            "publish_candidates": 2, "published": 0,
            "strategy": {
                "family_signals": 3, "silent_2r_candidates": 1,
                "results": {"candidate": 2, "no_setup": 10},
                "rejected": {"btc_regime": 1},
            },
            "portfolio_rejects": {"already_open": 1, "cooldown": 0},
            "publish_rejects": {"hour_cap": 2},
        }
        with patch.object(main, "get_bot_state",
                          return_value=main.json.dumps(audit)):
            body = main._crypto_scan_status_text()
        self.assertIn("семейных сетапов 3", body)
        self.assertIn("production 2", body)
        self.assertIn("research 2R 1", body)
        self.assertIn('"btc_regime": 1', body)
        self.assertIn('"already_open": 1', body)
        self.assertIn('"hour_cap": 2', body)

    def test_scan_funnel_is_reported_once_and_excludes_other_payload_fields(self):
        audit = {
            "entry_bar": 1800, "result": "no_candidate_passed", "fetched": 12,
            "strategy": {"family_signals": 4, "rejected": {"model_quality_below_threshold": 4}},
            "published": 0, "other_payload": "must stay outside the log",
        }
        with patch.object(main, "set_bot_state") as save, self.assertLogs(main.log, level="INFO") as logs:
            main._persist_crypto_scan_audit(audit)
            main._persist_crypto_scan_audit(audit, "crypto_decision_audit")
        self.assertEqual(save.call_count, 2)
        self.assertEqual(len(logs.records), 1)
        message = logs.records[0].getMessage()
        details = main.json.loads(message.removeprefix("Crypto X-Perp scan funnel "))
        self.assertEqual(details["family_signals"], 4)
        self.assertEqual(details["strategy_rejects"], {"model_quality_below_threshold": 4})
        self.assertNotIn("other_payload", details)

    def test_scan_pause_explains_next_utc_day_without_promising_a_trade(self):
        current = datetime(2026, 11, 21, 21, tzinfo=timezone.utc).timestamp()
        audit = main.json.dumps(dict(ts=current, result="daily_loss_pause", loss_pause_streak=3))
        with patch.object(main, "get_bot_state", return_value=audit):
            with patch.object(main.time, "time", return_value=current + 60):
                self.assertIn("22.11 00:00 UTC", main._crypto_scan_status_text())
            with patch.object(main.time, "time", return_value=current + 3 * 3600):
                self.assertIn("следующем скане", main._crypto_scan_status_text())

    def test_stale_scheduler_cycle_keeps_last_real_decision_visible(self):
        now = main.time.time()
        current = {
            "ts": now, "result": "waiting_fresh_bar",
            "portfolio_rejects": {"stale_bar": 11},
        }
        decision = {
            "ts": now - 360, "result": "no_candidate_passed",
            "targets": 12, "fetched": 12, "raw_setups": 0,
            "publish_candidates": 0, "published": 0,
            "strategy": {
                "family_signals": 3, "silent_2r_candidates": 0,
                "results": {"no_setup": 12},
                "rejected": {"route_gate": 3},
            },
            "portfolio_rejects": {}, "publish_rejects": {},
        }

        def state(key):
            value = current if key == "crypto_scan_audit" else decision
            return main.json.dumps(value)

        with patch.object(main, "get_bot_state", side_effect=state):
            body = main._crypto_scan_status_text()
        self.assertIn("ожидание свежей 15m свечи", body)
        self.assertIn("старых баров 11", body)
        self.assertIn("Последнее решение: 6 мин назад", body)
        self.assertIn("семейных сетапов 3", body)
        self.assertIn('"route_gate": 3', body)

    def test_scan_universe_contains_only_frozen_profit_first_symbols(self):
        with patch.object(main, "ROBUST_SYMBOLS", {"BTCUSDT"}), \
             patch.object(main, "FIVE_MINUTE_OI_SHADOW_SYMBOLS", {"ONDOUSDT"}), \
             patch.object(main, "DEPLOYMENT_MODE", "shadow"):
            self.assertEqual(
                main._venue_scan_universe({"BTC", "ONDO"}),
                ["BTCUSDT"])
        with patch.object(main, "ROBUST_SYMBOLS", {"BTCUSDT"}), \
             patch.object(main, "FIVE_MINUTE_OI_SHADOW_SYMBOLS", {"ONDOUSDT"}), \
             patch.object(main, "DEPLOYMENT_MODE", "live"):
            self.assertEqual(
                main._venue_scan_universe({"BTC", "ONDO"}), ["BTCUSDT"])

    def test_real_orders_fail_closed(self):
        self.assertEqual(config.DEPLOYMENT_MODE, "shadow")
        self.assertFalse(config.AUTOTRADE_ENABLED)
        # The legacy strategy is not a flag any more - it was deleted on
        # 2026-09-16, so there is nothing left to switch back on.
        self.assertFalse(hasattr(config, "LEGACY_STRATEGY_ENABLED"))
        self.assertEqual(config.REGIME_FILTER_MODE, "paper")

    def test_scan_dispatches_only_frozen_router(self):
        calls = []
        with patch.object(main, "_check_open_signals",
                          side_effect=lambda: calls.append("reconcile")), \
             patch.object(main, "_run_venue_strategy_scan",
                          side_effect=lambda: calls.append("scan")) as scan:
            main.run_scan()
        scan.assert_called_once_with()
        self.assertEqual(calls, ["reconcile", "scan"])

    def test_scan_fails_closed_when_book_cannot_be_reconciled(self):
        with patch.object(main, "_check_open_signals",
                          side_effect=RuntimeError("feed unavailable")), \
             patch.object(main, "_run_venue_strategy_scan") as scan:
            self.assertIsNone(main.run_scan())
        scan.assert_not_called()

    def test_completed_early_scan_suppresses_only_same_bar_retry(self):
        stamp = 1800
        with patch.object(main.time, "time", return_value=stamp + 60), \
             patch.object(main, "get_bot_state", return_value=str(stamp)) as state, \
             patch.object(main, "_check_open_signals") as reconcile, \
             patch.object(main, "_run_venue_strategy_scan") as scan:
            main.run_scan()
            reconcile.assert_not_called()
            scan.assert_not_called()
            state.return_value = str(stamp - 900)
            main.run_scan()
            scan.assert_called_once_with()

    def test_telegram_paper_signal_is_explicit_and_untradeable(self):
        analysis = {
            "symbol": "BTCUSDT", "direction": "LONG", "decision": "LONG",
            "current_price": 100.0, "atr": 1.0, "fixed_stop_atr": 2.0,
            "fixed_target_r": 0.5, "signals": ["Venue module frozen_test"],
            "_shadow_only": True,
        }
        sent = []
        with patch.object(notifier, "_send_message", side_effect=lambda text: sent.append(text) or True),              patch("src.db.log_signal", return_value=42):
            self.assertTrue(notifier.send_signal(analysis))
        self.assertEqual(analysis["_signal_id"], 42)
        self.assertIn("ОРДЕР НЕ ОТКРЫТ", sent[0])
        self.assertNotIn("Плечо", sent[0])

    def test_telegram_barbell_signal_shows_both_market_exit_levels(self):
        analysis = {
            "symbol": "BTCUSDT", "direction": "SHORT", "decision": "SHORT",
            "current_price": 100.0, "atr": 1.0, "fixed_stop_atr": 2.0,
            "fixed_target_r": .25, "fixed_runner_target_r": 4.0,
            "strategy_tp1_close_frac": .70,
            "signals": ["Venue module shadow_5m_oi_trend_pullback"],
            "_shadow_only": True,
        }
        sent = []
        with patch.object(notifier, "_send_message",
                          side_effect=lambda text: sent.append(text) or True), \
             patch("src.db.log_signal", return_value=43):
            self.assertTrue(notifier.send_signal(analysis))
        self.assertIn("TP1, закрыть 70%", sent[0])
        self.assertIn("TP2, остаток 30%", sent[0])
        self.assertIn("`4.00R`", sent[0])

    def test_autotrading_button_is_dm_only(self):
        dm_labels = str(main._USER_KB) + str(main._ADMIN_KB)
        group_labels = str(main._GROUP_KB) + str(main._GROUP_ADMIN_KB)
        self.assertIn("Автотрейдинг", dm_labels)
        self.assertNotIn("Автотрейдинг", group_labels)
        labels = dm_labels + str(main._KB_PEOPLE)
        self.assertIn("Открытые сделки", labels)
        self.assertIn("Результаты", labels)

    def test_every_button_has_a_handler(self):
        """A button with no branch does nothing when pressed."""
        import re
        from pathlib import Path
        src = Path("main.py").read_text(encoding="utf-8")
        buttons = sorted(set(re.findall(r'"callback_data":\s*"([^"{]+)"', src)))
        self.assertTrue(buttons)
        for cb in buttons:
            handled = (re.search(r'==\s*"%s"' % re.escape(cb), src)
                       or re.search(r'data in \([^)]*"%s"' % re.escape(cb), src)
                       or any(re.search(r'startswith\(\s*\(?"%s' % re.escape(cb[:k]), src)
                              for k in range(4, len(cb) + 1)))
            self.assertTrue(handled, "no handler for button %s" % cb)

    def test_publish_path_never_opens_real_positions(self):
        """No autotrader call may reappear in the scan without a deliberate change."""
        import inspect
        src = inspect.getsource(main._run_venue_strategy_scan)
        code = chr(10).join(ln.split("#", 1)[0] for ln in src.splitlines())
        self.assertNotIn("open_positions_for_signal", code)

    def test_experimental_venue_analysis_is_always_shadow_only(self):
        setup = {
            "direction": "SHORT", "entry": 100.0, "atr": 2.0,
            "target_r": .25, "utc_session": "18_23",
            "btc_regime": "bull_pullback", "eff_ratio": .2,
            "signal_bar_ts": 123.0,
            "module": "shadow_pullback_short_bull_pullback_evening",
            "_shadow_experiment": True,
        }
        with patch.object(main, "DEPLOYMENT_MODE", "live"):
            analysis = main._venue_analysis("AAVEUSDT", setup)
        self.assertTrue(analysis["_shadow_only"])
        self.assertEqual(analysis["source"], "venue_shadow_experiment")

    def test_shadow_scan_uses_frozen_material_profit_first_router(self):
        import inspect
        src = inspect.getsource(main._run_venue_strategy_scan)
        self.assertIn("rows = profit_first_material_shadow_setups", src)
        self.assertNotIn("rows = venue_setups", src)

    def test_scan_fetch_limits_follow_router_history_contract(self):
        import inspect
        src = inspect.getsource(main._run_venue_strategy_scan)
        self.assertIn("REQUIRED_BTC_HISTORY_BARS", src)
        self.assertIn("REQUIRED_SYMBOL_HISTORY_BARS", src)
        self.assertNotIn('limit=400 if symbol == "BTCUSDT" else 120', src)

    def test_profit_first_material_analysis_persists_frozen_barbell(self):
        setup = {
            "direction": "SHORT", "entry": 100.0, "atr": .75,
            "target_r": .5, "runner_target_r": 2.0,
            "tp1_close_fraction": .05, "first_target_move_pct": .75,
            "hold_bars": 48, "model_quality": .42,
            "utc_session": "18_23", "btc_regime": "bear",
            "eff_ratio": .2, "signal_bar_ts": 900.0,
            "module": "profit_first_material_2r",
            "_shadow_experiment": True,
            "_profit_first_material_shadow": True,
        }
        with patch.object(main, "DEPLOYMENT_MODE", "live"):
            analysis = main._venue_analysis("AAVEUSDT", setup)
        self.assertFalse(analysis["_shadow_only"])
        self.assertTrue(analysis["_profit_first_material_shadow"])
        self.assertEqual(analysis["source"], "venue_shadow_profit_first_2r")
        self.assertEqual(analysis["fixed_target_r"], .5)
        self.assertEqual(analysis["fixed_runner_target_r"], 2.0)
        self.assertEqual(analysis["strategy_tp1_close_frac"], .05)
        self.assertEqual(analysis["strategy_tp1_volume_threshold"], 1.5)
        self.assertEqual(analysis["strategy_tp1_extra_close_frac"], .75)
        self.assertFalse(any("volume bank" in tag.lower()
                             for tag in analysis["signals"]))
        self.assertEqual(analysis["strategy_runner_mode"], "fixed_be")
        self.assertEqual(analysis["strategy_bar_seconds"], 900)
        self.assertEqual(analysis["strategy_entry_bar_ts"], 1800.0)
        self.assertFalse(analysis["strategy_stop_on_close"])
        self.assertEqual(analysis["strategy_max_bars"], 48)

    def test_live_profit_first_candidate_reaches_autotrader_after_persistence(self):
        analysis = {
            "symbol": "AAVEUSDT", "direction": "SHORT",
            "source": "venue_shadow_profit_first_2r", "_shadow_only": False,
            "_relative_hour_shadow": -.01,
        }
        persisted = {"id": 81, "symbol": "AAVEUSDT",
                     "direction": "SHORT", "autotrade_eligible": 1}

        def send(candidate):
            candidate["_signal_id"] = 81
            return True

        with patch.object(main, "send_signal", side_effect=send), \
             patch.object(main, "get_recent_signals", return_value=[]), \
             patch.object(main, "get_signal_by_id", return_value=persisted), \
             patch.object(main, "mark_setup_sent"), \
             patch.object(main, "link_setup_to_signal"), \
             patch.object(main, "_cache_signal"), \
             patch.object(main.autotrader, "open_positions_for_signal") as open_live:
            self.assertEqual(main._publish_venue_candidates([(analysis, 8)]), 1)

        open_live.assert_called_once_with(dict(persisted, _relative_hour_shadow=-.01))

    def test_shadow_profit_first_candidate_never_reaches_autotrader(self):
        analysis = {
            "symbol": "AAVEUSDT", "direction": "SHORT",
            "source": "venue_shadow_profit_first_2r", "_shadow_only": True,
        }

        def send(candidate):
            candidate["_signal_id"] = 82
            return True

        with patch.object(main, "send_signal", side_effect=send), \
             patch.object(main, "get_recent_signals", return_value=[]), \
             patch.object(main, "get_signal_by_id") as read_signal, \
             patch.object(main, "mark_setup_sent"), \
             patch.object(main, "link_setup_to_signal"), \
             patch.object(main, "_cache_signal"), \
             patch.object(main.autotrader, "open_positions_for_signal") as open_live:
            self.assertEqual(main._publish_venue_candidates([(analysis, 9)]), 1)

        read_signal.assert_not_called()
        open_live.assert_not_called()

    def test_five_minute_oi_analysis_is_permanently_shadow_only(self):
        setup = {
            "direction": "SHORT", "entry": 100.0, "atr": .5,
            "target_r": .5, "runner_target_r": 2.0,
            "tp1_close_fraction": .70, "first_target_move_pct": .5,
            "observed_atr_pct": .25, "utc_session": "18",
            "btc_regime": "oi_confirmed_trend", "eff_ratio": .2,
            "signal_bar_ts": 123.0, "oi_change_168h": .05,
            "module": "shadow_5m_oi_actual_move",
            "_shadow_experiment": True, "_five_minute_oi_shadow": True,
        }
        with patch.object(main, "DEPLOYMENT_MODE", "live"):
            analysis = main._venue_analysis("AAVEUSDT", setup)
        self.assertTrue(analysis["_shadow_only"])
        self.assertTrue(analysis["_five_minute_oi_shadow"])
        self.assertEqual(analysis["source"], "venue_shadow_5m_oi")
        self.assertEqual(analysis["fixed_target_r"], .5)
        self.assertEqual(analysis["fixed_runner_target_r"], 2.0)
        self.assertEqual(analysis["strategy_tp1_close_frac"], .70)
        self.assertEqual(analysis["strategy_runner_mode"], "fixed_be")
        self.assertEqual(analysis["strategy_bar_seconds"], 300)
        self.assertEqual(analysis["strategy_entry_bar_ts"], 423.0)
        self.assertFalse(analysis["strategy_stop_on_close"])
        self.assertEqual(analysis["strategy_max_bars"], 72)

    def test_hourly_hgb_analysis_is_permanently_shadow_only(self):
        setup = {
            "direction": "LONG", "entry": 100.0, "atr": .5,
            "target_r": 2.0, "first_target_move_pct": 2.0,
            "selected_target_pct": 2.0, "hold_bars": 12,
            "utc_session": "hour_12", "btc_regime": "hourly_hgb",
            "eff_ratio": .2, "signal_bar_ts": 3_600.0,
            "module": "shadow_okx_1h_hgb", "model_quality": .81,
            "families": ["trend", "breadth"],
            "route_policy": "short_plus_long_pullback_or_avax",
            "_shadow_experiment": True, "_hourly_hgb_shadow": True,
        }
        with patch.object(main, "DEPLOYMENT_MODE", "live"):
            analysis = main._venue_analysis("BTCUSDT", setup)
        self.assertTrue(analysis["_shadow_only"])
        self.assertTrue(analysis["_hourly_hgb_shadow"])
        self.assertEqual(analysis["source"], "venue_shadow_1h_hgb")
        self.assertEqual(analysis["entry_source"], "MARKET")
        self.assertEqual(analysis["fixed_target_r"], 2.0)
        self.assertEqual(analysis["strategy_bar_seconds"], 3600)
        self.assertEqual(analysis["strategy_entry_bar_ts"], 7_200.0)
        self.assertFalse(analysis["strategy_stop_on_close"])
        self.assertEqual(analysis["strategy_max_bars"], 12)
        self.assertEqual(
            analysis["route_policy"], "short_plus_long_pullback_or_avax")
        self.assertTrue(any("Fixed hourly bracket 2.0% / 12h" in tag
                            for tag in analysis["signals"]))

    def test_hourly_hgb_cascade_persists_two_percent_horizon(self):
        setup = {
            "direction": "SHORT", "entry": 100.0, "atr": .5,
            "target_r": 2.0, "first_target_move_pct": 2.0,
            "selected_target_pct": 2.0, "hold_bars": 48,
            "utc_session": "hour_12", "btc_regime": "hourly_hgb",
            "eff_ratio": .2, "signal_bar_ts": 3_600.0,
            "module": "shadow_okx_1h_hgb", "model_quality": .81,
            "families": ["trend"], "_shadow_experiment": True,
            "_hourly_hgb_shadow": True,
        }
        analysis = main._venue_analysis("ETHUSDT", setup)
        self.assertEqual(analysis["fixed_target_r"], 2.0)
        self.assertEqual(analysis["strategy_bar_seconds"], 3600)
        self.assertEqual(analysis["strategy_max_bars"], 48)
        self.assertTrue(any("Target cascade 2.0% / 48h" in tag
                            for tag in analysis["signals"]))

    def test_literal_material_shadow_persists_15m_geometry(self):
        setup = {
            "direction": "SHORT", "entry": 100.0, "atr": .5,
            "target_r": .5, "first_target_move_pct": .5, "hold_bars": 64,
            "utc_session": "00_05", "btc_regime": "bull_pullback",
            "eff_ratio": .2, "signal_bar_ts": 900.0,
            "module": "shadow_pullback_short_bull_pullback_asia_trend",
            "_shadow_experiment": True, "_literal_material_shadow": True,
        }
        with patch.object(main, "DEPLOYMENT_MODE", "live"):
            analysis = main._venue_analysis("BTCUSDT", setup)

        self.assertTrue(analysis["_shadow_only"])
        self.assertTrue(analysis["_literal_material_shadow"])
        self.assertEqual(analysis["source"], "venue_shadow_experiment")
        self.assertEqual(analysis["strategy_bar_seconds"], 900)
        self.assertEqual(analysis["strategy_entry_bar_ts"], 1800.0)
        self.assertFalse(analysis["strategy_stop_on_close"])
        self.assertEqual(analysis["strategy_max_bars"], 64)
        self.assertTrue(any("0.50% target / 1.00% stop" in tag
                            for tag in analysis["signals"]))

    def test_prequalified_2r_union_is_silent_and_has_exact_replay_contract(self):
        setup = {
            "direction": "LONG", "entry": 100.0, "atr": 2.0,
            "target_r": 2.0, "first_target_move_pct": 8.0,
            "hold_bars": 48, "utc_session": "06_11",
            "btc_regime": "bull", "eff_ratio": .4,
            "signal_bar_ts": 900.0,
            "module": "shadow_2r_breakout_long_bull_europe",
            "_shadow_experiment": True,
            "_prequalified_2r_shadow": True,
        }
        with patch.object(main, "DEPLOYMENT_MODE", "live"):
            analysis = main._venue_analysis("AAVEUSDT", setup)
        self.assertTrue(analysis["_shadow_only"])
        self.assertTrue(analysis["_prequalified_2r_shadow"])
        self.assertEqual(analysis["source"], "venue_shadow_2r_union")
        self.assertEqual(analysis["fixed_target_r"], 2.0)
        self.assertEqual(analysis["strategy_bar_seconds"], 900)
        self.assertEqual(analysis["strategy_entry_bar_ts"], 1800.0)
        self.assertFalse(analysis["strategy_stop_on_close"])
        self.assertEqual(analysis["strategy_max_bars"], 48)

        import inspect
        scan = inspect.getsource(main._run_venue_strategy_scan)
        self.assertIn("silent_rows = prequalified_2r_shadow_setups", scan)
        self.assertIn('mark_setup_blocked(setup_id, "research_shadow")', scan)

    def test_five_minute_fixed_runner_uses_5m_bars_and_next_bar_breakeven(self):
        start = 2_000_000_100.0
        frame = {
            "time": [start, start + 300],
            "open": [99.8, 99.6], "high": [99.9, 100.0],
            "low": [99.4, 99.0], "close": [99.6, 100.0],
            "confirmed": [True, False],
        }
        signal = {
            "id": 71, "symbol": "BTCUSDT", "direction": "SHORT",
            "entry_price": 100.0, "sl": 102.0, "tp1": 99.5, "tp2": 92.0,
            "atr": 1.0, "opened_at": start - 60, "tp1_hit_at": start + 30,
            "status": "TP1_PARTIAL", "strategy_tp1_close_frac": .70,
            "strategy_runner_mode": "fixed_be", "strategy_bar_seconds": 300,
            "strategy_entry_bar_ts": start,
            "runner_activation_bar_ts": start,
            "strategy_stop_on_close": 0, "strategy_max_bars": 72,
        }
        with patch.object(main, "get_open_signals", return_value=[signal]), \
             patch.object(main.time, "time", return_value=start + 360), \
             patch.object(main, "get_klines_xperp", return_value=frame) as candles, \
             patch.object(main, "update_signal_status") as update, \
             patch.object(main, "send_signal_update"), \
             patch.object(main.autotrader, "mirror_transition"):
            main._check_open_signals()
        self.assertEqual(candles.call_args.kwargs["interval"], "5m")
        self.assertEqual(update.call_args.args[1], "BREAKEVEN")
        self.assertAlmostEqual(update.call_args.kwargs["realized_r"], .175)

    def test_five_minute_stop_is_wick_touch_even_when_forming_close_recovers(self):
        start = 2_000_001_000.0
        frame = {
            "time": [start], "open": [100.0], "high": [100.5],
            "low": [97.8], "close": [100.0], "confirmed": [False],
        }
        signal = {
            "id": 72, "symbol": "BTCUSDT", "direction": "LONG",
            "entry_price": 100.0, "sl": 98.0, "tp1": 101.0, "tp2": 108.0,
            "atr": 1.0, "opened_at": start, "status": "OPEN",
            "strategy_tp1_close_frac": .70, "strategy_runner_mode": "fixed_be",
            "strategy_bar_seconds": 300, "strategy_entry_bar_ts": start,
            "strategy_stop_on_close": 0, "strategy_max_bars": 72,
        }
        with patch.object(main, "get_open_signals", return_value=[signal]), \
             patch.object(main.time, "time", return_value=start + 60), \
             patch.object(main, "get_klines_xperp", return_value=frame), \
             patch.object(main, "_deep_feed_breached", return_value=True), \
             patch.object(main, "set_sl_xperp_only"), \
             patch.object(main, "update_signal_status") as update, \
             patch.object(main, "send_signal_update"), \
             patch.object(main.autotrader, "mirror_transition"):
            main._check_open_signals()
        self.assertEqual(update.call_args.args[1], "SL_HIT")
        self.assertEqual(update.call_args.kwargs["realized_r"], -1.0)

    def test_crypto_five_minute_target_after_72_bars_is_ignored(self):
        start = 2_000_010_000.0
        times = [start + 300 * i for i in range(73)]
        frame = {
            "time": times, "open": [100.0] * 73, "high": [100.4] * 72 + [109.0],
            "low": [99.0] * 73, "close": [100.0] * 73,
            "confirmed": [True] * 72 + [False],
        }
        signal = {
            "id": 73, "symbol": "BTCUSDT", "direction": "LONG",
            "entry_price": 100.0, "sl": 98.0, "tp1": 101.0, "tp2": 108.0,
            "atr": 1.0, "opened_at": start, "status": "OPEN",
            "strategy_tp1_close_frac": .70, "strategy_runner_mode": "fixed_be",
            "strategy_bar_seconds": 300, "strategy_entry_bar_ts": start,
            "strategy_stop_on_close": 0, "strategy_max_bars": 72,
        }
        with patch.object(main, "get_open_signals", return_value=[signal]), \
             patch.object(main.time, "time", return_value=start + 72 * 300 + 60), \
             patch.object(main, "get_klines_xperp", return_value=frame), \
             patch.object(main, "update_signal_status") as update, \
             patch.object(main, "send_signal_update"), \
             patch.object(main.autotrader, "mirror_transition"):
            main._check_open_signals()
        self.assertEqual(update.call_args.args[1], "EXPIRED")

    def test_fixed_be_runner_expiry_marks_remaining_position_value(self):
        start = 2_000_050_000.0
        frame = {
            "time": [start + 900 * index for index in range(48)],
            "open": [101.0] * 48, "high": [103.0] * 48,
            "low": [100.1] * 48, "close": [102.5] * 48,
            "confirmed": [True] * 48,
        }
        signal = {
            "id": 731, "symbol": "BTCUSDT", "direction": "LONG",
            "entry_price": 100.0, "sl": 98.0, "tp1": 101.0, "tp2": 104.0,
            "atr": 1.0, "opened_at": start - 60, "status": "TP1_PARTIAL",
            "tp1_hit_at": start - 30, "runner_activation_bar_ts": start - 30,
            "strategy_tp1_close_frac": .05, "strategy_runner_mode": "fixed_be",
            "strategy_bar_seconds": 900, "strategy_entry_bar_ts": start,
            "strategy_stop_on_close": 0, "strategy_max_bars": 48,
        }
        with patch.object(main, "get_open_signals", return_value=[signal]), \
             patch.object(main.time, "time", return_value=start + 48 * 900), \
             patch.object(main, "get_klines_xperp", return_value=frame), \
             patch.object(main, "update_signal_status") as update, \
             patch.object(main, "send_signal_update"), \
             patch.object(main.autotrader, "mirror_transition"):
            main._check_open_signals()
        self.assertEqual(update.call_args.args[1], "TP1_EXPIRED")
        self.assertAlmostEqual(update.call_args.kwargs["realized_r"], 1.2125)

    def test_hourly_target_after_12_bars_is_ignored(self):
        start = 2_000_100_000.0
        times = [start + 3600 * index for index in range(13)]
        frame = {
            "time": times, "open": [100.0] * 13,
            "high": [100.4] * 12 + [101.0], "low": [99.5] * 13,
            "close": [100.0] * 13,
            "confirmed": [True] * 12 + [False],
        }
        signal = {
            "id": 74, "symbol": "BTCUSDT", "direction": "LONG",
            "entry_price": 100.0, "sl": 99.0, "tp1": 100.5, "tp2": 100.5,
            "atr": .5, "opened_at": start, "status": "OPEN",
            "strategy_bar_seconds": 3600, "strategy_entry_bar_ts": start,
            "strategy_stop_on_close": 0, "strategy_max_bars": 12,
        }
        with patch.object(main, "get_open_signals", return_value=[signal]), \
             patch.object(main.time, "time", return_value=start + 12 * 3600 + 60), \
             patch.object(main, "get_klines_xperp", return_value=frame) as candles, \
             patch.object(main, "update_signal_status") as update, \
             patch.object(main, "send_signal_update"), \
             patch.object(main.autotrader, "mirror_transition"):
            main._check_open_signals()
        self.assertEqual(candles.call_args.kwargs["interval"], "1h")
        self.assertEqual(update.call_args.args[1], "EXPIRED")

    def test_five_minute_oi_shadow_obeys_two_per_hour_cap(self):
        candidates = [({
            "symbol": "XUSDT", "direction": "SHORT",
            "_five_minute_oi_shadow": True,
        }, 7)]
        with patch.object(main, "get_recent_signals", return_value=[
                {"opened_at": main.time.time() - 60},
                {"opened_at": main.time.time() - 120},
             ]), patch.object(main, "send_signal") as send, \
             patch.object(main, "mark_setup_blocked") as blocked:
            self.assertEqual(main._publish_venue_candidates(candidates), 0)
        send.assert_not_called()
        blocked.assert_called_once_with(7, "hour_cap")

    def test_hour_cap_applies_to_whole_audited_portfolio(self):
        candidates = [({
            "symbol": "XUSDT", "direction": "LONG", "source": "venue_regime",
        }, 8)]
        reject_audit = {}
        with patch.object(main, "get_recent_signals", return_value=[
                {"opened_at": main.time.time() - 60},
                {"opened_at": main.time.time() - 120},
             ]), patch.object(main, "send_signal") as send, \
             patch.object(main, "mark_setup_blocked") as blocked:
            self.assertEqual(main._publish_venue_candidates(
                candidates, reject_audit=reject_audit), 0)
        send.assert_not_called()
        blocked.assert_called_once_with(8, "hour_cap")
        self.assertEqual(reject_audit, {"hour_cap": 1})

    def test_production_has_priority_over_five_minute_supplement(self):
        candidates = [
            ({"symbol": "AUSDT", "direction": "SHORT",
              "source": "venue_shadow_5m_oi", "_five_minute_oi_shadow": True}, 9),
            ({"symbol": "ZUSDT", "direction": "LONG",
              "source": "venue_regime"}, 10),
        ]
        with patch.object(main, "get_recent_signals", return_value=[
                {"opened_at": main.time.time() - 60},
             ]), patch.object(main, "send_signal", return_value=True) as send, \
             patch.object(main, "mark_setup_sent"), \
             patch.object(main, "mark_setup_blocked") as blocked, \
             patch.object(main, "_cache_signal"):
            self.assertEqual(main._publish_venue_candidates(candidates), 1)
        self.assertEqual(send.call_args.args[0]["source"], "venue_regime")
        blocked.assert_called_once_with(9, "hour_cap")

    def test_scan_uses_frozen_profit_first_router_in_shadow_mode(self):
        closed_at = datetime.now(timezone.utc).timestamp() - 900
        candles = {
            "time": [closed_at, closed_at + 900], "open": [100.0, 100.0],
            "close": [100.0, 99.0], "confirmed": [1, 0],
        }
        setup = {
            "direction": "SHORT", "entry": 99.0, "atr": .495,
            "target_r": .5, "runner_target_r": 2.0,
            "tp1_close_fraction": .05, "first_target_move_pct": .5,
            "hold_bars": 48, "model_quality": .42,
            "utc_session": "00_05", "btc_regime": "bear",
            "eff_ratio": .2,
            "signal_bar_ts": closed_at,
            "module": "profit_first_material_2r",
            "_shadow_experiment": True,
            "_profit_first_material_shadow": True,
        }

        with patch.object(main, "ROBUST_SYMBOLS", {"BTCUSDT"}), \
             patch.object(main, "DEPLOYMENT_MODE", "shadow"), \
             patch.object(main, "REGIME_FILTER_MODE", "paper"), \
             patch.object(main, "TRADE_WEEKENDS", True), \
             patch.object(main, "TRADING_HOURS_START", 0), \
             patch.object(main, "TRADING_HOURS_END", 24), \
             patch.object(main, "_venue_daily_loss_pause", return_value=False), \
             patch.object(main, "get_xperp_instruments",
                          return_value={"BTC": "BTC-XPERP"}), \
             patch.object(main, "get_klines_xperp",
                          return_value=candles) as klines, \
             patch.object(main, "get_open_signals", return_value=[]), \
             patch.object(main, "get_active_symbol_blocks", return_value=[]), \
             patch.object(main, "profit_first_material_shadow_setups",
                          return_value=[setup]) as router, \
             patch.object(main, "get_xperp_open_interest_history") as oi, \
             patch.object(main, "log_setup_candidate_once", return_value=11), \
             patch.object(main, "_venue_signal_on_cooldown", return_value=False), \
             patch.object(main, "_publish_venue_candidates", return_value=1) as publish:
            main._run_venue_strategy_scan()

        router.assert_called_once()
        klines.assert_called_once_with(
            "BTCUSDT", limit=main.REQUIRED_BTC_HISTORY_BARS, include_forming=True)
        self.assertEqual(router.call_args.args[0]["close"], [100.0])
        self.assertEqual(router.call_args.kwargs["market_price"], 99.0)
        self.assertEqual(router.call_args.kwargs["model_price"], 100.0)
        oi.assert_not_called()
        analysis = publish.call_args.args[0][0][0]
        self.assertEqual(analysis["signal_bar_ts"], closed_at)
        self.assertEqual(analysis["source"], "venue_shadow_profit_first_2r")
        self.assertTrue(analysis["_shadow_only"])
        self.assertEqual(analysis["strategy_bar_seconds"], 900)
        self.assertEqual(analysis["strategy_max_bars"], 48)

    def test_scan_tracks_prequalified_2r_union_without_publishing_it(self):
        closed_at = datetime.now(timezone.utc).timestamp() - 900
        candles = {
            "time": [closed_at, closed_at + 900], "open": [100.0, 100.0],
            "close": [100.0, 100.0], "confirmed": [1, 0],
        }
        setup = {
            "direction": "LONG", "entry": 100.0, "atr": 2.0,
            "target_r": 2.0, "first_target_move_pct": 8.0,
            "hold_bars": 48, "utc_session": "06_11",
            "btc_regime": "bull", "eff_ratio": .4,
            "signal_bar_ts": closed_at,
            "module": "shadow_2r_breakout_long_bull_europe",
            "_shadow_experiment": True,
            "_prequalified_2r_shadow": True,
        }
        with patch.object(main, "ROBUST_SYMBOLS", {"BTCUSDT"}), \
             patch.object(main, "REGIME_FILTER_MODE", "paper"), \
             patch.object(main, "TRADE_WEEKENDS", True), \
             patch.object(main, "TRADING_HOURS_START", 0), \
             patch.object(main, "TRADING_HOURS_END", 24), \
             patch.object(main, "_venue_daily_loss_pause", return_value=False), \
             patch.object(main, "get_xperp_instruments",
                          return_value={"BTC": "BTC-XPERP"}), \
             patch.object(main, "get_klines_xperp",
                          return_value=candles), \
             patch.object(main, "get_open_signals", return_value=[]), \
             patch.object(main, "get_active_symbol_blocks", return_value=[]), \
             patch.object(main, "profit_first_material_shadow_setups",
                          return_value=[]), \
             patch.object(main, "prequalified_2r_shadow_setups",
                          return_value=[setup]) as router, \
             patch.object(main, "log_setup_candidate_once", return_value=12) as log, \
             patch.object(main, "mark_setup_blocked") as blocked, \
             patch.object(main, "_publish_venue_candidates", return_value=0) as publish:
            main._run_venue_strategy_scan()

        router.assert_called_once()
        analysis = log.call_args.args[0]
        self.assertEqual(analysis["source"], "venue_shadow_2r_union")
        self.assertTrue(analysis["_shadow_only"])
        blocked.assert_called_once_with(12, "research_shadow")
        self.assertEqual(publish.call_args.args[:2],
                         ([], {"LONG": 0, "SHORT": 0}))
        self.assertEqual(publish.call_args.args[2], {})

    def test_scan_fails_closed_without_forming_entry_snapshot(self):
        closed_at = datetime.now(timezone.utc).timestamp() - 900
        fifteen = {"time": [closed_at], "close": [100.0], "confirmed": [1]}
        with patch.object(main, "ROBUST_SYMBOLS", {"BTCUSDT"}), \
             patch.object(main, "REGIME_FILTER_MODE", "paper"), \
             patch.object(main, "TRADE_WEEKENDS", True), \
             patch.object(main, "TRADING_HOURS_START", 0), \
             patch.object(main, "TRADING_HOURS_END", 24), \
             patch.object(main, "_venue_daily_loss_pause", return_value=False), \
             patch.object(main, "get_xperp_instruments",
                          return_value={"BTC": "BTC-XPERP"}), \
             patch.object(main, "get_klines_xperp",
                          return_value=fifteen), \
             patch.object(main, "get_open_signals", return_value=[]), \
             patch.object(main, "get_active_symbol_blocks", return_value=[]), \
             patch.object(main, "profit_first_material_shadow_setups") as router, \
             patch.object(main, "_persist_crypto_scan_audit") as persist, \
             patch.object(main, "_publish_venue_candidates", return_value=0) as publish:
            main._run_venue_strategy_scan(early=True)
            publish.assert_not_called()
            self.assertEqual(persist.call_args.args[0]["result"], "waiting_fresh_bar")
            main._run_venue_strategy_scan()
        router.assert_not_called()
        self.assertEqual(
            persist.call_args.args[0]["portfolio_rejects"]["missing_entry_snapshot"],
            1)
        self.assertEqual(publish.call_args.args[:2],
                         ([], {"LONG": 0, "SHORT": 0}))

    def test_expired_entry_is_not_published_after_scan_delay(self):
        candidate = {"symbol": "BTCUSDT", "direction": "LONG",
                     "strategy_entry_bar_ts": 1800}
        rejects = {}
        with patch.object(main.time, "time", return_value=1981), \
             patch.object(main, "get_recent_signals", return_value=[]), \
             patch.object(main, "mark_setup_blocked") as blocked, \
             patch.object(main, "send_signal") as send:
            count = main._publish_venue_candidates([(candidate, 7)], {}, rejects)
        self.assertEqual(count, 0)
        self.assertEqual(rejects, {"stale_at_publish": 1})
        blocked.assert_called_once_with(7, "stale_at_publish")
        send.assert_not_called()

    def test_range_reversion_remains_published_but_skips_live_orders(self):
        for family, override, paper in (
                ("range_reversion", False, True),
                ("range_reversion", True, False),
                ("breakout", False, False)):
            with self.subTest(family=family, override=override):
                candidate = {
                    "symbol": "BTCUSDT", "direction": "LONG", "strategy_entry_bar_ts": 1800,
                    "_shadow_only": False, "_profit_first_material_shadow": True,
                    "_decision_context": {"family": family, "btc_regime": "bull"},
                }

                def send(analysis):
                    self.assertEqual(analysis["_shadow_only"], paper)
                    self.assertEqual(analysis.get("_paper_reason"), "range_reversion" if paper else None)
                    analysis["_signal_id"] = 81
                    return True

                persisted = dict(id=81, entry_price=100, sl=98, tp1=101, tp2=104, strategy_expire_at=45000)
                with patch.object(main, "CRYPTO_RANGE_REVERSION_AUTOTRADE_ENABLED", override), \
                     patch.object(main.time, "time", return_value=1810), \
                     patch.object(main, "get_recent_signals", return_value=[]), \
                     patch("src.publication_book.publication_book",
                           return_value=(False, None, 1810)) as book, \
                     patch.object(main, "send_signal", side_effect=send), \
                     patch.object(main, "mark_setup_sent") as sent, \
                     patch.object(main, "_cache_signal"), \
                     patch.object(main, "link_setup_to_signal") as link, \
                     patch.object(main, "get_signal_by_id", return_value=persisted), \
                     patch.object(main.autotrader, "open_positions_for_signal") as open_positions, \
                     self.assertLogs(main.log, level="INFO") as observed:
                    count = main._publish_venue_candidates(
                        [(candidate, 7)], instruments={"BTC": "BTC-X"})
                self.assertEqual(count, 1)
                dispatches = [m for m in observed.output if "venue publication dispatch timing" in m]
                self.assertEqual(len(dispatches), 1)
                self.assertIn("setup=7 signal=81", dispatches[0])
                self.assertIn(f"family={family} direction=LONG btc_regime=bull route="
                              f"{'PAPER' if paper else 'LIVE'}", dispatches[0])
                book.assert_called_once()
                sent.assert_called_once_with(7)
                link.assert_called_once_with(7, 81)
                brackets = [m for m in observed.output if "Venue signal bracket" in m]
                if paper:
                    self.assertFalse(brackets)
                    open_positions.assert_not_called()
                else:
                    self.assertEqual(len(brackets), 1)
                    self.assertIn("entry=100 stop=98 tp1=101 tp2=104 expires=45000", brackets[0])
                    open_positions.assert_called_once_with(persisted)

    def test_range_reversion_telegram_message_explains_paper_entry(self):
        analysis = {"decision": "LONG", "direction": "LONG", "symbol": "BTCUSDT",
                    "current_price": 100., "_shadow_only": True, "_paper_reason": "range_reversion"}
        with patch.object(notifier, "bracket_for_analysis", return_value=(101., 102., 99.)), \
             patch.object(notifier, "_send_message", return_value=True) as send, \
             patch("src.db.log_signal", return_value=81):
            self.assertTrue(notifier.send_signal(analysis))
        message = send.call_args.args[0]
        self.assertIn("Расчётный вход", message)
        self.assertIn("Стратегия «Возврат в диапазон» сейчас проверяется без реальных сделок.", message)

    def test_long_pullback_in_strong_btc_decline_publishes_paper_and_uses_quota(self):
        for side, regime, trend, paper in (("LONG", "bear", -1., True), ("LONG", "bear", -.9, False),
                                          ("LONG", "bull_pullback", -2., False),
                                          ("SHORT", "bear", -2., False), ("LONG", "bear", None, False)):
            with self.subTest(side=side, regime=regime, trend=trend):
                candidate = {
                    "symbol": "HYPEUSDT", "direction": side, "_shadow_only": False,
                    "strategy_entry_bar_ts": 1800,
                    "_profit_first_material_shadow": True, "_signal_id": 81,
                    "_decision_context": {"family": "trend_pullback", "btc_regime": regime,
                                          "btc_fast_slow_atr": trend},
                }
                with patch.object(main.time, "time", return_value=1810), \
                     patch.object(main, "get_recent_signals", return_value=[{"opened_at": 1500}]), \
                     patch("src.publication_book.publication_book", return_value=(False, None, 1810)) as book, \
                     patch.object(main, "send_signal", return_value=True) as send, \
                     patch.object(main, "mark_setup_sent"), patch.object(main, "mark_setup_blocked") as blocked, \
                     patch.object(main, "_cache_signal"), patch.object(main, "link_setup_to_signal") as link, \
                     patch.object(main, "get_signal_by_id", return_value={"id": 81}), \
                     patch.object(main.autotrader, "open_positions_for_signal") as open_positions:
                    result = main._publish_venue_candidates(
                        [(candidate, 7), (dict(candidate, symbol="LINKUSDT"), 8)],
                        instruments={"HYPE": "HYPE-X", "LINK": "LINK-X"})
                self.assertEqual(result, 1)
                book.assert_called_once()
                blocked.assert_called_once_with(8, "hour_cap")
                send.assert_called_once_with(candidate)
                link.assert_called_once_with(7, 81)
                self.assertEqual(candidate["_shadow_only"], paper)
                self.assertEqual(candidate.get("_paper_reason"), "long_pullback_weak_btc" if paper else None)
                if paper:
                    open_positions.assert_not_called()
                else:
                    open_positions.assert_called_once_with({"id": 81})

    def test_scan_drops_stale_closed_bar_instead_of_entering_late(self):
        self.assertEqual(main._MAX_VENUE_ENTRY_DELAY_SEC, 180)
        fifteen = {"time": [900.0], "close": [100.0], "confirmed": [1]}
        with patch.object(main, "ROBUST_SYMBOLS", {"BTCUSDT"}), \
             patch.object(main, "REGIME_FILTER_MODE", "paper"), \
             patch.object(main, "TRADE_WEEKENDS", True), \
             patch.object(main, "TRADING_HOURS_START", 0), \
             patch.object(main, "TRADING_HOURS_END", 24), \
             patch.object(main, "_venue_daily_loss_pause", return_value=False), \
             patch.object(main, "get_xperp_instruments", return_value={"BTC": "X"}), \
             patch.object(main, "get_klines_xperp", return_value=fifteen), \
             patch.object(main, "get_xperp_price", return_value=100.0), \
             patch.object(main, "get_open_signals", return_value=[]), \
             patch.object(main, "get_active_symbol_blocks", return_value=[]), \
             patch.object(main, "profit_first_material_shadow_setups") as router, \
             patch.object(main, "_publish_venue_candidates", return_value=0) as publish:
            main._run_venue_strategy_scan()
        router.assert_not_called()
        self.assertEqual(publish.call_args.args[:2],
                         ([], {"LONG": 0, "SHORT": 0}))
        self.assertEqual(publish.call_args.args[2], {})

    def test_scan_does_not_fetch_oi_without_price_candidate(self):
        with patch.object(main, "DEPLOYMENT_MODE", "shadow"), \
             patch.object(main, "five_minute_oi_candidate_context",
                          return_value=None), \
             patch.object(main, "get_xperp_open_interest_history") as oi:
            result = main._five_minute_oi_setup(
                "BTCUSDT", {"time": [300]}, {"time": [300]}, 99.0)
        self.assertIsNone(result)
        oi.assert_not_called()

    def test_normal_scan_matches_candidate_bar_to_btc_before_routing(self):
        now = datetime(2026, 12, 2, 12, 1, tzinfo=timezone.utc)
        bucket = int(now.timestamp()) // 900 * 900

        def candles(at):
            return {"time": [at - 900, at], "open": [100., 101.],
                    "close": [100., 101.], "confirmed": [1, 0]}

        for btc_delay in (-900, 0, 900):
            with self.subTest(btc_delay=btc_delay), \
                 patch.object(main, "datetime", wraps=datetime) as dt, \
                 patch.object(main.time, "time", return_value=now.timestamp()), \
                 patch.object(main, "REGIME_FILTER_MODE", "paper"), \
                 patch.object(main, "TRADING_HOURS_START", 0), \
                 patch.object(main, "TRADING_HOURS_END", 24), \
                 patch.object(main, "_venue_daily_loss_pause", return_value=False), \
                 patch.object(main, "get_xperp_instruments", return_value={"BTC": "B", "ETH": "E"}), \
                 patch.object(main, "_venue_scan_universe", return_value=["ETHUSDT", "BTCUSDT"]), \
                 patch.object(main, "get_klines_xperp", side_effect=lambda symbol, **kw: candles(
                     bucket + (btc_delay if symbol == "BTCUSDT" else 0))), \
                 patch.object(main, "get_open_signals", return_value=[]), \
                 patch.object(main, "get_active_symbol_blocks", return_value=[]), \
                 patch.object(main, "profit_first_material_shadow_setups", return_value=[]) as router, \
                 patch.object(main, "prequalified_2r_shadow_setups", return_value=[]), \
                 patch.object(main, "_persist_crypto_scan_audit") as persist, \
                 patch.object(main, "_publish_venue_candidates", return_value=0):
                dt.now.return_value = now
                main._run_venue_strategy_scan()
            symbols = [call.kwargs["symbol"] for call in router.call_args_list]
            self.assertEqual(symbols, ["ETHUSDT", "BTCUSDT"] if btc_delay == 0 else [])
            rejects = persist.call_args.args[0]["portfolio_rejects"]
            self.assertEqual(rejects["btc_bar_mismatch"], int(btc_delay != 0))

    def test_blocked_symbols_are_skipped(self):
        """The admin block list has to reach the scan, or it is a placebo."""
        import inspect
        src = inspect.getsource(main._run_venue_strategy_scan)
        self.assertIn("get_active_symbol_blocks", src)
        self.assertIn("symbol in blocked", src)

    def test_one_scan_obeys_tighter_hourly_portfolio_cap(self):
        self.assertLessEqual(config.MAX_SAME_DIRECTION_POSITIONS, 3)
        candidates = [
            ({"symbol": f"S{i}USDT", "direction": "LONG"}, i + 1)
            for i in range(config.VENUE_MAX_SIGNALS_PER_SCAN + 2)
        ]
        with patch.object(main, "send_signal", return_value=True) as send, \
             patch.object(main, "get_recent_signals", return_value=[]), \
             patch.object(main, "mark_setup_sent") as sent, \
             patch.object(main, "mark_setup_blocked") as blocked, \
             patch.object(main, "_cache_signal"):
            published = main._publish_venue_candidates(candidates)
        self.assertEqual(published, 2)
        self.assertEqual(send.call_count, 2)
        self.assertEqual(sent.call_count, 2)
        self.assertEqual(blocked.call_count,
                         config.VENUE_MAX_SIGNALS_PER_SCAN)
        self.assertTrue(all(call.args[1] == "hour_cap"
                            for call in blocked.call_args_list))

    def test_stale_environment_cannot_raise_direction_cap(self):
        env = {**os.environ, "MAX_SAME_DIRECTION_POSITIONS": "99"}
        value = subprocess.check_output(
            [sys.executable, "-c",
             "import config; print(config.MAX_SAME_DIRECTION_POSITIONS)"],
            env=env, text=True,
        ).strip()
        self.assertEqual(value, "3")

    def test_venue_cooldown_is_per_symbol_and_direction(self):
        now = 2_000_000.0
        with patch.dict(main._signal_cache, {
                "BTCUSDT|LONG": ("LONG", now - 60)}, clear=True):
            self.assertTrue(main._venue_signal_on_cooldown("BTCUSDT", "LONG", now))
            self.assertFalse(main._venue_signal_on_cooldown("BTCUSDT", "SHORT", now))

    def test_existing_direction_exposure_blocks_whole_new_batch(self):
        candidates = [({"symbol": "XUSDT", "direction": "LONG"}, 1)]
        with patch.object(main, "send_signal", return_value=True) as send, \
             patch.object(main, "get_recent_signals", return_value=[]), \
             patch.object(main, "mark_setup_blocked") as blocked:
            published = main._publish_venue_candidates(
                candidates, {"LONG": config.MAX_SAME_DIRECTION_POSITIONS})
        self.assertEqual(published, 0)
        send.assert_not_called()
        blocked.assert_called_once_with(1, "dir_cap")

    def test_live_stop_streak_ignores_shadow_stops_and_wins(self):
        import sqlite3
        from contextlib import closing
        from src import db

        with closing(sqlite3.connect(":memory:")) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute(
                "CREATE TABLE signals (id, status, closed_at, autotrade_eligible)")
            conn.executemany("INSERT INTO signals VALUES (?, ?, ?, ?)", [
                (1, "SL_HIT", 10, 1), (2, "SL_HIT", 11, 1),
                (3, "SL_HIT", 12, 0),
            ])
            with patch.object(db, "_conn", return_value=conn):
                self.assertEqual(db.get_today_sl_streak(0, live_only=True), 2)
                conn.executemany("INSERT INTO signals VALUES (?, ?, ?, ?)", [
                    (4, "SL_HIT", 13, 1), (5, "TP2_HIT", 14, 0),
                ])
                self.assertEqual(db.get_today_sl_streak(0, live_only=True), 3)
                self.assertEqual(db.get_today_sl_streak(0), 0)

    def test_daily_loss_pause_uses_only_closed_signal_streak(self):
        with patch.object(main, "get_today_sl_streak",
                          return_value=config.VENUE_LOSS_PAUSE_STREAK):
            self.assertTrue(main._venue_daily_loss_pause())


if __name__ == "__main__":
    unittest.main()
