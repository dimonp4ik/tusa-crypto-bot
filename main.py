"""Crypto signal bot driven by frozen direct-venue strategies.

Every shadow scan loads the audited symbols from X-Perp and publishes
market-entry signals. A live deployment can mirror eligible signals for an
opted-in user; the same paper ledger remains the source of forward results.
"""

import hashlib
import hmac
import json
import math
import logging
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from flask import Flask, request as flask_request
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.events import (EVENT_JOB_MISSED, EVENT_JOB_MAX_INSTANCES,
                                EVENT_JOB_ERROR)

import requests as _requests

from config import (
    SCAN_INTERVAL_MINUTES, VENUE_MAX_SIGNALS_PER_SCAN, VENUE_LOSS_PAUSE_STREAK,
    TELEGRAM_TOKEN, SIGNAL_COOLDOWN_HOURS,
    TRADING_HOURS_START, TRADING_HOURS_END,
    TRADE_WEEKENDS, KLINES_INTERVAL_SEC, SIGNAL_EXPIRY_HOURS, TRAIL_RUNNER_ENABLED,
    TRAIL_ATR_MULT, STOP_CLOSE_CONFIRM, MAX_SAME_DIRECTION_POSITIONS,
    STOP_EXCHANGE_BACKSTOP_R, MTF_MIN_SCORE, SHADOW_MIN_SCORE, TP1_R_MULT,
    LIVE_HIST_EPOCH_TS, ZONE_WATCH_ENABLED, SPREAD_MAX_BPS,
    TP1_CLOSE_FRAC, EXIT_PROFILE,
    POST_TP1_STRONG_TRAIL_ATR_MULT, POST_TP1_WEAK_TRAIL_ATR_MULT,
    POST_TP1_STRONG_CLOSE_PROGRESS, POST_TP1_STRONG_WICK_PROGRESS,
    POST_TP1_WEAK_CLOSE_PROGRESS, REGIME_FILTER_MODE, DEPLOYMENT_MODE,
    CRYPTO_RANGE_REVERSION_AUTOTRADE_ENABLED,
    AUTOTRADE_MAX_ACCOUNT_MARGIN_FRACTION,
    AUTOTRADE_ACCOUNT_WRITER_COUNT,
    AUTOTRADE_MAX_ACCOUNT_POSITIONS,
    VENUE_MAX_ENTRY_DELAY_SEC as _MAX_VENUE_ENTRY_DELAY_SEC,
)
from src.binance_client import (
    get_klines, get_current_price, get_xperp_instruments, get_xperp_price,
    get_klines_xperp, get_xperp_open_interest_history,
)
from src.filter_variants import VARIANTS
from src.crypto_venue_router import ROBUST_SYMBOLS, prequalified_2r_shadow_setups
from src.crypto_wick_shadow import countertrend_wick_evidence
from src.crypto_breadth import breadth_evidence, relative_four_hour
from src.crypto_relative_slot_shadow import signed_relative_hour
from src.decision_context import long_pullback_against_btc
from src.breakout_target_observation import breakout_target_observation
from src.db import LOSS_PAUSE_RESEARCH_SOURCE, loss_pause_research_summary
from src.crypto_profit_first_material_shadow_router import (
    REQUIRED_BTC_HISTORY_BARS, REQUIRED_SYMBOL_HISTORY_BARS,
    shadow_setups as profit_first_material_shadow_setups,
)
from src.crypto_5m_oi_shadow_router import (
    SHADOW_ONLY_SYMBOLS as FIVE_MINUTE_OI_SHADOW_SYMBOLS,
    candidate_context as five_minute_oi_candidate_context,
    symbol_context_allowed as five_minute_oi_symbol_context_allowed,
    shadow_setup as five_minute_oi_shadow_setup,
)
from src.crypto_okx_1h_shadow_router import (
    SUPPORTED_SYMBOLS as HOURLY_HGB_SYMBOLS,
    shadow_setups as hourly_hgb_shadow_setups,
)
from src.telegram_notifier import (
    send_signal, send_status, send_signal_update, send_morning_digest, send_weekly_digest,
    send_daily_prayer, send_commandments, send_evening_prayer, send_evening_ritual,
    _disp_sym, _esc, _format_price, bracket_for_analysis,
)
from src.news_agent import get_daily_digest, get_day_events, generate_weekly_commentary
from src.r_model import blended_r
from src.backtest_integrity import simulate_exit
from src.tp1_volume_bank import candidate_r as tp1_volume_candidate_r
from src.tp1_volume_bank import next_open_observation as tp1_volume_observation
from src.tp1_volume_bank import VOLUME_LOOKBACK as TP1_VOLUME_LOOKBACK
from src.result_summary import format_filter_result, format_results_message
from src.db import (
    init_db, get_open_signals, update_signal_status, get_stats, set_sl_xperp_only,
    record_tp1_volume_observation,
    get_sl_wick_stats, get_variant_rows, mark_setup_blocked, get_cap_impact_stats,
    get_skew_response_stats, get_all_setups_since, get_all_signals_since,
    get_active_symbol_blocks, unblock_symbol, set_symbol_block, get_symbols_performance,
    upsert_user, get_user_by_id, get_all_users, get_users_count, add_dynamic_admin,
    remove_dynamic_admin, get_dynamic_admins, is_dynamic_admin, get_dynamic_role,
    delete_signal, get_signals_count, get_signals_page, get_distinct_signal_symbols,
    get_bot_state, set_bot_state, log_setup_candidate_once, mark_setup_sent,
    get_setups_by_date, get_setup_accuracy, link_setup_to_signal,
    resolve_sent_setups_from_signals, backfill_setup_signal_links, get_weekly_stats,
    get_unresolved_venue_setups, mark_setup_resolved,
    record_setup_decision_book, get_book_factor_stats,
    record_breakout_publication_quote, breakout_publication_outcomes,
    at_add_allowed, at_remove, at_get, at_all_allowed, at_set_keys, at_set_mode,
    at_set_active, at_set_balance, at_set_tp1_close_pct, watch_stats,
    get_today_sl_streak, get_recent_signals, get_signal_by_id,
)
from src import autotrader
from src import okx_trader as _okx
from src.db import (
    sweep_state, sweep_mark_offered, sweep_commit,
    get_symbols_performance, at_get_active_traders,
)
from config import (
    PROFIT_SWEEP_ENABLED, PROFIT_SWEEP_THRESHOLD_USD, PROFIT_SWEEP_PCT,
    # AUTOTRADE_ENABLED is read by _check_profit_sweeps and was never imported:
    # the sweep job raised NameError on every run instead of offering anything.
    AUTOTRADE_ENABLED,
    AUTOTRADE_LEVERAGE,
    PROFIT_SWEEP_MIN_GAP_H, PROFIT_SWEEP_MIN_ORDER_USD,
)
from src.keystore import keystore_ready, encrypt_secret
from src import okx_trader as _okx_trade
from src.execution_guard import order_book_snapshot
from config import ADMIN_IDS, AUTOTRADE_CONTACT

# ── Admin helpers ─────────────────────────────────────────────────────────────

def _is_admin(user_id: int) -> bool:
    """True for config super-admins OR dynamically added DB admins."""
    return user_id in ADMIN_IDS or is_dynamic_admin(user_id)


def _is_super_admin(user_id: int) -> bool:
    """True only for hardcoded config admins (can manage other admins)."""
    return user_id in ADMIN_IDS


def _admin_role(user_id: int) -> str:
    """'super' | 'admin' | 'moderator' | 'none' — used to gate admin-panel actions."""
    if user_id in ADMIN_IDS:
        return "super"
    return get_dynamic_role(user_id) or "none"


# Moderators get monitoring + reversible actions + the autotrade allow-list —
# NOT strategy/filter params, Claude budget, signal deletion, or admin management.
_MODERATOR_ALLOWED_EXACT = {
    "adm_sec_trading", "adm_sec_settings", "adm_sec_analytics", "adm_sec_people",
    "adm_stats", "adm_open", "adm_setups", "adm_setups_today", "adm_setups_date",
    "adm_manblock", "adm_mb_input",
    "adm_top", "adm_worst", "adm_ai_acc",
    "adm_users", "adm_users_p0", "adm_users_search",
    "adm_autotrade", "adm_at_add",
    "adm_back", "adm_open_new",
}
_MODERATOR_ALLOWED_PREFIX = (
    # adm_mb_d_ = pick block duration; moderators already may block/unblock,
    # so choosing how long is within the same authority.
    "adm_setups_pg_", "adm_mb_block_", "adm_mb_unblock_", "adm_mb_d_",
    "adm_top_d", "adm_worst_d",
    "adm_users_p", "adm_users_q_",
    "adm_at_rm_",
)


def _execution_state_text() -> str:
    if DEPLOYMENT_MODE == "live" and AUTOTRADE_ENABLED:
        mode = "LIVE: реальные ордера доступны подключённым пользователям"
        if not CRYPTO_RANGE_REVERSION_AUTOTRADE_ENABLED:
            mode += " · Возврат в диапазон: PAPER"
        mode += " · Покупка на откате при сильном снижении BTC: PAPER"
        return mode
    return "PAPER: биржевые ордера выключены"


def _crypto_filter_results() -> str:
    from src.db import get_profit_first_family_results

    try:
        now = time.time()
        groups = get_profit_first_family_results(now - 30 * 86400, now=now)
    except Exception:
        log.exception("Crypto filter results unavailable")
        return "Статистика по фильтрам временно недоступна."
    live = DEPLOYMENT_MODE == "live" and AUTOTRADE_ENABLED
    labels = {"breakout": "Пробой", "trend_pullback": "Откат по тренду",
              "range_reversion": "Возврат в диапазон"}
    lines = ["Фильтры за 30 дней · модель сигналов после затрат · режимы указаны на сегодня"]
    for family, label in labels.items():
        enabled = live and (family != "range_reversion" or CRYPTO_RANGE_REVERSION_AUTOTRADE_ENABLED)
        mode = "LIVE" if enabled else "PAPER"
        assigned = 0
        for side in ("LONG", "SHORT"):
            trades = groups[f"{family}_{side.lower()}"]
            side_mode = "LIVE/PAPER" if enabled and family == "trend_pullback" and side == "LONG" else mode
            if family == "breakout" and side == "LONG" and trades:
                lines.append(format_filter_result("Пробой LONG", "все сигналы", trades))
                for cohort, caption in (("eligible", "был допуск к ордеру"), ("paper", "только PAPER")):
                    cohort_trades = groups[f"breakout_long_{cohort}"]
                    if cohort_trades:
                        lines.append(format_filter_result("↳ Пробой LONG", caption, cohort_trades))
            else:
                lines.append(format_filter_result(f"{label} {side}", side_mode, trades))
            assigned += len(trades)
        if assigned < len(groups[family]):
            lines.append(f"{label} · направление не определено у {len(groups[family]) - assigned} закрытий")
    if groups["unknown"]:
        lines.append(format_filter_result("Фильтр не определён", "—", groups["unknown"]))
    lines.extend((
        format_filter_result("Откат LONG · BTC сильно снижается", "PAPER",
                             groups["btc_pullback_skipped"]),
        format_filter_result("Откат LONG · остальные фазы BTC", "LIVE" if live else "PAPER",
                             groups["btc_pullback_kept"]),
    ))
    if groups["btc_pullback_unknown"]:
        lines.append(f"Откат LONG · данных BTC недостаточно у {len(groups['btc_pullback_unknown'])} закрытий")
    lines.extend((
        format_filter_result("Пробой SHORT · BTC отскакивает на нисходящем рынке", "Проверка",
                             groups["breakout_short_btc_rebound"]),
        format_filter_result("Пробой SHORT · другие фазы BTC", "Проверка", groups["breakout_short_other_regime"]),
    ))
    if groups["breakout_short_btc_rebound"]:
        lines.extend((
            format_filter_result("↳ Из них отскок BTC ≥ 1 ATR", "Проверка",
                                 groups["breakout_short_btc_strong_rebound"]),
            format_filter_result("↳ Из них отскок BTC < 1 ATR", "Проверка",
                                 groups["breakout_short_btc_small_rebound"]),
        ))
        missing = len(groups["breakout_short_unknown_rebound_size"])
        if missing:
            lines.append(f"↳ Величина отскока неизвестна у {missing} закрытий")
    if groups["breakout_short_unknown_regime"]:
        lines.append(f"Пробой SHORT · фаза BTC не определена у {len(groups['breakout_short_unknown_regime'])} закрытий")
    return "\n".join(lines)


def _moderator_may(data: str) -> bool:
    return data in _MODERATOR_ALLOWED_EXACT or data.startswith(_MODERATOR_ALLOWED_PREFIX)


# State: super-admin is typing a new admin's Telegram ID.
_pending_add_admin: dict = {}
# State: admin is typing a symbol name to manually block.
_pending_block_chat: dict = {}
# Chosen block duration per chat, in days. Sticky so the coin buttons and the
# manual-symbol path always agree on it. 36500 days ≈ 100 years = "forever";
# set_symbol_block stores an absolute expiry, so there is no sentinel to add.
_block_days: dict = {}
_BLOCK_FOREVER_DAYS = 36500


def _block_days_label(days: int) -> str:
    if days >= _BLOCK_FOREVER_DAYS:
        return "навсегда"
    if days >= 30:
        return f"{days} дней"
    if days > 1:
        return f"{days} дней"
    return "24 часа"
# State: admin is typing a user search query.
_pending_users_search: dict = {}
# State: admin is typing a date to view setup history.
_pending_setups_date: dict = {}
_pending_report_date: dict = {}

# The point where live signal outcomes started being produced by the CURRENT
# bot. 26.07 (close-confirmed stop) -> 31.07 (parity fixes) -> 12.08 23:00 UTC,
# when ZONE_WATCH changed how the bot ENTERS: it stopped publishing at whatever
# price was showing and started waiting for price to come back to the setup's
# zone. Entry price is the one thing that moves win rate and profit together,
# so results either side of it are not comparable. Deliberately the same value
# as config.LIVE_HIST_EPOCH_TS: Claude's history and the admin report must draw
# the line in the same place, or they describe two different bots.
_CONFIG_CHANGE_LABEL = "16.09"
_CONFIG_CHANGE_TS = LIVE_HIST_EPOCH_TS


def _clamp_window(since_ts: float, label: str, epoch: float, epoch_label: str) -> tuple:
    """Keep a preset window on THIS side of a config change.

    "Last 30 days" silently spanned two different bots: on 2026-08-07 it
    reached back to 08.07, three weeks into the pre-parity-fix era, and every
    rate it printed was an average of the two. Presets are now clamped — and
    relabelled, because a window that says 30 days while holding 7 is its own
    kind of lie. "All time" is deliberately NOT clamped: comparing the eras is
    exactly what it is for.
    """
    if epoch and since_ts < epoch:
        return epoch, f"{label} → обрезано до {epoch_label} (раньше был другой бот)"
    return since_ts, label

# The filter-variant experiment has its own clock, but it has just been reset to
# the same moment. The arm map last changed 2026-08-03 (E retired, I re-pointed,
# C removed) and A/D/F have not moved since — but ZONE_WATCH changed the
# POPULATION every arm is measured on, which invalidates the comparison just as
# thoroughly as renaming an arm would. The proof it matters is on record: two
# markers that held across five years of history died on this exact transition.
# So the variant read-out starts from scratch here too.
_ARMS_CHANGE_LABEL = "13.08"
_ARMS_CHANGE_TS = LIVE_HIST_EPOCH_TS
# State: admin pressed "Своя дата" on the variant report; value = message_id.
_pending_variant_date: dict = {}
# State: admin is typing a user ID to allow autotrading.
_pending_add_autotrade: dict = {}
# State: user is inside the autotrade onboarding dialog.
# chat_id → {"step": str, "data": {...}}  (steps: api_key → api_secret →
# passphrase → size_percent; resize_percent reuses the size step)
_at_onboarding: dict = {}
# State: which admin sub-section each chat is currently in, so detail-view
# "« Назад" returns to that section menu instead of the top-level panel.
_admin_section: dict = {}
_photo_panel_messages: set = set()


def _sec_back_cb(chat_id) -> str:
    """Callback for a detail-view back button: the chat's current section,
    or the top-level panel if no section is tracked."""
    return _admin_section.get(chat_id, "adm_back")


def _parse_date_to_ts(date_str: str):
    """DD.MM / DD.MM.YYYY / YYYY-MM-DD -> epoch at Riga midnight. None if unparseable."""
    from datetime import datetime as _dt
    s = (date_str or "").strip()
    for fmt in ("%d.%m.%Y", "%d.%m", "%Y-%m-%d"):
        try:
            p = _dt.strptime(s, fmt)
            if fmt == "%d.%m":
                p = p.replace(year=_dt.now().year)
            return p.replace(tzinfo=_riga_tz()).timestamp()
        except ValueError:
            continue
    return None


def _build_and_send_variant_report(chat_id: int, message_id, since_ts: float,
                                   window_label: str) -> None:
    """Filter-variant A/B read-out over an explicit window, + raw CSV.

    Window is caller-chosen for the same reason the full report's is: the arm
    map itself changes (see _ARMS_CHANGE_TS), and a fixed 30-day look-back would
    pool rows tagged "E" under two different rules into one number.
    """
    try:
        rows = get_variant_rows(since_ts)
        if not rows:
            _edit_message(chat_id, message_id,
                          f"🧪 *Тест фильтров* ({window_label})\n\nДанных за этот "
                          "период нет. Теги пишутся только на новых сетапах — "
                          "дай накопиться.")
            return

        def _arm_stats(code):
            sub = [r for r in rows if code in (r.get("variants") or "").split(",")]
            n = len(sub)
            if not n:
                return None
            # Split by Claude's VERDICT, not the sent flag. Shadow setups (the
            # looser arms D/F) are never sent by construction, so a sent-based
            # split would file every Claude-APPROVED shadow setup into the
            # rejected bucket and make those arms look bad for a purely
            # mechanical reason.
            def _ok(r):
                return str(r.get("decision") or "").upper() in ("LONG", "SHORT")
            sent = [r for r in sub if _ok(r)]
            rej  = [r for r in sub if not _ok(r)]
            def _tp1(x): return sum(1 for r in x if r.get("reached_tp1"))
            s_tp1 = (_tp1(sent) / len(sent) * 100) if sent else 0.0
            r_tp1 = (_tp1(rej) / len(rej) * 100) if rej else 0.0
            gap = s_tp1 - r_tp1 if (sent and rej) else None
            return {"n": n, "n_sent": len(sent), "n_rej": len(rej),
                    "n_shadow": sum(1 for r in sub if r.get("source") == "shadow"),
                    "sent_tp1": s_tp1, "rej_tp1": r_tp1, "gap": gap}

        lines = [f"🧪 *ТЕСТ ФИЛЬТРОВ* ({window_label})",
                 "_Один вердикт Клода переигрывается на каждом варианте фильтра — "
                 "сравнение честное, без лишних вызовов._\n"]
        scored = []
        for code, (label, _pred, measurable) in VARIANTS.items():
            st = _arm_stats(code)
            if not st:
                continue
            tag = "" if measurable else " ⚠️"
            gap_s = f"{st['gap']:+.0f}пп" if st["gap"] is not None else "—"
            sh_s = f" +{st['n_shadow']}👻" if st["n_shadow"] else ""
            lines.append(
                f"*{code}. {label}*{tag}\n"
                f"  n={st['n']}{sh_s} (✅{st['n_sent']}/🚫{st['n_rej']}) · "
                f"одобр TP1 {st['sent_tp1']:.0f}% · откл TP1 {st['rej_tp1']:.0f}% · "
                f"разрыв {gap_s}"
            )
            if st["gap"] is not None and st["n_sent"] >= 5:
                scored.append((st["gap"], code, label))
        if scored:
            scored.sort(reverse=True)
            g, c, l = scored[0]
            lines.append(f"\n🥇 Лучшее разделение: *{c}* ({l}) — {g:+.0f}пп")
        if since_ts < _ARMS_CHANGE_TS:
            lines.append(f"\n⚠️ _Окно захватывает время до {_ARMS_CHANGE_LABEL}, "
                         "когда у E и I были другие правила. Их цифры здесь "
                         "смешаны и читать их нельзя._")
        lines.append("\n_👻 = сетапы, которые живой фильтр отбросил, а этот "
                     "вариант бы взял. В реальную торговлю не шли._")
        lines.append("_Разрыв = TP1% одобренных минус TP1% отклонённых Клодом. "
                     "Больше = Клод лучше отделяет на этом наборе фильтров._")
        _edit_message(chat_id, message_id, "\n".join(lines))

        try:
            import csv as _csv, io as _io
            buf = _io.StringIO()
            w = _csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendDocument",
                data={"chat_id": chat_id,
                      "caption": f"🧪 Сырые данные теста фильтров "
                                 f"({len(rows)} сетапов, {window_label})"},
                files={"document": ("filter_variants.csv", buf.getvalue().encode("utf-8"))},
                timeout=30,
            )
        except Exception as _fe:
            log.warning(f"variant CSV export failed: {_fe}")
    except Exception as e:
        _edit_message(chat_id, message_id, f"Ошибка: {e}")


def _build_and_send_report(chat_id: int, message_id: int,
                           since_ts: float, window_label: str) -> None:
    """Full report over an explicit window, as a text file + raw CSV dumps.

    The window is caller-chosen on purpose: filter settings change, and a fixed
    30-day look-back silently mixes results produced by different configs, which
    makes every rate in here meaningless. Everything below uses since_ts; the
    only extra is a 7-day block for "what is happening right now".
    """
    try:
        rz = _riga_tz()
        now = time.time()
        # Clamped like the presets: the recency block must not straddle 31.07.
        since7 = max(now - 7 * 86400, _CONFIG_CHANGE_TS or 0.0)
        L = []
        A = L.append
        A("# ПОЛНЫЙ ОТЧЁТ БОТА")
        A(f"Сформирован: {datetime.now(rz).strftime('%Y-%m-%d %H:%M')} Riga")
        A(f"ОКНО ДАННЫХ: {window_label}")
        if since_ts > 0:
            A(f"  с {datetime.fromtimestamp(since_ts, rz).strftime('%Y-%m-%d %H:%M')} по сейчас")
            A(f"  длительность: {(now - since_ts) / 86400:.1f} дней")
        else:
            A("  всё, что есть в базе")
        A("")
        from src.db import (at_short_exposure_audit, model_quality_shadow_outcomes,
                            weak_long_impulse_outcomes)
        impulse = weak_long_impulse_outcomes(since_ts)
        A("## ПРОБНЫЙ ФИЛЬТР КРИПТОЛОНГОВ")
        A(f"  Отсеял бы сигналов: {impulse['marked']}, "
          f"с известным результатом: {impulse['resolved']}")
        if impulse["resolved"]:
            A(f"  Суммарный результат этих сигналов: {impulse['total_r']:+.2f} R")
        A("")
        A("## ТЕНЕВАЯ ПРОВЕРКА ПОРОГА КАЧЕСТВА")
        quality = model_quality_shadow_outcomes(since_ts)
        if not quality:
            A("  Сигналов с сохранённой оценкой пока нет.")
        for group in quality:
            label = "ниже порога" if group["below"] else "на пороге или выше"
            A(f"  {group['direction']}, {label}: {group['signals']} сигналов, "
              f"исход известен у {group['resolved']}, сумма {group['total_r']:+.2f} R")
            if group["priced"]:
                A(f"    Сумма доходностей по цене: "
                  f"{group['total_price_return']:+.2%} ({group['priced']} сделок)")
        A("")
        exposure = at_short_exposure_audit(since_ts)
        A("## ШОРТЫ НА ОБЩЕМ СЧЁТЕ OKX")
        A(f"  Попыток отправки: {exposure['attempts']}, "
          f"со снимком позиций: {exposure['observed']}")
        A(f"  Уже открыто два шорта или больше: {exposure['at_or_above_two']}")
        A(f"  Есть позиции с неизвестным направлением: {exposure['with_unknown_side']}")
        A("")
        A("## ЗАЯВКИ БЕЗ ПОДТВЕРЖДЁННОГО ИСХОДА")
        A(f"  Ожидают сверки сейчас, за всё время: {exposure['unresolved_attempts']}")
        if exposure["oldest_unresolved_at"] is not None:
            age_minutes = max(0, (now - exposure["oldest_unresolved_at"]) / 60)
            A(f"  Возраст самой старой попытки: {age_minutes:.0f} мин")
        A("")
        A("## МЕТОДИКА РАСЧЁТА")
        A("  доля прибыльных = закрытые сделки с realized_r > 0 / все закрытые")
        A("  открытые сделки не входят ни в результат, ни в долю прибыльных")
        A("  unit R не использует старые внутренние size_mult: размер задаёт клиент")
        A("  доходность сделки = маржа% × плечо × unit_R × |вход-стоп| / вход")
        A("  доходность окна и max DD считаются последовательным реинвестированием")
        A("  отчёт ниже описывает только фактически записанные forward-сигналы")
        A("")

        # 1. Live results — chosen window, plus 7d for recency.
        # The 7d block is skipped when the chosen window IS ~7 days: `since_ts <
        # since7` was true by microseconds for the 7-day preset (the two are
        # computed moments apart), so the report printed the identical block
        # twice under the identical label. Half a day of slack kills that.
        _blocks = [(window_label, since_ts)]
        if since_ts < since7 - 43200:
            _blocks.append(("последние 7 дней", since7))
        for label, cut in _blocks:
            # since_ts=0.0 (not days=36500): the days path is epoch-clamped,
            # and "all time" must genuinely span both eras.
            s = get_stats(since_ts=cut) if cut > 0 else get_stats(since_ts=0.0)
            A(f"## ЖИВЫЕ РЕЗУЛЬТАТЫ — {label}")
            A(f"  сигналов: {s['total']}  закрыто: {s['closed']}  "
              f"открыто: {s['open']}+{s['tp1_partial_open']}")
            # The ~82% this used to quote predates the execution-model fix: the
            # backtest was filling into the MIDDLE of the zone without checking
            # price got there. On the honest fill the same window measures 73.9%
            # (18000 candles to 2026-08-26). Dated, because a bare number here
            # is what made the old one outlive its own correction.
            A(f"  исходы закрытых: прибыль {s.get('wins', 0)}  "
              f"убыток {s.get('losses', 0)}  ноль {s.get('flat', 0)}")
            A(f"  доля прибыльных: {s['win_rate']}% от {s['closed']} закрытых")
            A(f"  TP1: {s['tp1_hit']} ({s['tp1_rate']}%)  TP2: {s['tp2_hit']}  "
              f"SL: {s['sl_hit']}  истекло: {s['expired']}")
            A(f"  единый размер клиента: {s.get('unit_total_r', 0):+.3f}R  "
              f"({s.get('unit_r_per_trade', 0):+.3f}R/закрытую)")
            A(f"  модель депозита: {s.get('account_return_pct', 0):+.3f}%  "
              f"max DD {s.get('account_max_drawdown_pct', 0):.3f}%  "
              f"при {s.get('account_margin_pct', 3):g}% маржи ×{s.get('account_leverage', 10):g}")
            A(f"  полнота модели: {s.get('account_model_n', 0)}/{s['closed']} сделок; "
              f"без геометрии {s.get('account_model_missing', 0)}; "
              f"макс. серия убытков {s.get('max_loss_streak', 0)}")
            A(f"  контроль legacy-size: {s['total_r']:+.2f}R "
              f"(не показывается клиенту)")
            _l, _sh = s.get("long") or {}, s.get("short") or {}
            A(f"  LONG  n={_l.get('total', 0)} WR={_l.get('win_rate', 0)}% R={_l.get('total_r', 0)}")
            A(f"  SHORT n={_sh.get('total', 0)} WR={_sh.get('win_rate', 0)}% R={_sh.get('total_r', 0)}")
            A("")

        A("## ПОСЛЕДНИЙ СКАН PROFIT-FIRST X-PERP")
        try:
            _scan = json.loads(get_bot_state("crypto_scan_audit") or "{}")
            if _scan:
                A(f"  время UTC: {datetime.fromtimestamp(float(_scan.get('ts') or 0), timezone.utc):%Y-%m-%d %H:%M:%S}")
                A(f"  итог: {_scan.get('result', 'unknown')}")
                A(f"  инструменты: доступно {_scan.get('available_instruments', 0)}, "
                  f"целей {_scan.get('targets', 0)}, загружено {_scan.get('fetched', 0)}")
                A(f"  история инструмента: минимум {_scan.get('minimum_symbol_bars', 0)}, "
                  f"нужно {REQUIRED_SYMBOL_HISTORY_BARS}; "
                  f"BTC {_scan.get('btc_history_bars', 0)}, нужно {REQUIRED_BTC_HISTORY_BARS}")
                _sa = _scan.get("strategy") or {}
                if "weak_long_impulse_candidates" in _sa:
                    A("  Слабый импульс лонга, пробный фильтр: "
                      f"{_sa['weak_long_impulse_candidates']} кандидатов за скан")
                A(f"  проверено моделью: {_sa.get('symbols_evaluated', 0)}; "
                  f"семейных сетапов {_sa.get('family_signals', 0)}; "
                  f"сырых кандидатов {_scan.get('raw_setups', 0)}; "
                  f"к публикации {_scan.get('publish_candidates', 0)}; "
                  f"отправлено {_scan.get('published', 0)}")
                A(f"  итог по инструментам: {json.dumps(_sa.get('results') or {}, ensure_ascii=False, sort_keys=True)}")
                A(f"  причины фильтра модели: {json.dumps(_sa.get('rejected') or {}, ensure_ascii=False, sort_keys=True)}")
                A(f"  причины портфеля: {json.dumps(_scan.get('portfolio_rejects') or {}, ensure_ascii=False, sort_keys=True)}")
            else:
                A("  данных ещё нет после запуска этой версии")
        except Exception as _scan_exc:
            A(f"  ошибка чтения аудита: {_scan_exc}")
        A("")

        A(f"## СТАКАН В МОМЕНТ РЕШЕНИЯ ({window_label})")
        try:
            _books = get_book_factor_stats(since_ts)
            _total = int(_books.get("total") or 0)
            _sampled = int(_books.get("sampled") or 0)
            _coverage = 100 * _sampled / _total if _total else 0.0
            A(f"  покрытие: {_sampled}/{_total} ({_coverage:.1f}%); "
              f"типы {json.dumps(_books.get('kinds') or {}, ensure_ascii=False, sort_keys=True)}")
            for _key, _title in (("positive", "прибыльные"),
                                 ("negative", "убыточные"),
                                 ("flat", "нулевые")):
                _b = _books.get(_key) or {}
                if not _b.get("n"):
                    A(f"  {_title}: данных пока нет")
                    continue
                A(f"  {_title}: n={_b['n']} · медиана спреда "
                  f"{_b['median_spread_bps']:.2f} бп · глубина "
                  f"${_b['median_depth_usd']:,.0f} · дисбаланс по направлению "
                  f"{_b['median_directional_imbalance']:+.3f} · "
                  f"средний итог {_b['mean_net_r']:+.3f}R")
            if int((_books.get("resolved") or {}).get("n") or 0) < 30:
                A("  выборка меньше 30 исходов: это диагностика, торговый фильтр ещё не разрешён")
        except Exception as _book_exc:
            A(f"  ошибка расчёта: {_book_exc}")
        A("")

        # 2. Claude approval rate + accuracy
        A(f"## КЛОД: ТОЧНОСТЬ И ДОЛЯ ОДОБРЕНИЙ ({window_label})")
        acc = get_setup_accuracy(since_ts)
        _s, _r = acc.get("sent") or {}, acc.get("rejected") or {}
        _tot = (_s.get("n") or 0) + (_r.get("n") or 0)
        if _tot:
            A(f"  одобрил и отправлено: {_s.get('n', 0)}  отклонил: {_r.get('n', 0)}  "
              f"доля одобрений: {(_s.get('n', 0) / _tot * 100):.0f}%")
            # get_setup_accuracy returns tp1_pct, not tp1_rate — the latter is
            # get_stats()'s key. Reading the wrong name made all three of these
            # lines print 0% / 0% / +0пп regardless of the data (seen 2026-08-07
            # against 21 sent setups of which 18 really reached TP1).
            A(f"  TP1 у отправленных: {_s.get('tp1_pct', 0):.0f}%")
            A(f"  TP1 у отклонённых:  {_r.get('tp1_pct', 0):.0f}%")
            A(f"  разрыв (больше = лучше отбирает): "
              f"{(_s.get('tp1_pct', 0) - _r.get('tp1_pct', 0)):+.0f}пп")
            A(f"  зеркало отклонённых: {_r.get('mirror_r', 0):+.1f}R (n={_r.get('n', 0)})")
        else:
            A("  данных нет")
        A("")

        # 3. Stop nature — the key test of the close-confirmed stop
        A("## ПРИРОДА СТОПОВ (X-Perp фитиль vs реальный разворот)")
        A("  close-стоп включён 2026-07-26 — сравнивать до/после этой даты.")
        _wick_blocks = [(window_label, since_ts)]
        if since_ts < since7 - 43200:      # same duplicate guard as the block above
            _wick_blocks.insert(0, ("последние 7 дней", since7))
        for label, cut in _wick_blocks:
            w = get_sl_wick_stats(cut)
            if w["n"]:
                A(f"  {label}: стопов {w['n']}  "
                  f"X-Perp шум {w['xperp_only']} ({w['xperp_only_pct']:.0f}%)  "
                  f"реальный разворот {w['confirmed']}")
            else:
                A(f"  {label}: данных нет")
        A("")

        # 4. Caps
        if ZONE_WATCH_ENABLED:
            _w = watch_stats(since_ts)
            A(f"## ОЖИДАНИЕ ЗОНЫ ({window_label})")
            A(f"  дождались входа: {_w['published']}   не дождались: {_w['expired']}"
              f"   ждут сейчас: {_w['watching']}")
            A(f"  доля исполнения: {_w['fill_pct']:.0f}%   "
              f"среднее ожидание: {_w['avg_wait_min']:.0f} мин")
            A("  _Не дождались = цена не вернулась в зону за отведённое время._")
            A("  _По бектесту ждать выгоднее, чем догонять: та же прибыль на сделку,_")
            A("  _но сделок в 2.5 раза больше. Эта строка проверяет это вживую._")
            A("")

        A(f"## ВЛИЯНИЕ ЛИМИТОВ ({window_label})")
        _caps = get_cap_impact_stats(since_ts) or {}
        for code, title in (("dir_cap", f"лимит одной стороны ({MAX_SAME_DIRECTION_POSITIONS})"),
                            ("scan_cap", f"лимит {VENUE_MAX_SIGNALS_PER_SCAN} за скан"),
                            ("hour_cap", "лимит 2 сигнала за скользящий час"),
                            ("cooldown", f"повтор того же направления (<{SIGNAL_COOLDOWN_HOURS:g}ч)"),
                            ("send_failed", "⚠️ СБОЙ ОТПРАВКИ (баг, не лимит — должно быть 0)"),
                            ("stale_entry", "🏃 цена ушла из зоны до публикации"),
                            ("wide_spread", f"📏 широкий спред (>{SPREAD_MAX_BPS:.0f}бп)")):
            st = _caps.get(code) or {}
            if st.get("n"):
                A(f"  {title}: срезано {st['n']}  "
                  f"дошли бы до TP1 {st['reached_tp1']} ({st['tp1_pct']:.0f}%)  "
                  f"в стоп {st['sl']} ({st['sl_pct']:.0f}%)  итог {st['saved_r']:+.1f}R")
            else:
                A(f"  {title}: не срабатывал")
        A("")
        A(f"## РЕАКЦИЯ КЛОДА НА ПЕРЕКОС КНИГИ ({window_label})")
        sk = get_skew_response_stats(since_ts)
        if sk:
            for b in sk:
                A(f"  открыто {b['bucket']}: одобрил {b['approve_pct']:.0f}% из {b['n']}  "
                  f"(TP1 {b['tp1_pct']:.0f}%, закрыто {b['resolved']})")
        else:
            A("  данных нет")
        A("")

        # 5. Filter variants
        A(f"## ТЕСТ ФИЛЬТРОВ — {len(VARIANTS)} ВАРИАНТОВ ({window_label})")
        vrows = get_variant_rows(since_ts)
        if vrows:
            A(f"  всего размеченных сетапов: {len(vrows)} "
              f"(shadow: {sum(1 for r in vrows if r.get('source') == 'shadow')})")
            for code, (lbl, _p, _m) in VARIANTS.items():
                sub = [r for r in vrows if code in (r.get("variants") or "").split(",")]
                if not sub:
                    continue
                def _appr(r):
                    return str(r.get("decision") or "").upper() in ("LONG", "SHORT")
                ok  = [r for r in sub if _appr(r)]
                rej = [r for r in sub if not _appr(r)]
                def _t(x):
                    return (sum(1 for r in x if r.get("reached_tp1")) / len(x) * 100) if x else 0.0
                gap = (_t(ok) - _t(rej)) if (ok and rej) else None
                A(f"  {code} {lbl}: n={len(sub)} "
                  f"(одобр {len(ok)} TP1 {_t(ok):.0f}% / откл {len(rej)} TP1 {_t(rej):.0f}%)"
                  + (f" разрыв {gap:+.0f}пп" if gap is not None else ""))
        else:
            A("  данных нет")
        A("")
        A("## КОНФИГ НА МОМЕНТ ОТЧЁТА")
        A(f"  MTF_MIN_SCORE={MTF_MIN_SCORE}  SHADOW_MIN_SCORE={SHADOW_MIN_SCORE}")
        A(f"  STOP_CLOSE_CONFIRM={STOP_CLOSE_CONFIRM}  BACKSTOP_R={STOP_EXCHANGE_BACKSTOP_R}")
        A("  РЕШЕНИЕ: только замороженный X-Perp router; нейросеть не участвует")
        A(f"  MAX_SAME_DIRECTION_POSITIONS={MAX_SAME_DIRECTION_POSITIONS}  "
          f"TP1_R_MULT={TP1_R_MULT}")

        # Publish latency is what drags the fill away from the entry zone, and
        # entry drift is the largest single cost in this book. The per-scan
        # breakdown is logged, but the log is not reachable from where this is
        # analysed, so it is surfaced here as well.
        # The model keeps the FULL position past TP1 (TP1_CLOSE_FRAC=0). A trader
        # whose own tp1_close_pct is non-zero banks part of it instead, so their
        # live results are not the ones any backtest figure describes. Surface it
        # rather than let the two quietly disagree.
        A("## TP1")
        try:
            from src.db import at_get_active_traders
            traders = at_get_active_traders() or []
            configured = sorted({float(t.get("tp1_close_pct") or 0) for t in traders})
            A(f"  Активных автотрейдеров: {len(traders)}")
            if configured:
                A("  Пользовательские настройки фиксации: "
                  + ", ".join(f"{value:g}%" for value in configured))
            A("  Доля фиксации модели по каждому сигналу указана в CSV "
              "(strategy_tp1_close_frac).")
        except Exception as exc:
            A(f"  Не удалось прочитать настройки: {exc}")
        A("")

        A("## ЗАДЕРЖКА ПУБЛИКАЦИИ (последние сканы)")
        try:
            _phs = json.loads(get_bot_state("scan_phase_ms") or "[]")
            # Every scan is timed, whether or not it published: the phases are
            # the same either way, and dropping the quiet ones threw away all
            # the data on the bot that signals least often.
            if _phs:
                def _med(k):
                    # Only rows that CARRY the key. Records written before a
                    # phase existed read as 0.0 through `or 0` and drag the
                    # median toward zero -- which is how 'свечи 0.0с' appeared
                    # next to an unchanged 45.6s parse and looked like the
                    # fetch was free.
                    v = sorted(float(r[k]) for r in _phs
                               if r.get(k) is not None)
                    return v[len(v) // 2] if v else 0.0
                _sent = sum(1 for r in _phs if r.get("sent"))
                A(f"  сканов записано: {len(_phs)} (с сигналами {_sent})")
                _fs = sum(int(r.get('fund_skip') or 0) for r in _phs)
                if _fs:
                    A(f"  гейт фандинга отказал: {_fs} сетапов за {len(_phs)} сканов")
                A(f"  медиана: свечи {_med('fetch'):.1f}с, разбор {_med('smc'):.1f}с, "
                  f"Клод {_med('light'):.1f}с, "
                  f"отправка {_med('send'):.1f}с, ВСЕГО {_med('total'):.1f}с")
                _w = max(_phs, key=lambda r: float(r.get("total") or 0))
                A(f"  худший скан: {_w.get('total')}с "
                  f"(разбор {_w.get('smc')}с, Клод {_w.get('light')}с, отправка {_w.get('send')}с)")
            else:
                A("  данных нет (нужен хотя бы один скан с сигналом)")
        except Exception as _phe:
            A(f"  ошибка чтения: {_phe}")
        A("")

        report = "\n".join(L)
        if message_id:
            _edit_admin_text(chat_id, message_id,
                             f"📦 *Полный отчёт* — {window_label}\n"
                             "Отправляю отчёт и таблицы для анализа.", _KB_ANALYTICS)

        import csv as _csv, io as _io
        stamp = datetime.now(rz).strftime("%Y%m%d")
        files = [("отчёт", f"bot_report_{stamp}.txt", report.encode("utf-8"))]
        for name, rows in (("setups", get_all_setups_since(since_ts)),
                           ("signals", get_all_signals_since(since_ts))):
            if not rows:
                continue
            buf = _io.StringIO()
            w = _csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
            files.append((name, f"{name}_{stamp}.csv", buf.getvalue().encode("utf-8")))
        for lbl, fn, blob in files:
            try:
                _requests.post(
                    f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendDocument",
                    data={"chat_id": chat_id, "caption": f"📦 {lbl} — {window_label}"},
                    files={"document": (fn, blob)}, timeout=45,
                )
            except Exception as e:
                log.warning(f"full report send failed ({lbl}): {e}")
    except Exception as e:
        log.warning(f"full report failed: {e}")
        _send_admin_text(chat_id, f"❌ Ошибка отчёта: {e}", _KB_ANALYTICS)


def _send_setups_for_date(chat_id, date_input: str):
    """Look up setup history for date_input and send it (with a plain-text
    Markdown fallback inside _send_admin_text). Always replies."""
    back_kb = {"inline_keyboard": [[
        {"text": "📅 Другая дата", "callback_data": "adm_setups_date"},
        {"text": "« Назад",        "callback_data": _sec_back_cb(chat_id)},
    ]]}
    try:
        rows = get_setups_by_date(date_input)
        if rows is None or (not rows and date_input):
            _send_admin_text(
                chat_id,
                f"📅 Нет сетапов за *{date_input}* или неверный формат.\nФормат: `10.06` или `10.06.2026`",
                back_kb,
            )
        else:
            text, total_pages = _format_setups_page(rows, date_input, 0)
            kb = {"inline_keyboard": _setups_kb(chat_id, date_input, 0, total_pages)}
            _send_admin_text(chat_id, text, kb)
    except Exception as e:
        log.warning(f"setups date '{date_input}' failed: {e}")
        _send_admin_text(chat_id, f"Ошибка при загрузке сетапов за {date_input}.", back_kb)

# Last scan summary — populated by run_scan(), shown in 📊 Фильтры panel.
_last_scan_stats: dict = {
    "coins": 0, "setups": 0, "fresh": 0, "enriched": 0, "sent": 0, "ts": 0.0
}

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Flask (keeps Render dyno alive) ──────────────────────────────────────────
app = Flask(__name__)
autotrader._shared_capacity.initialize(app)
from src.trade_audit_api import register_trade_audit_api
register_trade_audit_api(app,os.getenv('SHARED_CAPACITY_TOKEN'))
ADMIN_PANEL_IMAGE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assets",
    "tusa_crypto_banner.png",
)


@app.route("/")
def health():
    return f"Crypto Signal Bot is running ({DEPLOYMENT_MODE}).", 200


def _crypto_scan_status_text() -> str:
    def _counts(value) -> str:
        rows = {
            str(key): int(count)
            for key, count in (value or {}).items()
            if int(count or 0)
        }
        return (json.dumps(rows, ensure_ascii=False, sort_keys=True)
                if rows else "нет")

    try:
        row = json.loads(get_bot_state("crypto_scan_audit") or "{}")
        if not row:
            return "Последний скан: данных ещё нет"
        result_names = {
            "published": "сигнал опубликован",
            "no_candidate_passed": "рынок проверен, сетапов нет",
            "qualified_but_not_published": "сетап отфильтрован портфелем",
            "waiting_fresh_bar": "ожидание следующей закрытой 15m свечи",
            "weekend": "пауза на выходных",
            "outside_trading_hours": "вне торговых часов",
            "filter_disabled": "фильтр отключён настройкой",
            "daily_loss_pause": "пауза после серии убытков",
            "btc_instrument_unavailable": "контракт BTC недоступен",
            "btc_history_unavailable": "история BTC недоступна",
        }
        current_age = max(
            0, int((time.time() - float(row.get("ts") or 0)) / 60))
        prefix = "Последний скан"
        if row.get("result") == "waiting_fresh_bar":
            stale = int((row.get("portfolio_rejects") or {}).get(
                "stale_bar") or 0)
            prefix = (
                f"Последний цикл: {current_age} мин назад · "
                f"ожидание свежей 15m свечи · старых баров {stale}\n"
                "Последнее решение")
            decision = json.loads(
                get_bot_state("crypto_decision_audit") or "{}")
            if decision:
                row = decision
            else:
                result = result_names["waiting_fresh_bar"]
                return f"{prefix}: данных ещё нет · {result}"
        age_minutes = max(
            0, int((time.time() - float(row.get("ts") or 0)) / 60))
        result = result_names.get(
            str(row.get("result")), str(row.get("result") or "неизвестно"))
        if row.get("result") == "daily_loss_pause" and row.get("loss_pause_streak"):
            result += f" · порог {int(row['loss_pause_streak'])} стопа подряд"
            observed = float(row.get("ts") or 0)
            if observed > 0:
                reset = (int(observed) // 86400 + 1) * 86400
                if time.time() < reset:
                    reset_text = datetime.fromtimestamp(reset, timezone.utc).strftime("%d.%m %H:%M UTC")
                    result += f" · пересчёт серии с {reset_text}"
                else:
                    result += " · начался новый день UTC, серия проверится на следующем скане"
            if row.get("strategy", {}).get("symbols_evaluated"):
                result += f" · теневых сетапов за скан {row.get('pause_observed', 0)}"
        strategy = row.get("strategy") or {}
        timing = ""
        if row.get("entry_bar") and row.get("scan_started_at"):
            delay = float(row["scan_started_at"]) - float(row["entry_bar"])
            duration = float(row["ts"]) - float(row["scan_started_at"])
            phase = "ранний" if row.get("early") else "обычный"
            timing = f" · {phase} проход +{delay:.1f} с, занял {duration:.1f} с"
        return (
            f"{prefix}: {age_minutes} мин назад · {result}{timing}\n"
            f"Данные: {int(row.get('fetched') or 0)}/{int(row.get('targets') or 0)} "
            f"инструментов · семейных сетапов "
            f"{int(strategy.get('family_signals') or 0)} · "
            f"production {int(row.get('raw_setups') or 0)} · "
            f"research 2R {int(strategy.get('silent_2r_candidates') or 0)} · "
            f"к публикации {int(row.get('publish_candidates') or 0)} · "
            f"отправлено {int(row.get('published') or 0)}\n"
            f"Модель: итог {_counts(strategy.get('results'))} · "
            f"отсев {_counts(strategy.get('rejected'))}\n"
            f"Портфель: до публикации "
            f"{_counts(row.get('portfolio_rejects'))} · на публикации "
            f"{_counts(row.get('publish_rejects'))}"
        )
    except Exception:
        return "Последний скан: аудит временно недоступен"


@app.route("/status")
def status():
    deploy_sha = (os.getenv("RAILWAY_GIT_COMMIT_SHA")
                  or os.getenv("GIT_COMMIT_SHA") or "unknown")[:8]
    from src.db import (countertrend_wick_shadow_outcomes, get_breakout_exit_counts, get_rpi_entry_counts,
                        get_swap_entry_counts, get_tp1_volume_forward_stats)

    try:
        tp1 = get_tp1_volume_forward_stats(since=1794009600)
        tp1_status = (
            f"TP1 next-open shadow: {tp1['n']} closed, "
            f"{tp1['weak_volume_banks']} adjusted, "
            f"{tp1['baseline_return_pct']:+.2f}% baseline / "
            f"{tp1['candidate_return_pct']:+.2f}% volume only / "
            f"{tp1['continuation_return_pct']:+.2f}% volume + continuation "
            f"({tp1['continuation_banks']} adjusted). "
        )
    except Exception:
        tp1_status = "TP1 next-open shadow: unavailable. "
    try:
        wick = countertrend_wick_shadow_outcomes(time.time() - 30 * 86400)
        kept, skipped = wick["kept"], wick["would_skip"]
        eligible = wick["flagged_by_eligibility"]["eligible"]
        paper = wick["flagged_by_eligibility"]["paper"]
        wick_status = (f"Свеча против BTC · модель сигналов до затрат. "
                       f"Без флага закрыто {kept['resolved']}/{kept['observed']} ({kept['total_r']:+.2f}R). "
                       f"С флагом закрыто {skipped['resolved']}/{skipped['observed']} ({skipped['total_r']:+.2f}R), "
                       f"из них допуск к автоторгам {eligible['resolved']}/{eligible['observed']} "
                       f"({eligible['total_r']:+.2f}R), PAPER {paper['resolved']}/{paper['observed']} "
                       f"({paper['total_r']:+.2f}R). ")
    except Exception:
        wick_status = "Countertrend wick shadow: unavailable. "
    try:
        pause = loss_pause_research_summary(time.time() - 30 * 86400)
        pause_status = (f"Loss-pause shadow: {pause['observed']} setups, {pause['with_book']} books, "
                        f"{pause['priced']} modeled closes ({pause['total_r']:+.2f}R), "
                        f"{pause['unpriced']} unpriced. ")
    except Exception:
        pause_status = "Loss-pause shadow: unavailable. "
    try:
        breakout = breakout_publication_outcomes(time.time() - 30 * 86400)
        outside = breakout["outside"]
        across = breakout["across_boundary"]
        inside = breakout["back_inside"]
        breakout_status = (
            f"Пробой по стакану · аудит перед публикацией: "
            f"весь стакан за уровнем {outside['closed']}/{outside['observed']} закрыто, "
            f"{outside['stops']} стопов ({outside['gross_r']:+.2f}R до затрат); "
            f"спред пересекает уровень {across['closed']}/{across['observed']} закрыто, "
            f"{across['stops']} стопов ({across['gross_r']:+.2f}R до затрат); "
            f"внутри {inside['closed']}/{inside['observed']} закрыто, "
            f"{inside['stops']} стопов ({inside['gross_r']:+.2f}R до затрат). "
        )
    except Exception:
        breakout_status = "Пробой по стакану · аудит временно недоступен. "
    try:
        counts = get_rpi_entry_counts(time.time() - 30 * 86400)
        checked = sum(row[0] for row in counts.values())
        rescued = sum(row[1] for row in counts.values())
        rpi_status = f"RPI shadow, 30 days: {checked} checked, {rescued} passed only with RPI. "
    except Exception:
        rpi_status = "RPI shadow: unavailable. "
    try:
        checked, rescued = get_swap_entry_counts(time.time() - 30 * 86400)
        swap_status = f"SWAP shadow, 30 days: {checked} checked, {rescued} passed only on SWAP. "
    except Exception:
        swap_status = "SWAP shadow: unavailable. "
    try:
        checked, quoted, closed = get_breakout_exit_counts(time.time() - 30 * 86400)
        breakout_exit_status = (f"Ранний выход из пробоя · PAPER: {checked} проверок, {quoted} котировок выхода, "
                                f"у {closed} из них подтверждён исход реальной позиции. ")
    except Exception:
        breakout_exit_status = "Ранний выход из пробоя · PAPER: отчёт недоступен. "
    return (f"Mode: {DEPLOYMENT_MODE}. Strategy: audited direct-venue router. "
            f"Build: {deploy_sha}. "
            f"Execution: {_execution_state_text()}. "
            f"Scanning every {SCAN_INTERVAL_MINUTES} min. "
            f"Max entry delay: {_MAX_VENUE_ENTRY_DELAY_SEC}s. "
            "Entry contract: forming 15m open model / current X-Perp market. "
            f"Max signals/scan: {VENUE_MAX_SIGNALS_PER_SCAN}. "
            f"Shared account cap: {AUTOTRADE_MAX_ACCOUNT_POSITIONS} positions / "
            f"{100 * AUTOTRADE_MAX_ACCOUNT_MARGIN_FRACTION:g}% margin / "
            f"{AUTOTRADE_ACCOUNT_WRITER_COUNT} writers. "
            f"{autotrader._shared_capacity.status_text()} "
            f"Persistent intent storage: {autotrader._shared_capacity.persistent_storage_ready()}. "
            f"Signal cache: {len(_signal_cache)} entries. "
            f"{tp1_status}{wick_status}{pause_status}{breakout_status}{rpi_status}{swap_status}{breakout_exit_status}"
            f"{_crypto_filter_results().replace(chr(10), ' | ')}. "
            f"{_crypto_scan_status_text().replace(chr(10), ' | ')}"), 200


# ── Admin panel helpers ───────────────────────────────────────────────────────

# Persistent Telegram menu for the forward paper test.
_USER_KB = {
    "keyboard": [
        [{"text": "📋 Открытые сделки"}, {"text": "📈 Результаты"}],
        [{"text": "🤖 Автотрейдинг"}],
        [{"text": "🛡 Режим"}, {"text": "❓ Помощь"}],
    ],
    "resize_keyboard": True, "is_persistent": True,
}
_ADMIN_KB = {
    "keyboard": [
        [{"text": "🛠 Админ панель"}],
        [{"text": "📋 Открытые сделки"}, {"text": "📈 Результаты"}],
        [{"text": "🤖 Автотрейдинг"}],
        [{"text": "🛡 Режим"}, {"text": "❓ Помощь"}],
    ],
    "resize_keyboard": True, "is_persistent": True,
}
_GROUP_KB = {
    "keyboard": [
        [{"text": "📋 Открытые сделки"}, {"text": "📈 Результаты"}],
        [{"text": "🛡 Режим"}, {"text": "❓ Помощь"}],
    ],
    "resize_keyboard": True, "is_persistent": True,
}
_GROUP_ADMIN_KB = {
    "keyboard": [
        [{"text": "🛠 Админ панель"}],
        [{"text": "📋 Открытые сделки"}, {"text": "📈 Результаты"}],
        [{"text": "🛡 Режим"}, {"text": "❓ Помощь"}],
    ],
    "resize_keyboard": True, "is_persistent": True,
}

_ADMIN_KEYBOARD = {"inline_keyboard": [
    [{"text": "📊 Сигналы и сделки", "callback_data": "adm_sec_trading"},
     {"text": "🧩 Стратегия", "callback_data": "adm_sec_settings"}],
    [{"text": "📈 Аналитика", "callback_data": "adm_sec_analytics"},
     {"text": "👥 Люди", "callback_data": "adm_sec_people"}],
]}
_BACK_ROW = [{"text": "« Назад", "callback_data": "adm_back"}]
_KB_TRADING = {"inline_keyboard": [
    [{"text": "📊 Статистика", "callback_data": "adm_stats"},
     {"text": "📋 Сделки", "callback_data": "adm_open"}],
    [{"text": "🔍 Проверка сигналов", "callback_data": "adm_setups"}],
    _BACK_ROW,
]}

def _kb_settings():
    return {"inline_keyboard": [
        [{"text": "🧩 Активная стратегия", "callback_data": "adm_shadow_status"}],
        [{"text": "🩺 Проверка сервисов", "callback_data": "adm_health"}],
        _BACK_ROW,
    ]}

_KB_ANALYTICS = {"inline_keyboard": [
    [{"text": "🏆 Топ тикеров", "callback_data": "adm_top"},
     {"text": "💀 Худшие тикеры", "callback_data": "adm_worst"}],
    [{"text": "📦 Полный аудит", "callback_data": "adm_fullreport"}],
    _BACK_ROW,
]}
_KB_PEOPLE = {"inline_keyboard": [
    [{"text": "👥 Пользователи", "callback_data": "adm_users"},
     {"text": "👮 Админы", "callback_data": "adm_admins"}],
    _BACK_ROW,
]}


def _send_persistent_menu(chat_id: int, is_admin: bool = False, is_dm: bool = True):
    """Send the persistent bottom-bar keyboard. Admins get extra admin button
    everywhere; groups never get the DM-only autotrade button."""
    if is_dm:
        kb = _ADMIN_KB if is_admin else _USER_KB
    else:
        kb = _GROUP_ADMIN_KB if is_admin else _GROUP_KB
    text = ("✅ *Меню готово*\nВыберите нужный раздел. Админ-панель доступна."
            if is_admin else
            "✅ *Меню готово*\nВыберите нужный раздел кнопками внизу.")
    try:
        _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown",
                  "reply_markup": kb},
            timeout=10,
        )
    except Exception as e:
        log.warning(f"_send_persistent_menu failed: {e}")


def _panel_message_key(chat_id: int, message_id: int):
    if chat_id is None or message_id is None:
        return None
    try:
        return (str(chat_id), int(message_id))
    except (TypeError, ValueError):
        return None


def _mark_photo_panel_message(chat_id: int, message_id: int):
    key = _panel_message_key(chat_id, message_id)
    if key:
        _photo_panel_messages.add(key)


def _send_admin_text(chat_id: int, text: str, reply_markup: dict):
    resp = _requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
        json={
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "Markdown",
            "reply_markup": reply_markup,
        },
        timeout=10,
    )
    # Markdown parse failures return 400 and silently drop the message. Retry as
    # plain text so the admin always gets a reply (e.g. a setup reason with an
    # unbalanced `*`/`_`/backtick that slipped past escaping).
    if resp.status_code != 200 and "parse" in _telegram_error(resp).lower():
        resp = _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": chat_id, "text": text, "reply_markup": reply_markup},
            timeout=10,
        )
    return resp


def _clear_inline_keyboard(chat_id: int, message_id: int):
    try:
        _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/editMessageReplyMarkup",
            json={
                "chat_id": chat_id,
                "message_id": message_id,
                "reply_markup": {"inline_keyboard": []},
            },
            timeout=5,
        )
    except Exception as e:
        log.warning(f"_clear_inline_keyboard failed: {e}")


def _telegram_error(resp) -> str:
    try:
        return str(resp.json().get("description", ""))
    except Exception:
        return getattr(resp, "text", "") or ""


def _should_send_replacement(desc: str) -> bool:
    desc = (desc or "").lower()
    return (
        "no text in the message" in desc
        or "message is not a text message" in desc
        or "message can't be edited" in desc
        or "message to edit not found" in desc
    )


def _edit_admin_text(chat_id: int, message_id: int, text: str, reply_markup: dict):
    key = _panel_message_key(chat_id, message_id)
    if key in _photo_panel_messages:
        _clear_inline_keyboard(chat_id, message_id)
        return _send_admin_text(chat_id, text, reply_markup)

    resp = _requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/editMessageText",
        json={
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "parse_mode": "Markdown",
            "reply_markup": reply_markup,
        },
        timeout=10,
    )
    if resp.status_code == 200:
        return resp

    desc = _telegram_error(resp)
    if "message is not modified" in desc.lower():
        return resp

    # Markdown parse failure on edit (e.g. a setup reason with an unbalanced
    # `/[/_/* that slipped past escaping) — retry the SAME edit as plain text so
    # the button never appears dead. Without this the panel silently stops working.
    if "parse" in desc.lower():
        resp = _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/editMessageText",
            json={
                "chat_id": chat_id,
                "message_id": message_id,
                "text": text,
                "reply_markup": reply_markup,
            },
            timeout=10,
        )
        if resp.status_code == 200:
            return resp
        desc = _telegram_error(resp)

    if _should_send_replacement(desc):
        _clear_inline_keyboard(chat_id, message_id)
        return _send_admin_text(chat_id, text, reply_markup)

    log.warning(f"_edit_admin_text failed: {resp.status_code} {desc}")
    return resp


def _send_keyboard(chat_id: int, text: str):
    """Send message with admin inline keyboard."""
    try:
        if os.path.exists(ADMIN_PANEL_IMAGE_PATH):
            with open(ADMIN_PANEL_IMAGE_PATH, "rb") as photo:
                resp = _requests.post(
                    f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto",
                    data={"chat_id": chat_id},
                    files={"photo": photo},
                    timeout=10,
                )
            if resp.status_code != 200:
                log.warning(f"admin banner send failed: {resp.status_code} {_telegram_error(resp)}")

        _send_admin_text(chat_id, text, _ADMIN_KEYBOARD)
    except Exception as e:
        log.warning(f"_send_keyboard failed: {e}")


def _answer_callback(callback_id: str, text: str = ""):
    """Acknowledge a button press (stops Telegram spinner)."""
    try:
        _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/answerCallbackQuery",
            json={"callback_query_id": callback_id, "text": text},
            timeout=5,
        )
    except Exception:
        pass


def _format_open_signal(s: dict) -> str:
    """One-liner display for an open signal with live price, nearest TP and SL."""
    import time as _t
    age_h = round((_t.time() - s["opened_at"]) / 3600, 1)
    icon  = "🟡" if s["status"] == "TP1_PARTIAL" else "🟢"
    entry = float(s["entry_price"])
    tp1   = float(s["tp1"])
    tp2   = float(s["tp2"])
    sl    = float(s["sl"])
    direction = s["direction"]

    # Nearest TP depends on status
    nearest_tp    = tp2 if s["status"] == "TP1_PARTIAL" else tp1
    nearest_label = "TP2" if s["status"] == "TP1_PARTIAL" else "TP1"

    # Live price: use cached value from last 1-min monitor run (no extra API call).
    # Falls back to a fresh OKX request only if cache is empty (bot just started).
    cur = _last_prices.get(s["symbol"]) or get_current_price(s["symbol"])
    if cur and entry:
        pct   = (cur - entry) / entry * 100
        arrow = "📈" if direction == "LONG" else "📉"
        # positive pnl means price moved in our favour
        pnl   = pct if direction == "LONG" else -pct
        pnl_s = f"+{pnl:.2f}%" if pnl >= 0 else f"{pnl:.2f}%"
        price_line = (
            f"{arrow} Сейчас: `{_format_price(cur)}`  ·  по сигналу {pnl_s}\n"
            f"🎯 Следующая цель {nearest_label}: `{_format_price(nearest_tp)}`\n"
            f"🛑 Стоп: `{_format_price(sl)}`")
    else:
        price_line = (
            f"🎯 Следующая цель {nearest_label}: `{_format_price(nearest_tp)}`\n"
            f"🛑 Стоп: `{_format_price(sl)}`")

    direction_ru = "LONG · рост" if direction == "LONG" else "SHORT · снижение"
    header = (
        f"{icon} *{_disp_sym(s['symbol'])}*  ·  {direction_ru}\n"
        f"💰 Вход: `{_format_price(entry)}`  ·  в работе {age_h} ч")
    return f"{header}\n{price_line}"


# ── Deals journal: pagination + symbol search ─────────────────────────────────
_DEALS_PER_PAGE = 5
_DEAL_STATUS_ICON = {
    "OPEN": "🟢", "TP1_PARTIAL": "🟡", "TP2_HIT": "✅",
    "BREAKEVEN": "⚖️", "SL_HIT": "❌", "EXPIRED": "⏱",
    "TP1_EXPIRED": "⏱", "TP1_HIT": "✅", "TP1_TRAIL": "✅",
    "TP1_STOP": "🟠",
}


def _edit_with_keyboard(chat_id: int, message_id: int, text: str, kb_rows: list):
    """Edit a message with a custom inline keyboard (Markdown)."""
    try:
        _edit_admin_text(chat_id, message_id, text, {"inline_keyboard": kb_rows})
    except Exception as e:
        log.warning(f"_edit_with_keyboard failed: {e}")


def _render_deals_page(chat_id: int, message_id: int, page: int, symbol: str = None):
    """Render one page (5 deals) of the journal with delete + nav + search buttons."""
    per   = _DEALS_PER_PAGE
    total = get_signals_count(symbol)
    if total == 0:
        msg = (f"🗑 *Сделки по {_disp_sym(symbol)}*\n\nНет сделок." if symbol
               else "🗑 *Управление сделками*\n\nСделок в базе нет.")
        _edit_message(chat_id, message_id, msg)
        return

    pages  = (total + per - 1) // per
    page   = max(0, min(page, pages - 1))
    offset = page * per
    sigs   = get_signals_page(per, offset, symbol)
    _RIGA  = _riga_tz()

    title = f"🗑 *Сделки по {_disp_sym(symbol)}*" if symbol else "🗑 *Управление сделками*"
    lines = [f"{title}  (стр. {page + 1}/{pages}, всего {total})\n"]
    kb_rows = []
    for s in sigs:
        icon   = _DEAL_STATUS_ICON.get(s["status"], "•")
        opened = datetime.fromtimestamp(s["opened_at"], tz=_RIGA).strftime("%d.%m %H:%M")
        lines.append(
            f"{icon} `#{s['id']}` *{_disp_sym(s['symbol'])}* {s['direction']} "
            f"@ {s['entry_price']}  [{s['status']}]  {opened}"
        )
        kb_rows.append([{
            "text": f"🗑 Удалить #{s['id']} {_disp_sym(s['symbol'])} {s['direction']}",
            "callback_data": f"adm_del_sig_{s['id']}",
        }])

    # Nav row: ◀️ (prev) | 🔍 Поиск | ▶️ (next)
    def _pcb(p):
        return f"adm_dsym_{symbol}_p{p}" if symbol else f"adm_deals_p{p}"
    nav = []
    if page > 0:
        nav.append({"text": "◀️", "callback_data": _pcb(page - 1)})
    nav.append({"text": "🔍 Поиск", "callback_data": "adm_deals_search"})
    if page < pages - 1:
        nav.append({"text": "▶️", "callback_data": _pcb(page + 1)})
    kb_rows.append(nav)

    if symbol:
        kb_rows.append([{"text": "📋 Все сделки", "callback_data": "adm_deals_p0"}])
    kb_rows.append([{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}])

    _edit_with_keyboard(chat_id, message_id, "\n".join(lines), kb_rows)


def _render_deals_symbol_picker(chat_id: int, message_id: int):
    """Show all journal symbols as buttons; click → that symbol's deals."""
    symbols = get_distinct_signal_symbols()
    if not symbols:
        _edit_message(chat_id, message_id, "🔍 *Поиск*\n\nВ журнале нет монет.")
        return
    kb_rows, row = [], []
    for sym in symbols:
        row.append({"text": _disp_sym(sym), "callback_data": f"adm_dsym_{sym}_p0"})
        if len(row) == 3:
            kb_rows.append(row); row = []
    if row:
        kb_rows.append(row)
    kb_rows.append([{"text": "« Назад к сделкам", "callback_data": "adm_deals_p0"}])
    _edit_with_keyboard(
        chat_id, message_id,
        "🔍 *Поиск по монете*\nВыбери монету — покажу все её сделки:",
        kb_rows,
    )


def _render_manual_block_panel(chat_id: int, message_id: int):
    """Show manual block/unblock panel: active blocks + recently traded symbols."""
    _RIGA = _riga_tz()
    import time as _t

    # Active blocks (auto + manual)
    blocks = get_active_symbol_blocks()

    # Recently traded symbols (last 30 signals) — candidates to block
    recent_syms = get_distinct_signal_symbols()[:20]
    blocked_syms = {b["symbol"] for b in blocks}

    lines = ["🔒 *Ручная блокировка монет*\n"]
    kb_rows = []

    if blocks:
        lines.append("*Заблокированы сейчас:*")
        for b in blocks:
            # A "forever" block is stored as an expiry ~100 years out; printing
            # that as a 2126 date is noise, not information.
            _left_d = (b["blocked_until"] - _t.time()) / 86400
            until = ("навсегда" if _left_d > 365
                     else "до " + datetime.fromtimestamp(b["blocked_until"],
                                                         tz=_RIGA).strftime("%d.%m %H:%M"))
            lines.append(f"• *{_disp_sym(b['symbol'])}* {until}")
            kb_rows.append([{
                "text": f"✅ Разблок {_disp_sym(b['symbol'])}",
                "callback_data": f"adm_mb_unblock_{b['symbol']}",
            }])
    else:
        lines.append("_Нет активных блоков._")

    # Symbols not currently blocked → show as block buttons (3 per row)
    free_syms = [s for s in recent_syms if s not in blocked_syms]
    if free_syms:
        lines.append("\n*Монеты из журнала:*")
        row = []
        for sym in free_syms:
            row.append({"text": f"🚫 {_disp_sym(sym)}", "callback_data": f"adm_mb_block_{sym}"})
            if len(row) == 3:
                kb_rows.append(row); row = []
        if row:
            kb_rows.append(row)

    # Duration is chosen first and remembered for this chat, so both paths —
    # tapping a coin above and typing a symbol below — use the same setting.
    _d = _block_days.get(chat_id, 1)
    kb_rows.append([
        {"text": ("✅ " if _d == 1 else "") + "24ч",       "callback_data": "adm_mb_d_1"},
        {"text": ("✅ " if _d == 7 else "") + "7д",        "callback_data": "adm_mb_d_7"},
        {"text": ("✅ " if _d == 30 else "") + "30д",      "callback_data": "adm_mb_d_30"},
        {"text": ("✅ " if _d >= _BLOCK_FOREVER_DAYS else "") + "навсегда",
         "callback_data": "adm_mb_d_max"},
    ])
    lines.append(f"\n_Срок блокировки: *{_block_days_label(_d)}*. "
                 "Кнопка монеты и ручной ввод используют его._")
    kb_rows.append([{"text": "✏️ Ввести символ вручную", "callback_data": "adm_mb_input"}])
    kb_rows.append([{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}])

    _edit_with_keyboard(chat_id, message_id, "\n".join(lines), kb_rows)


def _edit_message(chat_id: int, message_id: int, text: str):
    """Edit a detail view and attach a back button to the chat's current
    section (not the top-level panel), so the admin stays where they were."""
    try:
        back = {"inline_keyboard": [[{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}]]}
        _edit_admin_text(chat_id, message_id, text, back)
    except Exception as e:
        log.warning(f"_edit_message failed: {e}")


_USERS_PER_PAGE = 10


def _render_users_page(chat_id: int, message_id: int, page: int, query: str = ""):
    """Render paginated users list with search support."""
    total = get_users_count(query)
    pages = max(1, (total + _USERS_PER_PAGE - 1) // _USERS_PER_PAGE)
    page  = max(0, min(page, pages - 1))
    users = get_all_users(limit=_USERS_PER_PAGE, offset=page * _USERS_PER_PAGE, query=query)

    title = f"👥 *Пользователи*" + (f" — поиск: `{query}`" if query else "")
    lines = [f"{title}  ({total} чел., стр. {page + 1}/{pages})\n"]
    for u in users:
        fn    = u.get("first_name") or ""
        ln    = u.get("last_name") or ""
        # Telegram usernames legally contain underscores and display names are
        # arbitrary user-controlled text, so both break legacy Markdown when
        # rendered bare — an odd number of underscores anywhere on the page
        # unbalances the whole message (see _esc in telegram_notifier).
        # Username goes in a code span: inside backticks legacy Markdown parses
        # nothing, so the handle survives verbatim and stays copyable.
        name  = _esc((fn + (" " + ln if ln else "")).strip()) or "—"
        uname = f"`@{u['username']}`" if u.get("username") else f"`{u['user_id']}`"
        last  = datetime.fromtimestamp(u["last_seen"], tz=_riga_tz()).strftime("%d.%m %H:%M")
        lines.append(f"• {name} {uname} — {last} ({u.get('message_count', 1)} сообщ.)")

    kb_rows = []
    # Pagination nav
    def _ucb(p, q): return f"adm_users_q_{q}_p{p}" if q else f"adm_users_p{p}"
    nav = []
    if page > 0:
        nav.append({"text": "◀️", "callback_data": _ucb(page - 1, query)})
    nav.append({"text": "🔍 Поиск", "callback_data": "adm_users_search"})
    if page < pages - 1:
        nav.append({"text": "▶️", "callback_data": _ucb(page + 1, query)})
    if nav:
        kb_rows.append(nav)
    if query:
        kb_rows.append([{"text": "❌ Сбросить поиск", "callback_data": "adm_users_p0"}])
    kb_rows.append([{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}])
    _edit_with_keyboard(chat_id, message_id, "\n".join(lines), kb_rows)


def _handle_admin_callback(callback_id: str, chat_id: int,
                           message_id: int, data: str, user_id: int = 0):
    """Dispatch inline-button presses for the admin panel."""
    if _admin_role(user_id) == "moderator" and not _moderator_may(data):
        _answer_callback(callback_id, "⛔ Недостаточно прав.")
        return

    # Block/unblock use delayed answer with confirmation text — skip default here
    _silent_cb = data.startswith("adm_mb_block_") or data.startswith("adm_mb_unblock_")
    if not _silent_cb:
        _answer_callback(callback_id)

    if data == "adm_shadow_status":
        _edit_admin_text(
            chat_id, message_id,
            "🧩 *АКТИВНАЯ СТРАТЕГИЯ*\n\n"
            f"Исполнение: *{_execution_state_text()}*\n"
            "Модель: замороженный 15m Profit-First HGB, повторная точная проверка\n"
            "Вход: по текущей рыночной цене\n"
            "Выход: 5% на 0.5R, 95% на 2R; стоп 1R\n"
            "Горизонт: 48 свечей по 15 минут\n"
            "Защитные ограничения: 2 входа/час, пауза после 3 SL за день\n"
            "Теневой challenger: после закрытия слабой TP1-свечи (<1.5x объёма) "
            "параллельно считаем рыночную фиксацию ещё 75%; базовый сигнал не меняется\n"
            "Готовность: *НЕ ПОДТВЕРЖДЕНА* — прежний forward-гейт отозван после "
            "проверки порядка TP1 → б/у → TP2\n"
            "Генеративная нейросеть: отключена от решения\n\n"
            "Все сигналы и исходы записываются для новой последовательной forward-проверки.",
            _kb_settings(),
        )
        return
    if DEPLOYMENT_MODE == "shadow" and (
            data == "adm_autotrade" or data.startswith("adm_at_")):
        _edit_admin_text(chat_id, message_id,
                         "🛡 *Теневой режим*\n\nРеальная торговля и старые AI-настройки отключены.",
                         _kb_settings())
        return

    if data in ("adm_sec_trading", "adm_sec_settings", "adm_sec_analytics", "adm_sec_people"):
        _admin_section[chat_id] = data

    if data == "adm_sec_trading":
        _edit_admin_text(chat_id, message_id, "📊 *Сигналы и сделки*\nВыберите раздел:", _KB_TRADING)

    elif data == "adm_sec_settings":
        _edit_admin_text(chat_id, message_id, "🔧 *Настройки*\nВыбери раздел:", _kb_settings())

    elif data == "adm_sec_analytics":
        _edit_admin_text(chat_id, message_id, "📊 *Аналитика*\nВыбери раздел:", _KB_ANALYTICS)

    elif data == "adm_sec_people":
        _edit_admin_text(chat_id, message_id, "👥 *Люди*\nВыбери раздел:", _KB_PEOPLE)

    elif data == "adm_stats":
        try:
            txt = _paper_results_text(user_id)
        except Exception as e:
            log.exception("Admin paper results failed")
            txt = f"Не удалось посчитать результаты: {e}"
        _edit_message(chat_id, message_id, txt)

    elif data == "adm_fullreport":
        _edit_admin_text(
            chat_id, message_id,
            "📦 *Полный аудит*\n\nС какой даты считать?\n"
            "_Настройки фильтров менялись — данные до и после смешивать нельзя, "
            "иначе цифры ни о чём._",
            {"inline_keyboard": [
                [{"text": f"⚙️ С {_CONFIG_CHANGE_LABEL} (новые фильтры)",
                  "callback_data": "adm_rep_cfg"}],
                [{"text": "7 дней",  "callback_data": "adm_rep_7"},
                 {"text": "30 дней", "callback_data": "adm_rep_30"}],
                [{"text": "📅 Своя дата", "callback_data": "adm_rep_date"},
                 {"text": "🗄 Всё время",  "callback_data": "adm_rep_all"}],
                [{"text": "« Назад", "callback_data": "adm_sec_analytics"}],
            ]},
        )

    elif data == "adm_rep_date":
        _pending_report_date[chat_id] = message_id
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={"chat_id": chat_id,
                      "text": "📅 С какой даты считать отчёт?\n"
                              "Формат: `26.07` или `26.07.2026`\n"
                              "Возьму всё, что есть с этой даты по сейчас.",
                      "parse_mode": "Markdown"},
                timeout=10,
            )
        except Exception as e:
            log.warning(f"report date prompt failed: {e}")

    elif data in ("adm_rep_cfg", "adm_rep_7", "adm_rep_30", "adm_rep_all"):
        _answer_callback(callback_id, "Собираю отчёт…")
        _since, _label = {
            "adm_rep_cfg": (_CONFIG_CHANGE_TS, f"с {_CONFIG_CHANGE_LABEL} (смена фильтров)"),
            "adm_rep_7":   (time.time() - 7 * 86400,  "последние 7 дней"),
            "adm_rep_30":  (time.time() - 30 * 86400, "последние 30 дней"),
            "adm_rep_all": (0.0, "всё время"),
        }[data]
        # Rolling presets must not span the 31.07 change; "all time" must.
        if data in ("adm_rep_7", "adm_rep_30"):
            _since, _label = _clamp_window(_since, _label,
                                           _CONFIG_CHANGE_TS, _CONFIG_CHANGE_LABEL)
        _build_and_send_report(chat_id, message_id, _since, _label)

    elif data == "adm_cap":
        try:
            # Clamped: the stale-entry / cap counters are only meaningful for
            # the current bot — the guard itself did not exist before 31.07.
            since30 = max(time.time() - 30 * 86400, _CONFIG_CHANGE_TS or 0.0)
            caps = get_cap_impact_stats(since30)
            skew = get_skew_response_stats(since30)

            lines = [f"🔗 *КАП КОРРЕЛЯЦИИ* (с {_CONFIG_CHANGE_LABEL})",
                     "_Сетапы, которые Клод одобрил, а что-то не пропустило. "
                     "Теневой трекер знает их реальный исход — значит видно, "
                     "спасло это деньги или отняло._\n"]

            _titles = {"dir_cap": f"Лимит одной стороны ({MAX_SAME_DIRECTION_POSITIONS})",
                       "scan_cap": f"Лимит {VENUE_MAX_SIGNALS_PER_SCAN} за скан",
                       "hour_cap": "Лимит 2 сигнала за скользящий час",
                       "cooldown": f"Повтор того же направления (<{SIGNAL_COOLDOWN_HOURS:g}ч)",
                       "send_failed": "⚠️ Сбой отправки в Telegram",
                       "stale_entry": "🏃 Цена ушла из зоны (погоня)",
                       "wide_spread": f"📏 Широкий спред (>{SPREAD_MAX_BPS:.0f}бп)"}
            _any = False
            for code, title in _titles.items():
                st = caps.get(code) or {}
                if not st.get("n"):
                    lines.append(f"*{title}:* никого не срезал")
                    continue
                _any = True
                verdict = ("спас" if st["saved_r"] > 0
                           else "отнял" if st["saved_r"] < 0 else "в ноль")
                extra = ""
                if code == "send_failed":
                    extra = ("\n  _Это баг, не намеренный лимит — Клод одобрил, "
                             "а сообщение не дошло. Должно быть 0._")
                lines.append(
                    f"*{title}:* срезано {st['n']}\n"
                    f"  ушли бы в TP1: {st['reached_tp1']} ({st['tp1_pct']:.0f}%) · "
                    f"в стоп: {st['sl']} ({st['sl_pct']:.0f}%)\n"
                    f"  итог: *{st['saved_r']:+.1f}R* — лимит {verdict}{extra}"
                )

            if skew:
                lines.append("\n━━━━━━━━━\n📐 *Реакция Клода на перекос книги*")
                for b in skew:
                    lines.append(
                        f"  уже открыто {b['bucket']}: одобрил "
                        f"{b['approve_pct']:.0f}% из {b['n']}"
                        + (f" · TP1 {b['tp1_pct']:.0f}% ({b['resolved']} закрыто)"
                           if b["resolved"] else "")
                    )
                lines.append("_Если доля одобренных падает с ростом книги — "
                             "Клод реально учитывает перекос, а не только жёсткий лимит._")
            else:
                lines.append("\n📐 *Реакция Клода:* данных пока нет.")

            if not _any:
                lines.append("\n_Пока лимиты ни разу не сработали — "
                             "либо мало сигналов, либо книга не набиралась._")
            lines.append("\n_+R = лимит спас (срезал будущие стопы). "
                         "−R = отнял прибыль. Нужно 20-30 срезанных, прежде чем верить._")
            _edit_admin_text(chat_id, message_id, "\n".join(lines), _KB_ANALYTICS)
        except Exception as e:
            log.warning(f"adm_cap failed: {e}")
            _edit_admin_text(chat_id, message_id, f"❌ Ошибка: {e}", _KB_ANALYTICS)

    elif data == "adm_var_date":
        _pending_variant_date[chat_id] = message_id
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={"chat_id": chat_id,
                      "text": "📅 С какой даты считать тест фильтров?\n"
                              "Формат: `03.08` или `03.08.2026`\n"
                              "Возьму всё, что есть с этой даты по сейчас.",
                      "parse_mode": "Markdown"},
                timeout=10,
            )
        except Exception as e:
            log.warning(f"variant date prompt failed: {e}")

    elif data in ("adm_var_arms", "adm_var_7", "adm_var_30", "adm_var_all"):
        _answer_callback(callback_id, "Собираю отчёт…")
        _since, _label = {
            "adm_var_arms": (_ARMS_CHANGE_TS, f"с {_ARMS_CHANGE_LABEL} (текущие варианты)"),
            "adm_var_7":    (time.time() - 7 * 86400,  "последние 7 дней"),
            "adm_var_30":   (time.time() - 30 * 86400, "последние 30 дней"),
            "adm_var_all":  (0.0, "всё время"),
        }[data]
        # Same rule, against the ARM-map clock: before 03.08 the letters E and I
        # stood for different rules entirely.
        if data in ("adm_var_7", "adm_var_30"):
            _since, _label = _clamp_window(_since, _label,
                                           _ARMS_CHANGE_TS, _ARMS_CHANGE_LABEL)
        _build_and_send_variant_report(chat_id, message_id, _since, _label)

    elif data == "adm_open":
        try:
            sigs = get_open_signals()
            if not sigs:
                txt = "📋 *Открытые сделки*\n\nНет активных позиций."
            else:
                lines = ["📋 *Открытые сделки*\n"]
                for s in sigs:
                    lines.append(_format_open_signal(s))
                txt = "\n\n".join(lines)
        except Exception as e:
            txt = f"Ошибка: {e}"
        _edit_message(chat_id, message_id, txt)

    elif data == "adm_blocks":
        try:
            blocks = get_active_symbol_blocks()
            if not blocks:
                txt = "🚫 *Авто-блок*\n\nЗаблокированных монет нет."
                _edit_message(chat_id, message_id, txt)
            else:
                lines = ["🚫 *Авто-блок*\n"]
                keyboard_rows = []
                for b in blocks:
                    until = datetime.fromtimestamp(b["blocked_until"], tz=_riga_tz()).strftime("%d.%m %H:%M")
                    lines.append(f"• *{_disp_sym(b['symbol'])}* до {until}\n  _{b['reason']}_")
                    keyboard_rows.append([{
                        "text": f"✅ Разблокировать {_disp_sym(b['symbol'])}",
                        "callback_data": f"adm_unblock_{b['symbol']}",
                    }])
                # add back-row with main buttons
                keyboard_rows.append([
                    {"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}
                ])
                _edit_with_keyboard(chat_id, message_id, "\n".join(lines), keyboard_rows)
        except Exception as e:
            _edit_message(chat_id, message_id, f"Ошибка: {e}")

    elif data.startswith("adm_unblock_"):
        symbol = data[len("adm_unblock_"):]
        try:
            unblock_symbol(symbol)
            txt = f"✅ *{_disp_sym(symbol)}* разблокирована.\n\nНажми 🚫 Авто-блок чтобы обновить список."
        except Exception as e:
            txt = f"Ошибка разблокировки: {e}"
        _edit_message(chat_id, message_id, txt)

    elif data == "adm_top" or data.startswith("adm_top_d"):
        try:
            _now_riga = datetime.now(_riga_tz())
            _midnight = _now_riga.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            period_map = {
                "adm_top":    (30, None,      "30д"),
                "adm_top_d0": (30, _midnight, "сегодня"),
                "adm_top_d7": (7,  None,      "7д"),
                "adm_top_d30":(30, None,      "30д"),
            }
            days, since_ts, label = period_map.get(data, (30, None, "30д"))
            perfs = get_symbols_performance(days=days, since_ts=since_ts)
            top = [p for p in perfs if p["total_r"] > 0][:8]
            if not top:
                txt = f"🏆 *Топ монет ({label})*\n\nНет прибыльных монет с данными."
            else:
                lines = [f"🏆 *Топ монет ({label})*\n"]
                for i, p in enumerate(top, 1):
                    lines.append(
                        f"{i}. *{_disp_sym(p['symbol'])}*  {p['total_r']:+.2f}R  "
                        f"win {p['win_rate']}%  ({p['trades']} сд)"
                    )
                txt = "\n".join(lines)
            period_kb = [[
                {"text": "📅 Сегодня", "callback_data": "adm_top_d0"},
                {"text": "📅 7 дней",  "callback_data": "adm_top_d7"},
                {"text": "📅 30 дней", "callback_data": "adm_top_d30"},
            ], [{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}]]
            _edit_with_keyboard(chat_id, message_id, txt, period_kb)
        except Exception as e:
            _edit_message(chat_id, message_id, f"Ошибка: {e}")

    elif data == "adm_worst" or data.startswith("adm_worst_d"):
        try:
            _now_riga = datetime.now(_riga_tz())
            _midnight = _now_riga.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            period_map = {
                "adm_worst":    (30, None,      "30д"),
                "adm_worst_d0": (30, _midnight, "сегодня"),
                "adm_worst_d7": (7,  None,      "7д"),
                "adm_worst_d30":(30, None,      "30д"),
            }
            days, since_ts, label = period_map.get(data, (30, None, "30д"))
            perfs = get_symbols_performance(days=days, since_ts=since_ts)
            worst = [p for p in reversed(perfs) if p["trades"] >= 1 and p["total_r"] < 0][:8]
            if not worst:
                txt = f"💀 *Худшие монеты ({label})*\n\nНедостаточно данных или убытков нет."
            else:
                lines = [f"💀 *Худшие монеты ({label})*\n"]
                for i, p in enumerate(worst, 1):
                    lines.append(
                        f"{i}. *{_disp_sym(p['symbol'])}*  {p['total_r']:+.2f}R  "
                        f"win {p['win_rate']}%  ({p['trades']} сд)"
                    )
                txt = "\n".join(lines)
            period_kb = [[
                {"text": "📅 Сегодня", "callback_data": "adm_worst_d0"},
                {"text": "📅 7 дней",  "callback_data": "adm_worst_d7"},
                {"text": "📅 30 дней", "callback_data": "adm_worst_d30"},
            ], [{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}]]
            _edit_with_keyboard(chat_id, message_id, txt, period_kb)
        except Exception as e:
            _edit_message(chat_id, message_id, f"Ошибка: {e}")

    elif data == "adm_users" or data == "adm_users_p0":
        _render_users_page(chat_id, message_id, 0)

    elif data.startswith("adm_users_p"):
        try:
            page = int(data[len("adm_users_p"):])
        except ValueError:
            page = 0
        _render_users_page(chat_id, message_id, page)

    elif data.startswith("adm_users_q_"):
        # Format: adm_users_q_{query}_p{N}
        rest = data[len("adm_users_q_"):]
        try:
            q_part, p_part = rest.rsplit("_p", 1)
            page = int(p_part)
        except ValueError:
            q_part, page = rest, 0
        _render_users_page(chat_id, message_id, page, query=q_part)

    elif data == "adm_users_search":
        _pending_users_search[chat_id] = True
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": "🔍 Введи @ник или Telegram ID для поиска:",
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
        except Exception as e:
            log.warning(f"users_search prompt failed: {e}")

    elif data == "adm_admins":
        try:
            dynamic  = get_dynamic_admins()
            mods     = [a for a in dynamic if a.get("role") == "moderator"]
            fulls    = [a for a in dynamic if a.get("role") != "moderator"]
            lines = ["👮 *Управление админами*\n"]
            lines.append("🔒 *Супер-админы (config):*")
            for aid in sorted(ADMIN_IDS):
                lines.append(f"  `{aid}`")
            if fulls:
                lines.append("\n➕ *Добавленные админы:*")
                for a in fulls:
                    fn   = _esc(a.get("first_name") or "")
                    un   = f" `@{a['username']}`" if a.get("username") else ""
                    lines.append(f"  • {fn}{un} `{a['user_id']}`")
            if mods:
                lines.append("\n🛡 *Модераторы:*")
                for a in mods:
                    fn   = _esc(a.get("first_name") or "")
                    un   = f" `@{a['username']}`" if a.get("username") else ""
                    lines.append(f"  • {fn}{un} `{a['user_id']}`")
            if not fulls and not mods:
                lines.append("\n_Добавленных админов/модераторов нет._")

            kb_rows = []
            if _is_super_admin(user_id):
                for a in dynamic:
                    label = a.get("first_name") or str(a["user_id"])
                    kb_rows.append([{
                        "text": f"❌ Удалить {label}",
                        "callback_data": f"adm_rm_admin_{a['user_id']}",
                    }])
                kb_rows.append([{
                    "text": "➕ Добавить администратора",
                    "callback_data": "adm_add_admin",
                }])
                kb_rows.append([{
                    "text": "➕ Добавить модератора",
                    "callback_data": "adm_add_moderator",
                }])
            kb_rows.append([{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}])
            _edit_with_keyboard(chat_id, message_id, "\n".join(lines), kb_rows)
        except Exception as e:
            _edit_message(chat_id, message_id, f"Ошибка: {e}")

    elif data.startswith("adm_rm_admin_"):
        if not _is_super_admin(user_id):
            _edit_message(chat_id, message_id, "⛔ Только супер-администратор может удалять.")
            return
        try:
            rm_id = int(data[len("adm_rm_admin_"):])
            remove_dynamic_admin(rm_id)
            txt = f"✅ Удалено: `{rm_id}`.\n\nНажми 👮 Админы чтобы обновить список."
        except Exception as e:
            txt = f"Ошибка удаления: {e}"
        _edit_message(chat_id, message_id, txt)

    elif data in ("adm_add_admin", "adm_add_moderator"):
        if not _is_super_admin(user_id):
            _edit_message(chat_id, message_id, "⛔ Только супер-администратор может добавлять.")
            return
        role = "moderator" if data == "adm_add_moderator" else "admin"
        _pending_add_admin[chat_id] = role
        label = "модератора" if role == "moderator" else "администратора"
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": f"Отправь *Telegram ID* нового {label}.\nПример: `123456789`",
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
        except Exception as e:
            log.warning(f"add_admin prompt failed: {e}")

    elif data == "adm_autotrade":
        try:
            rows = at_all_allowed()
            lines = ["🤖 *Автотрейдинг — доступ*\n"]
            if rows:
                for r in rows:
                    u_info = get_user_by_id(r["user_id"]) or {}
                    un = f"`@{u_info['username']}`" if u_info.get("username") else ""
                    st = "🟢 активен" if r.get("active") else ("🟡 ждёт настройки" if r.get("allowed") else "⚪")
                    lines.append(f"• {un} `{r['user_id']}` — {st}")
            else:
                lines.append("_Никто не добавлен._")
            if not keystore_ready():
                # Legacy Markdown has no backslash escaping — `AUTOTRADE\_ENC\_KEY`
                # rendered the backslashes literally. A code span is the correct
                # way to show an identifier with underscores.
                lines.append("\n⚠️ `AUTOTRADE_ENC_KEY` *не настроен* — подключение ключей не заработает.")
            kb_rows = []
            for r in rows:
                if r.get("allowed"):
                    kb_rows.append([{
                        "text": f"❌ Убрать {r['user_id']}",
                        "callback_data": f"adm_at_rm_{r['user_id']}",
                    }])
            kb_rows.append([{"text": "➕ Добавить в автотрейдинг", "callback_data": "adm_at_add"}])
            kb_rows.append([{"text": "« Назад", "callback_data": _sec_back_cb(chat_id)}])
            _edit_with_keyboard(chat_id, message_id, "\n".join(lines), kb_rows)
        except Exception as e:
            _edit_message(chat_id, message_id, f"Ошибка: {e}")

    elif data == "adm_at_add":
        _pending_add_autotrade[chat_id] = True
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": "Отправь *Telegram ID* пользователя для автотрейдинга.\nПример: `123456789`",
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
        except Exception as e:
            log.warning(f"at_add prompt failed: {e}")

    elif data.startswith("adm_at_rm_"):
        try:
            rm_id = int(data[len("adm_at_rm_"):])
            if at_remove(rm_id):
                txt = (f"✅ Пользователь `{rm_id}` убран из автотрейдинга.\n"
                       "API-ключи удалены из базы.")
                try:
                    autotrader._dm(rm_id, "🤖 Автотрейдинг отключён администратором. "
                                          f"Вопросы — `{AUTOTRADE_CONTACT}`.")
                except Exception:
                    pass
            else:
                txt = ("⚠️ У пользователя есть открытые позиции или незавершённые входы. "
                       "Доступ и ключи сохранены для сопровождения. "
                       "Повтори удаление после закрытия сделок.")
        except Exception as e:
            txt = f"Ошибка: {e}"
        _edit_message(chat_id, message_id, txt)

    elif data == "adm_deals" or data == "adm_deals_p0":
        _render_deals_page(chat_id, message_id, 0)

    elif data.startswith("adm_deals_p"):
        try:
            page = int(data[len("adm_deals_p"):])
        except ValueError:
            page = 0
        _render_deals_page(chat_id, message_id, page)

    elif data == "adm_deals_search":
        _render_deals_symbol_picker(chat_id, message_id)

    elif data.startswith("adm_dsym_"):
        # Format: adm_dsym_{SYMBOL}_p{N}
        rest = data[len("adm_dsym_"):]
        try:
            sym_part, page_part = rest.rsplit("_p", 1)
            page = int(page_part)
        except ValueError:
            sym_part, page = rest, 0
        _render_deals_page(chat_id, message_id, page, symbol=sym_part)

    elif data.startswith("adm_del_sig_"):
        try:
            sig_id = int(data[len("adm_del_sig_"):])
            delete_signal(sig_id)
        except Exception as e:
            log.warning(f"delete signal failed: {e}")
        # Refresh the deals list so the deleted row disappears in place
        _render_deals_page(chat_id, message_id, 0)

    elif data == "adm_manblock":
        _render_manual_block_panel(chat_id, message_id)

    elif data.startswith("adm_mb_d_"):
        _key = data[len("adm_mb_d_"):]
        _block_days[chat_id] = (_BLOCK_FOREVER_DAYS if _key == "max"
                                else int(_key) if _key.isdigit() else 1)
        _render_manual_block_panel(chat_id, message_id)

    elif data.startswith("adm_mb_block_"):
        symbol = data[len("adm_mb_block_"):]
        _d = _block_days.get(chat_id, 1)
        try:
            set_symbol_block(symbol, days=_d, reason="Manual block by admin")
            _answer_callback(callback_id,
                             f"🚫 {_disp_sym(symbol)} заблокирована: {_block_days_label(_d)}")
        except Exception as e:
            _answer_callback(callback_id, f"Ошибка: {e}")
        _render_manual_block_panel(chat_id, message_id)

    elif data.startswith("adm_mb_unblock_"):
        symbol = data[len("adm_mb_unblock_"):]
        try:
            unblock_symbol(symbol)
            _answer_callback(callback_id, f"✅ {_disp_sym(symbol)} разблокирована")
        except Exception as e:
            _answer_callback(callback_id, f"Ошибка: {e}")
        _render_manual_block_panel(chat_id, message_id)

    elif data == "adm_mb_input":
        _d = _block_days.get(chat_id, 1)
        _pending_block_chat[chat_id] = _d
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": (
                        f"Введи символ монеты. Блокировка: *{_block_days_label(_d)}*.\n"
                        "Пример: `BTCUSDC` или `BTC`"
                    ),
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
        except Exception as e:
            log.warning(f"adm_mb_input prompt failed: {e}")

    elif data == "adm_health":
        # Answers "is the news pipeline actually alive" without shell access to
        # the host. Added after several days of empty morning digests where the
        # only way to see the cause was the platform log.
        lines = ["🩺 *Проверка сервисов*", ""]
        try:
            from src.news_agent import (fetch_headlines_with_meta, _groq_chat,
                                        _groq_pick_model, GROQ_API_KEY)
            try:
                heads = fetch_headlines_with_meta(hours=18)
                lines.append(f"📰 Заголовки за 18ч: *{len(heads)}*")
            except Exception as e:
                lines.append(f"📰 Заголовки: ❌ {_esc(str(e))[:90]}")
            lines.append(f"🔑 GROQ_API_KEY: *{"задан" if GROQ_API_KEY else "НЕ ЗАДАН"}*")
            if GROQ_API_KEY:
                try:
                    live = _groq_pick_model() or "—"
                    lines.append(f"🤖 Модель от Groq: `{live}`")
                except Exception as e:
                    lines.append(f"🤖 Список моделей: ❌ {_esc(str(e))[:90]}")
                try:
                    _groq_chat("Ответь одним словом: OK", 10, 0.0, 12)
                    lines.append("✅ Groq отвечает — дайджест будет с разбором")
                except Exception as e:
                    lines.append(f"❌ Groq не отвечает: {_esc(str(e))[:160]}")
        except Exception as e:
            lines.append(f"❌ Проверка упала: {_esc(str(e))[:120]}")
        try:
            from src.news_filter import check_news_sentiment
            r = check_news_sentiment("BTCUSDT")
            lines.append(f"🛡 Новостной фильтр: {"работает" if r.get("checked") else "СЛЕПОЙ"}")
        except Exception as e:
            lines.append(f"🛡 Новостной фильтр: ❌ {_esc(str(e))[:90]}")
        _edit_message(chat_id, message_id, chr(10).join(lines))
    elif data in ("adm_setups", "adm_setups_today"):
        _riga = _riga_tz()
        date_str = datetime.now(_riga).strftime("%d.%m.%Y")
        rows = get_setups_by_date(date_str)
        txt, total_pages = _format_setups_page(rows, date_str, 0)
        _edit_with_keyboard(chat_id, message_id, txt,
                            _setups_kb(chat_id, date_str, 0, total_pages))

    elif data.startswith("adm_setups_pg_"):
        payload = data[len("adm_setups_pg_"):]
        date_str, _, page_s = payload.rpartition("_")
        try:
            page = int(page_s)
        except ValueError:
            page = 0
        rows = get_setups_by_date(date_str)
        txt, total_pages = _format_setups_page(rows, date_str, page)
        _edit_with_keyboard(chat_id, message_id, txt,
                            _setups_kb(chat_id, date_str, page, total_pages))

    elif data == "adm_setups_date":
        _pending_setups_date[chat_id] = message_id
        try:
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": "📅 Введи дату в формате ДД.ММ или ДД.ММ.ГГГГ\nПример: `10.06` или `10.06.2026`",
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
        except Exception as e:
            log.warning(f"setups_date prompt failed: {e}")

    elif data == "adm_back":
        _admin_section.pop(chat_id, None)
        _edit_admin_text(chat_id, message_id, "🛠 *TUSA Admin Panel*\nВыбери раздел:", _ADMIN_KEYBOARD)

    elif data == "adm_open_new":
        # Sent after user-search results (new message, no message_id to edit) — open fresh panel
        _send_keyboard(chat_id, "🛠 *TUSA Admin Panel*\nВыбери раздел:")


_SETUPS_PER_PAGE = 10


def _setups_kb(chat_id, date_str: str, page: int, total_pages: int) -> list:
    """Nav keyboard for the paginated setup history."""
    nav = []
    if page > 0:
        nav.append({"text": "◀️", "callback_data": f"adm_setups_pg_{date_str}_{page - 1}"})
    if page < total_pages - 1:
        nav.append({"text": "▶️", "callback_data": f"adm_setups_pg_{date_str}_{page + 1}"})
    kb_rows = []
    if nav:
        kb_rows.append(nav)
    kb_rows.append([
        {"text": "📅 Другая дата", "callback_data": "adm_setups_date"},
        {"text": "« Назад",        "callback_data": _sec_back_cb(chat_id)},
    ])
    return kb_rows


def _format_setups_page(rows: list, date_str: str, page: int = 0,
                        per: int = _SETUPS_PER_PAGE) -> tuple:
    """Render one page of setup_log rows. Returns (text, total_pages)."""
    _riga = _riga_tz()
    if not rows:
        return f"🔍 *История сетапов за {date_str}*\n\nНет сетапов за эту дату.", 1

    total = len(rows)
    total_pages = (total + per - 1) // per
    page = max(0, min(page, total_pages - 1))
    page_rows = rows[page * per:(page + 1) * per]

    lines = [f"🔍 *История сетапов за {date_str}* — {total} шт. "
             f"(стр. {page + 1}/{total_pages})\n"]
    for r in page_rows:
        ts_str = datetime.fromtimestamp(r["ts"], tz=_riga).strftime("%H:%M")
        sym    = r.get("symbol", "?")
        direct = r.get("direction", "?")
        entry  = r.get("entry_price")
        tp1    = r.get("tp1")
        tp2    = r.get("tp2")
        dec    = r.get("decision") or "NO TRADE"
        conf   = r.get("confidence") or ""
        risk   = r.get("risk_score")
        reason = r.get("reason") or ""
        sent   = r.get("sent", 0)

        dir_icon = "📈" if direct == "LONG" else "📉"
        dec_icon = "✅" if dec in ("LONG", "SHORT") else "❌"
        sent_icon = "📤 отправлен" if sent else "🚫 отклонён"

        def _px(v):
            if v is None: return "?"
            return f"{v:,.0f}" if v >= 100 else f"{v:.4g}"

        entry_s = _px(entry)
        tp1_s   = _px(tp1)
        tp2_s   = _px(tp2)
        risk_s  = f" R{risk}" if risk is not None else ""
        conf_s  = f" {conf}" if conf else ""
        # Second copy of the notifier bug: legacy Markdown ignores backslash
        # escapes, so this produced visible slashes AND left emphasis unbalanced.
        reason_safe  = _esc(reason)[:60]
        reason_short = (reason_safe + "…") if len(reason) > 60 else reason_safe

        lines.append(
            f"{ts_str} {dir_icon} *{_disp_sym(sym)}* {direct}\n"
            f"  Вход: `{entry_s}` · TP1: `{tp1_s}` · TP2: `{tp2_s}`\n"
            f"  {dec_icon} Клод: {dec}{conf_s}{risk_s} — {sent_icon}\n"
            + (f"  _{reason_short}_\n" if reason_short else "")
        )

    return "\n".join(lines), total_pages


def _num(s):
    """Parse FF numeric string ('0.3%', '187K', '<0.1') → float or None."""
    if not s:
        return None
    t = s.strip().replace(",", "").replace("%", "").replace("<", "").replace(">", "")
    mult = 1.0
    if t and t[-1] in ("K", "k"):
        mult, t = 1e3, t[:-1]
    elif t and t[-1] in ("M", "m"):
        mult, t = 1e6, t[:-1]
    elif t and t[-1] in ("B", "b"):
        mult, t = 1e9, t[:-1]
    try:
        return float(t) * mult
    except Exception:
        return None


# (keyword substring, RU title, short RU explanation) — first match wins,
# so put more specific phrases before generic ones.
_RU_EVENTS = [
    ("ism manufacturing prices", "Цены в промышленности (ISM)",
     "ценовое давление у производителей — сигнал по инфляции"),
    ("ism manufacturing", "Деловая активность в промышленности (ISM)",
     "настроения производителей; выше 50 = рост экономики"),
    ("ism services", "Деловая активность в услугах (ISM)",
     "настроения в секторе услуг; выше 50 = рост"),
    ("non-farm", "Занятость вне сельского хозяйства (NFP)",
     "ключевой отчёт по рынку труда США"),
    ("nonfarm", "Занятость вне сельского хозяйства (NFP)",
     "ключевой отчёт по рынку труда США"),
    ("adp", "Занятость в частном секторе (ADP)",
     "предвестник NFP по найму в частном секторе"),
    ("unemployment rate", "Уровень безработицы", "доля безработных"),
    ("unemployment claims", "Заявки на пособие по безработице",
     "число новых заявок за неделю"),
    ("jobless claims", "Заявки на пособие по безработице",
     "число новых заявок за неделю"),
    ("core cpi", "Базовая инфляция (Core CPI)",
     "рост цен без еды и энергии"),
    ("cpi", "Инфляция (CPI)", "рост потребительских цен"),
    ("core ppi", "Базовые цены производителей (Core PPI)", "оптовая инфляция"),
    ("ppi", "Цены производителей (PPI)", "оптовая инфляция"),
    ("core pce", "Базовый PCE", "любимый показатель инфляции ФРС"),
    ("pce", "Расходы на личное потребление (PCE)", "инфляция и траты"),
    ("retail sales", "Розничные продажи", "потребительский спрос"),
    ("gdp", "ВВП", "темп роста экономики"),
    ("federal funds rate", "Решение ФРС по ставке",
     "главное событие — ставка ФРС"),
    ("interest rate decision", "Решение по процентной ставке",
     "уровень ключевой ставки"),
    ("fomc statement", "Заявление ФРС", "сопроводительный текст к ставке"),
    ("fomc meeting minutes", "Протокол заседания ФРС",
     "детали обсуждения ставки"),
    ("fomc economic projections", "Экономические прогнозы ФРС",
     "ожидания ФРС по ставке и инфляции"),
    ("powell", "Выступление главы ФРС Пауэлла",
     "намёки на курс по ставке"),
    ("bailey", "Выступление главы Банка Англии",
     "намёки на курс по ставке"),
    ("lagarde", "Выступление главы ЕЦБ", "намёки на курс по ставке"),
    ("fomc member", "Выступление члена ФРС", "намёки на курс по ставке"),
    ("fed chair", "Выступление главы ФРС", "намёки на курс по ставке"),
    ("member", "Выступление представителя ЦБ", "намёки на курс по ставке"),
    ("speaks", "Выступление представителя ЦБ", "намёки на курс по ставке"),
    ("consumer confidence", "Индекс доверия потребителей",
     "настроения покупателей"),
    ("consumer sentiment", "Индекс настроений потребителей",
     "настроения покупателей"),
    ("durable goods", "Заказы на товары длительного пользования",
     "спрос на дорогие товары"),
    ("trade balance", "Торговый баланс", "экспорт минус импорт"),
    ("building permits", "Разрешения на строительство",
     "активность в недвижимости"),
    ("crude oil inventories", "Запасы нефти", "влияет на цену нефти"),
    ("manufacturing pmi", "PMI в промышленности",
     "деловая активность; выше 50 = рост"),
    ("services pmi", "PMI в услугах", "деловая активность; выше 50 = рост"),
    ("flash manufacturing pmi", "Предв. PMI в промышленности",
     "ранняя оценка деловой активности"),
    ("flash services pmi", "Предв. PMI в услугах",
     "ранняя оценка деловой активности"),
    ("pmi", "Индекс деловой активности (PMI)",
     "выше 50 = рост, ниже = спад"),
    ("bank holiday", "Банковский выходной", "биржи/банки закрыты"),
]


def _ru_event(title: str):
    """Map an English FF title → (ru_title, ru_note). Falls back to original."""
    low = title.lower()
    for kw, ru, note in _RU_EVENTS:
        if kw in low:
            return ru, note
    return title, ""


# Market impact one-liners shown after actual result (better / worse than forecast).
# Tuple: (note_if_better, note_if_worse)
_MARKET_NOTES: dict = {
    "core cpi":        ("Базовая инфляция выше → ФРС не снижает ставку → крипта ↓",
                        "Базовая инфляция ниже → ФРС ближе к снижению → крипта ↑"),
    "cpi":             ("Инфляция выше ожиданий → ФРС жёстче → крипта/акции ↓",
                        "Инфляция ниже ожиданий → путь к снижению ставки → крипта ↑"),
    "core ppi":        ("Оптовая инфляция выше → давление сохраняется → осторожно",
                        "Оптовая инфляция ниже → хороший сигнал для рынков"),
    "ppi":             ("Цены производителей выше → инфляционное давление → крипта ↓",
                        "Цены производителей ниже → меньше инфляции → позитив"),
    "core pce":        ("PCE выше → ФРС не спешит со снижением → риски для крипты",
                        "PCE ниже → снижение ставки ближе → позитив для крипты"),
    "pce":             ("Расходы выше ожиданий → инфляционное давление",
                        "Расходы ниже → потребитель экономит → осторожно"),
    "non-farm":        ("Рынок труда силён → доллар ↑, крипта под давлением",
                        "Занятость слабее → доллар ↓, позитив для крипты"),
    "nonfarm":         ("Рынок труда силён → доллар ↑, крипта под давлением",
                        "Занятость слабее → доллар ↓, позитив для крипты"),
    "adp":             ("Частный найм активен → рынок труда силён → доллар ↑",
                        "Частный найм слабее → сигнал охлаждения экономики"),
    "unemployment rate": ("Безработица выше → экономика охлаждается",
                          "Безработица ниже → сильный рынок труда → доллар ↑"),
    "unemployment":    ("Заявки выросли → рынок труда слабеет",
                        "Заявки упали → рынок труда устойчив"),
    "jobless":         ("Заявки выросли → рынок труда слабеет",
                        "Заявки упали → рынок труда устойчив"),
    "gdp":             ("ВВП выше ожиданий → экономика сильнее → доллар ↑",
                        "ВВП ниже ожиданий → риски замедления → осторожно"),
    "retail sales":    ("Потребитель тратит больше → рост экономики",
                        "Розничные продажи слабее → потребитель экономит"),
    "federal funds":   ("Ставка выше ожиданий → доллар ↑, крипта ↓",
                        "Ставка ниже ожиданий → доллар ↓, крипта ↑"),
    "interest rate":   ("Ставка выше ожиданий → доллар ↑, крипта ↓",
                        "Ставка ниже ожиданий → доллар ↓, крипта ↑"),
    "ism manufacturing": ("Промышленность растёт → позитив для экономики",
                          "Промышленность сокращается → риски рецессии"),
    "ism services":    ("Сектор услуг растёт → позитив",
                        "Сектор услуг замедляется → осторожно"),
    "manufacturing pmi": ("Промышленность выше 50 → рост → позитив",
                          "Промышленность ниже 50 → сжатие → осторожно"),
    "services pmi":    ("Услуги выше 50 → рост экономики",
                        "Услуги ниже 50 → замедление"),
    "consumer confidence": ("Потребители оптимистичны → рост трат → позитив",
                            "Потребители пессимистичны → спад трат → осторожно"),
    "durable goods":   ("Спрос на товары высок → экономика активна",
                        "Спрос на товары слаб → инвестиции снижаются"),
}


def _market_note(event_title: str, is_better: bool) -> str:
    """Brief market impact note for a past event. Empty string if unknown."""
    low = event_title.lower()
    for kw, (note_b, note_w) in _MARKET_NOTES.items():
        if kw in low:
            return note_b if is_better else note_w
    return ""


# Crypto digest cache — get_daily_digest() hits Groq + RSS, cache 30 min so
# repeated button presses don't spam the API.
_digest_cache = {"at": 0.0, "items": []}


def _cached_digest() -> list:
    import time as _t
    now = _t.time()
    if now - _digest_cache["at"] > 1800:
        try:
            _digest_cache["items"] = get_daily_digest().get("items", [])
        except Exception:
            pass
        _digest_cache["at"] = now
    return _digest_cache["items"]


def _riga_tz():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo("Europe/Riga")
    except Exception:
        from datetime import timezone as _tz, timedelta as _td
        return _tz(_td(hours=3))


def _result_margin_for_user(user_id: int) -> tuple[float, bool]:
    """Client-selected margin share, or the documented 3% paper example."""
    try:
        row = at_get(user_id) or {}
        if row.get("size_mode") == "percent":
            value = float(row.get("size_value") or 0)
            if 1 <= value <= 10:
                return value, True
    except (TypeError, ValueError):
        pass
    return 3.0, False


def _paper_results_text(user_id: int) -> str:
    margin_pct, configured = _result_margin_for_user(user_id)
    now = datetime.now(_riga_tz())
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    kwargs = {"margin_pct": margin_pct, "leverage": AUTOTRADE_LEVERAGE}
    today = get_stats(since_ts=midnight, **kwargs)
    week = get_stats(days=7, **kwargs)
    month = get_stats(days=30, **kwargs)
    text = format_results_message(
        today, week, month, _riga_tz(), margin_pct, AUTOTRADE_LEVERAGE,
        configured=configured)
    return text + "\n\n" + _crypto_filter_results()


def _send_paper_results(chat_id: int, user_id: int) -> None:
    text = _paper_results_text(user_id)
    connection = at_get(user_id) if chat_id == user_id else None
    if connection and connection.get("allowed") and connection.get("api_key_enc"):
        _at_reply_kb(chat_id, text, [[{
            "text": "💵 Реальные результаты OKX", "callback_data": "at_closed_results",
        }]])
    else:
        _reply(chat_id, text)


def _format_day_news() -> str:
    """'📰 Новости на сегодня' — economic calendar + crypto headlines, ≤10 total."""
    RIGA = _riga_tz()

    data   = get_day_events(max_events=10)
    events = data["events"]
    d      = data["date"]
    crypto = _cached_digest()                      # ≤5 AI-picked crypto items

    # Budget: ≤10 total. Reserve up to 4 slots for crypto, grow if calendar small.
    n_crypto = min(len(crypto), 4)
    n_macro  = min(len(events), 10 - n_crypto)
    n_crypto = min(len(crypto), 10 - n_macro)
    events, crypto = events[:n_macro], crypto[:n_crypto]

    header = f"📰 *Новости на сегодня* ({d.strftime('%d.%m')})"
    if data["weekend_rolled"]:
        header += "\n_Выходной — календарь на понедельник._"
    lines = [header]

    # ── Economic calendar ──
    if events:
        lines.append("\n🗓 *Экономический календарь*")
        for e in events:
            flag = "🔴" if e["impact"] == "high" else "🟡"
            when = ("весь день" if e["all_day"] or not e["when_utc"]
                    else e["when_utc"].astimezone(RIGA).strftime("%H:%M по Риге"))
            cc       = f"{e['country']} " if e["country"] else ""
            ru, note = _ru_event(e["title"])
            lines.append(f"{flag} *{cc}{ru}* — {when}")
            if note:
                lines.append(f"   📖 {note}")
            f_, p_, a_ = e["forecast"], e["previous"], e["actual"]
            extra_prev = f" / пред {p_}" if p_ else ""
            if e["passed"] and a_:
                # Event passed AND actual value published
                af, ff = _num(a_), _num(f_)
                if af is not None and ff is not None:
                    is_better = af > ff
                    tag = ("📈 лучше прогноза" if is_better else
                           "📉 хуже прогноза"  if af < ff else "➡️ по прогнозу")
                else:
                    is_better = None
                    tag = "✅ вышло"
                lines.append(f"   факт *{a_}* / прогноз {f_ or '—'}{extra_prev} → {tag}")
                if is_better is not None:
                    impact = _market_note(e["title"], is_better)
                    if impact:
                        lines.append(f"   💡 _{impact}_")
            elif e["passed"]:
                # Event passed but actual not published yet
                lines.append(f"   ✅ прошло · прогноз {f_ or '—'}{extra_prev} · _факт не опубликован_")
            else:
                # Upcoming event
                lines.append(f"   🔮 прогноз {f_ or '—'}{extra_prev}")

    # ── Crypto headlines ──
    if crypto:
        dir_emoji = {"BULLISH": "📈", "BEARISH": "📉", "NEUTRAL": "➡️"}
        lines.append("\n🪙 *Крипто-новости*")
        for it in crypto:
            em = dir_emoji.get(it.get("direction", "NEUTRAL"), "➡️")
            lines.append(f"{em} *{it.get('title', '')}*")
            expl = it.get("explanation", "")
            if expl:
                lines.append(f"   {expl}")

    if not events and not crypto:
        return header + "\n\nВажных событий и новостей нет. Спокойно 🌤"

    lines.append("\n🔴 высокая важность  🟡 средняя")
    return "\n".join(lines)


# ── Telegram webhook — handles incoming messages ──────────────────────────────
# ── Autotrade onboarding (DM dialog) ──────────────────────────────────────────

def _at_delete_msg(chat_id: int, message_id: int):
    """Delete a user's message that contains a secret (API key / passphrase)."""
    try:
        _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/deleteMessage",
            json={"chat_id": chat_id, "message_id": message_id},
            timeout=5,
        )
    except Exception as e:
        log.warning(f"_at_delete_msg failed: {e}")


def _at_reply_kb(chat_id: int, text: str, kb_rows: list):
    """Send a message with an inline keyboard. `kb_rows` is a LIST OF ROWS —
    this wraps it in inline_keyboard itself, so passing an already-wrapped dict
    nests it and Telegram rejects the whole call.

    The response is checked. It used to be discarded: Telegram answers a bad
    payload with HTTP 400, which is not an exception, so the send failed
    silently and the button simply did nothing with nothing in the logs. That
    is how the profit screen shipped broken on 2026-08-22. On failure this
    retries as plain text, the same fallback _reply already uses, so a
    Markdown problem degrades instead of vanishing.
    """
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown",
               "reply_markup": {"inline_keyboard": kb_rows}}
    try:
        resp = _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json=payload, timeout=10,
        )
        if resp.status_code == 200:
            return
        log.warning(f"_at_reply_kb rejected ({resp.status_code}): {resp.text[:200]}")
        payload.pop("parse_mode", None)
        resp2 = _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json=payload, timeout=10,
        )
        if resp2.status_code != 200:
            log.warning(f"_at_reply_kb plain retry also failed "
                        f"({resp2.status_code}): {resp2.text[:200]}")
    except Exception as e:
        log.warning(f"_at_reply_kb failed: {e}")


def _at_margin_preview(balance: float, pct: float) -> str:
    margin = balance * pct / 100
    return f"маржа ${margin:.2f}, позиция ≈ ${margin * AUTOTRADE_LEVERAGE:.2f}"


def _at_ask_size(chat_id: int, balance: float, resize: bool = False):
    """Ask for the percentage of the current balance used as margin."""
    prefix = "resize_" if resize else "size_"
    _at_onboarding[chat_id]["step"] = prefix + "percent"
    examples = ""
    if balance and math.isfinite(balance) and balance > 0:
        examples = (f"💰 Последний известный баланс *${balance:.2f}*. Примеры при {AUTOTRADE_LEVERAGE}x\n"
                    f"3% — {_at_margin_preview(balance, 3)}\n"
                    f"5% — {_at_margin_preview(balance, 5)}\n\n")
    _reply(chat_id,
           examples + "Какой *процент депозита* использовать как маржу в каждой сделке?\n"
           "Отправь число от *1 до 10*.\n\n"
           "_Перед каждым входом бот пересчитает маржу по свежему балансу. "
           "Объём позиции зависит от шага контракта._")


def _at_show_menu(chat_id: int, u: dict, *, notice: str = ""):
    """Status panel for an onboarded (active or paused) autotrader."""
    pct = float(u.get("size_value") or 0) if u.get("size_mode") == "percent" else 0
    mode_str = f"{str(pct).removesuffix('.0')}% от текущего депозита" if 1 <= pct <= 10 else "не задан"
    bal = u.get("last_balance")
    balance_known = bal is not None and math.isfinite(bal) and bal >= 0
    bal_str = f"${bal:.2f}" if balance_known else "—"
    preview = (f"По последнему балансу {_at_margin_preview(bal, pct)}\n"
               if balance_known and bal > 0 and 1 <= pct <= 10 else "")
    state = "🟢 включено" if u.get("active") else "⏸ выключено"
    from src.autotrade_risk_status import risk_status_text
    reset_version = None
    try:
        risk_state = json.loads(get_bot_state(f"risk_guard:{chat_id}") or "{}")
        risk_line = risk_status_text(risk_state, now=time.time(),
                                     max_drawdown=autotrader.AUTOTRADE_MAX_DRAWDOWN)
        reset_version = autotrader.drawdown_reset_version(risk_state)
    except Exception:
        risk_line = "Проверка лимитов счёта: сохранённые данные недоступны."
    execution_line = _execution_state_text()
    import sqlite3
    from src.exit_execution import cash_status
    try:
        receipt_line = cash_status(chat_id, time.time())
    except (ValueError, KeyError, TypeError, ArithmeticError, sqlite3.Error):
        receipt_line = ""
    tp1_pct = float(u.get("tp1_close_pct") or 0)
    from src.tp1_plan import tp1_setting_label
    tp1_str = tp1_setting_label(u)
    skip_line = ""
    try:
        last_skip = json.loads(
            get_bot_state(f"autotrade_last_skip:{chat_id}") or "{}")
        if last_skip.get("reason"):
            age_min = max(0, int((time.time() - float(last_skip.get("ts") or 0)) / 60))
            symbol = str(last_skip.get("symbol") or "?").replace("USDT", "")
            direction = str(last_skip.get("direction") or "")
            skip_line = (f"\nПоследний пропуск ({age_min} мин назад): "
                         f"*{symbol} {direction}* — {last_skip['reason']}\n")
    except Exception as exc:
        log.warning("autotrade last-skip status unavailable for %s: %s", chat_id, exc)
    rows = [[{"text": ("⏸ Выключить" if u.get("active") else "▶️ Включить"),
              "callback_data": "at_toggle"}],
            [{"text": "⚙️ Изменить размер сделки", "callback_data": "at_resize"}],
            [{"text": f"🎯 % закрытия на TP1: {tp1_pct:.0f}%", "callback_data": "at_tp1pct"}],
            [{"text": "🎯 TP1: 50% / минимум лот", "callback_data": "at_tp1auto50"}],
            [{"text": "💰 Прибыль и вывод", "callback_data": "at_pnl"}],
            [{"text": "🔑 Заменить API-ключи", "callback_data": "at_rekey"}]]
    if reset_version:
        rows.insert(0, [{"text": "🔓 Сбросить паузу по просадке", "callback_data": f"at_reset_dd:{reset_version}"}])
        risk_line += "\nПосле сброса просадка отсчитывается от свежего баланса OKX."
    header = "🤖 *Автотрейдинг*\n\n"
    if notice:
        header += f"{notice}\n\n"
    _at_reply_kb(chat_id,
                 header + f"Подключение: {state}\nМаржа каждой сделки: *{mode_str}*\n{preview}"
                  f"Закрытие на TP1: *{tp1_str}*\n"
                  f"Исполнение стратегии: {execution_line}\n\n{risk_line}\n\n"
                  f"Баланс (посл. известный): {bal_str}\nПлечо: {AUTOTRADE_LEVERAGE}x, изолированная маржа\n"
                  f"{receipt_line}{skip_line}\n"
                  "_Обычный процент может округлиться до нуля. Режим «50% / минимум лот» "
                  "фиксирует допустимую часть; неделимую позицию — целиком на TP1. "
                  "Настройка действует на новые сделки._",
                 rows)


def _at_begin_keys(chat_id: int):
    """Start (or restart) the API-key part of onboarding."""
    _at_onboarding[chat_id] = {"step": "api_key", "data": {}}
    _reply(chat_id,
           "🔐 *Подключение OKX*\n\n"
           "Создай API-ключ на OKX: Профиль → API → *Торговля API*.\n"
           "Права: *Чтение + Торговля* (⚠️ БЕЗ вывода средств).\n\n"
           "Шаг 1/3 — отправь *API Key*.\n"
           "_Сообщения с ключами я сразу удаляю из чата._")


def _at_handle_text(chat_id: int, user_id: int, text_raw: str, message_id: int) -> bool:
    """Autotrade onboarding step machine. Returns True if the message was consumed."""
    st = _at_onboarding.get(chat_id)
    if not st:
        return False
    step = st["step"]
    val  = text_raw.strip()

    # A command or a menu button aborts the dialog instead of being eaten as input
    if val.startswith("/") or val.lower() in (
        "🤖 автотрейдинг", "❓ помощь", "📋 открытые сделки",
        "📈 результаты", "📰 новости на сегодня", "🛠 админ панель",
    ):
        _at_onboarding.pop(chat_id, None)
        return False

    if step == "api_key":
        _at_delete_msg(chat_id, message_id)
        st["data"]["api_key"] = val
        st["step"] = "api_secret"
        _reply(chat_id, "Шаг 2/3 — отправь *Secret Key*.")
        return True

    if step == "api_secret":
        _at_delete_msg(chat_id, message_id)
        st["data"]["api_secret"] = val
        st["step"] = "passphrase"
        _reply(chat_id, "Шаг 3/3 — отправь *пасс-фразу* (passphrase), которую ты указал при создании ключа.")
        return True

    if step == "passphrase":
        _at_delete_msg(chat_id, message_id)
        st["data"]["passphrase"] = val
        _reply(chat_id, "⏳ Проверяю ключи на OKX...")
        creds = dict(st["data"])
        ok, balance = _okx_trade.get_balance(creds)
        if not ok:
            _at_onboarding.pop(chat_id, None)
            _reply(chat_id,
                   f"❌ Не получилось подключиться к OKX:\n`{balance}`\n\n"
                   f"Проверь ключи и нажми «🤖 Автотрейдинг» чтобы попробовать заново.")
            return True
        account_ok, account_check = _okx_trade.validate_autotrade_account(creds)
        if not account_ok:
            _at_onboarding.pop(chat_id, None)
            reason = str((account_check or {}).get("reason") or "config_unavailable")
            message = {
                "long_short_mode": (
                    "Аккаунт использует режим *Long/Short*. Закрой открытые "
                    "позиции и переключи режим позиций OKX на *Net* (односторонний)."),
                "trade_permission_missing": (
                    "У ключа нет права *Trade*. Создай новый ключ с правами "
                    "*Read + Trade*."),
                "withdraw_permission_present": (
                    "У ключа включено право *Withdraw*. Такой ключ бот не "
                    "принимает — создай новый только с *Read + Trade*."),
            }.get(reason, "Не удалось проверить конфигурацию API-ключа OKX.")
            _reply(chat_id, f"❌ Ключи не сохранены.\n\n{message}")
            return True
        try:
            saved = at_set_keys(
                user_id, encrypt_secret(creds["api_key"]),
                encrypt_secret(creds["api_secret"]),
                encrypt_secret(creds["passphrase"]),
                account_key=_okx_trade.account_key(account_check))
            if not saved:
                _at_onboarding.pop(chat_id, None)
                _reply(chat_id, "❌ Ключи не сохранены. Сначала дождись закрытия "
                       "позиций и незавершённых входов со старыми ключами.")
                return True
            at_set_balance(user_id, balance)
        except Exception as e:
            _at_onboarding.pop(chat_id, None)
            log.warning(f"at_set_keys failed for {user_id}: {e}")
            _reply(chat_id, f"❌ Ошибка сохранения ключей. Напиши `{AUTOTRADE_CONTACT}`.")
            return True
        st["data"] = {}
        _reply(chat_id, "✅ Ключи работают и сохранены (в зашифрованном виде).")
        _at_ask_size(chat_id, balance)
        return True

    if step in ("size_percent", "resize_percent"):
        try:
            pct = float(val.replace(",", "."))
        except ValueError:
            _reply(chat_id, "Нужно число от 1 до 10. Например `2`.")
            return True
        if not (1 <= pct <= 10):
            _reply(chat_id, "Процент должен быть от *1 до 10*. Попробуй ещё раз.")
            return True
        at_set_mode(user_id, "percent", pct)
        _at_finish_size(chat_id, user_id, step, f"{str(pct).removesuffix('.0')}% от депозита")
        return True

    if step == "tp1pct":
        try:
            pct = float(val.replace(",", ".").rstrip("%"))
        except ValueError:
            _reply(chat_id, "Нужно число от 0 до 100. Например `0` или `50`.")
            return True
        if not (0 <= pct <= 100):
            _reply(chat_id, "Процент должен быть от *0 до 100*.")
            return True
        at_set_tp1_close_pct(user_id, pct)
        mode_str = st["data"].get("mode_str", "")
        _at_onboarding.pop(chat_id, None)
        _at_show_final_confirm(chat_id, mode_str, pct)
        return True

    if step == "tp1pct_change":
        try:
            pct = float(val.replace(",", ".").rstrip("%"))
        except ValueError:
            _reply(chat_id, "Нужно число от 0 до 100. Например `0` или `50`.")
            return True
        if not (0 <= pct <= 100):
            _reply(chat_id, "Процент должен быть от *0 до 100*.")
            return True
        at_set_tp1_close_pct(user_id, pct)
        _at_onboarding.pop(chat_id, None)
        label = "не закрывать (весь объём под трейлинг)" if pct <= 0 else f"{pct:.0f}% на TP1"
        suffix = ("" if pct <= 0 else
                  "\n\nТочный процент зависит от размера контракта. При открытии "
                  "бот покажет, сколько реально удалось выставить на бирже.")
        _reply(chat_id, f"✅ Обновлено: {label}.{suffix}")
        return True

    return False


def _at_finish_size(chat_id: int, user_id: int, step: str, mode_str: str):
    if step.startswith("resize_"):
        _at_onboarding.pop(chat_id, None)
        _reply(chat_id, f"✅ Размер сделки обновлён: *{mode_str}*.")
        return
    # First-time onboarding → ask the TP1 partial-close preference before
    # the final confirmation (default stays 0 = full position on trailing).
    _at_onboarding[chat_id] = {"step": "tp1pct", "data": {"mode_str": mode_str}}
    _reply(chat_id,
           "🎯 *Закрытие части позиции на TP1*\n\n"
           "По умолчанию стратегия держит ВСЮ позицию после TP1 и ведёт трейлинг-стопом "
           "(это провалидированный на бэктестах режим).\n\n"
           "Хочешь вместо этого закрывать часть позиции сразу на TP1? Напиши процент от "
           "*0 до 100* (0 = не закрывать, оставить всё под трейлинг; например `50` = "
           "закрыть половину на TP1, остаток — под трейлинг).\n\n"
           "_OKX принимает количество контрактов, поэтому маленький процент на небольшой "
           "позиции может быть технически невозможен. В сообщении об открытии бот покажет "
           "фактически выставленную долю._")


def _at_show_final_confirm(chat_id: int, mode_str: str, tp1_pct: float):
    tp1_line = ("держим всю позицию, трейлинг с самого TP1" if tp1_pct <= 0
                else f"закрываем {tp1_pct:.0f}% на TP1, остаток — трейлинг")
    _at_reply_kb(chat_id,
                 f"⚠️ *Последний шаг*\n\n"
                 f"Бот будет *сам открывать реальные сделки* на твоём OKX:\n"
                 f"• маржа каждой сделки: *{mode_str}* (пересчёт перед входом)\n"
                 f"• плечо: 10x, изолированная маржа\n"
                 f"• TP1: {tp1_line}\n"
                 f"• стоп-лосс и тейки ставятся автоматически\n\n"
                 f"Торговля с плечом = риск потерять депозит. Включаем?",
                 [[{"text": "✅ Включить автотрейдинг", "callback_data": "at_confirm"},
                   {"text": "❌ Отмена", "callback_data": "at_cancel"}]])


def _sweep_pending(u: dict, *, state: dict | None = None) -> tuple[float | None, float]:
    """Return signed exchange PnL and the permissible offer amount."""
    from src.autotrader import _creds_of
    creds = _creds_of(u)
    if not creds:
        return None, 0.
    st = state if state is not None else sweep_state(u["user_id"])
    ok, pnl = _okx.get_realized_pnl_since(creds, float(st["watermark_ts"]))
    if not ok or pnl is None or not math.isfinite(pnl):
        return None, 0.
    return pnl, round(max(0., pnl) * PROFIT_SWEEP_PCT / 100., 2)


def _sweep_coin_facts(limit: int = 4) -> list:
    """Facts about coins this bot has actually traded — NOT a recommendation.

    Deliberately unranked by expected return. The measured edge here is a 15m
    return-to-zone with a stop, holding hours; it says nothing about what to buy
    and hold, and crypto buy-and-hold momentum measured at roughly zero to
    negative the one time it was tested. Showing trades / win rate / R lets the
    user see what the bot's own history says and decide for himself.
    """
    out = []
    try:
        perf = get_symbols_performance(days=90)
    except Exception:
        perf = []
    try:
        pairs = _okx.get_spot_pairs()
    except Exception:
        pairs = {}
    for row in perf:
        base = str(row.get("symbol", "")).replace("USDT", "").upper()
        if base in pairs and int(row.get("trades", 0)) >= 5:
            out.append({
                "base": base,
                "trades": int(row.get("trades", 0)),
                "win_rate": float(row.get("win_rate", 0.0)),
                "total_r": float(row.get("total_r", 0.0)),
            })
        if len(out) >= limit:
            break
    return out


def _send_sweep_offer(uid: int, pnl: float, amount: float) -> None:
    facts = _sweep_coin_facts()
    rows = [[{"text": f["base"], "callback_data": "sw_buy_" + f["base"]}]
            for f in facts]
    kb = {"inline_keyboard": rows + [
        [{"text": "Другая монета", "callback_data": "sw_manual"}],
        [{"text": "Оставить в USDC", "callback_data": "sw_usdc"}],
        [{"text": "Не сейчас", "callback_data": "sw_skip"}],
    ]}
    L = []
    L.append("*Накопилась прибыль: $" + format(pnl, ".2f") + "*")
    L.append("")
    L.append("Предлагаю снять с плеча *$" + format(amount, ".2f") + "* ("
             + format(PROFIT_SWEEP_PCT, ".0f") + "%) и переложить в спот.")
    L.append("")
    L.append("_Смысл в том, чтобы вывести часть денег из-под 10x. Пока прибыль "
             "лежит на счёте, она просто увеличивает размер следующей ставки._")
    if facts:
        L.append("")
        L.append("*Как бот торговал эти монеты за 90 дней:*")
        for f in facts:
            L.append("  `" + f["base"].ljust(6) + "` "
                     + str(f["trades"]) + " сд · "
                     + format(f["win_rate"], ".0f") + "% · "
                     + format(f["total_r"], "+.1f") + "R")
        L.append("")
        L.append("_Это факты по работе бота, а не совет что покупать. Край бота "
                 "измерен на 15-минутных сделках со стопом — он ничего не "
                 "говорит о том, что стоит держать долго._")
    _send_admin_text(uid, chr(10).join(L), kb)


def _check_profit_sweeps() -> None:
    """Offer to move a slice of realised profit off leverage into spot.

    Sends an OFFER ONLY. Nothing is bought without an explicit button press —
    the bot never moves a user's money on its own initiative.
    """
    if not (PROFIT_SWEEP_ENABLED and AUTOTRADE_ENABLED):
        return
    try:
        traders = at_get_active_traders()
    except Exception as e:
        log.warning(f"sweep: cannot list traders: {e}")
        return
    for u in traders:
        try:
            uid = u["user_id"]
            st = sweep_state(uid)
            gap_h = (time.time() - float(st.get("last_offer_ts") or 0)) / 3600.0
            if gap_h < PROFIT_SWEEP_MIN_GAP_H:
                continue
            pnl, amount = _sweep_pending(u, state=st)
            if pnl is None or pnl < PROFIT_SWEEP_THRESHOLD_USD:
                continue
            if amount < PROFIT_SWEEP_MIN_ORDER_USD:
                continue
            _send_sweep_offer(uid, pnl, amount)
            sweep_mark_offered(uid)
            log.info(f"sweep offer sent to {uid}: pnl={pnl:.2f} offer={amount:.2f}")
        except Exception as e:
            log.warning(f"sweep check failed for {u.get('user_id')}: {e}")


# user_id -> сумма, ожидающая ручного ввода тикера
_sweep_pending_manual: dict = {}


def _sweep_execute_buy(chat_id: int, user_id: int, u: dict,
                       base: str, amount: float, cb_id: str = None) -> None:
    """Market-buy `amount` USDC of `base` on spot. Only ever called from a press."""
    from src.autotrader import _creds_of
    try:
        pairs = _okx.get_spot_pairs()
    except Exception:
        pairs = {}
    info = pairs.get(base)
    if not info:
        if cb_id:
            _answer_callback(cb_id, "Нет такой пары.")
        _reply(chat_id, "Пара " + base + "/USDC на OKX EU не торгуется. "
                        "Попробуй другой тикер.")
        return
    creds = _creds_of(u)
    if not creds:
        if cb_id:
            _answer_callback(cb_id, "Нет ключей.")
        return
    ok, res = _okx.place_spot_buy(creds, info["instId"], amount)
    if not ok:
        log.warning(f"sweep buy failed for {user_id} {base}: {res}")
        if cb_id:
            _answer_callback(cb_id, "Биржа отклонила заявку.")
        _reply(chat_id, "Не смог купить " + base + " на $"
                        + format(amount, ".2f") + "." + chr(10) + "`" + str(res) + "`")
        return
    sweep_commit(user_id, amount)
    if cb_id:
        _answer_callback(cb_id, "Куплено")
    _reply(chat_id, "✅ *Куплено " + base + " на $" + format(amount, ".2f")
                    + "* — спот, без плеча." + chr(10)
                    + "Эти деньги больше не под 10x.")


def _sweep_show_report(chat_id: int, user_id: int, u: dict) -> None:
    """On-demand profit report for one autotrader.

    Same source as the automatic offer — OKX positions-history, not our own
    exit prices — so what the user reads here and what the sweep acts on can
    never disagree. Shows the offer buttons only when the threshold is met, so
    the screen doubles as a way to trigger a sweep early.
    """
    from src.autotrader import _creds_of
    st = sweep_state(user_id)
    creds = _creds_of(u)
    L = ["*Прибыль и вывод с плеча*", ""]

    bal = u.get("last_balance")
    balance_label = "Последний известный баланс"
    if creds:
        ok_b, live_bal = _okx.get_balance(creds)
        if ok_b:
            bal = live_bal
            balance_label = "Баланс OKX"
    balance_text = f"${bal:.2f}" if bal is not None else "—"
    L.append(f"{balance_label} — *{balance_text}*")

    since = float(st.get("watermark_ts") or 0)
    since_txt = datetime.fromtimestamp(since, _riga_tz()).strftime("%d.%m %H:%M")
    pnl, amount = _sweep_pending(u, state=st)
    total = "не подтверждён OKX" if pnl is None else f"${pnl:+.2f}"
    L.append(f"Закрытый результат по фьючерсам счёта с {since_txt} — *{total}*")
    L.append("Учтено в прошлых операциях: $" + format(float(st.get("total_swept") or 0), ".2f"))
    L.append("")

    if pnl is None or pnl <= 0:
        L.append("_OKX не подтвердил полноту истории за этот период._" if pnl is None
                 else "_За этот период закрытой прибыли для вывода нет._")
        _at_reply_kb(chat_id, chr(10).join(L),
                     [[{"text": "« Назад", "callback_data": "at_menu"}]])
        return

    L.append("Порог для предложения: $" + format(PROFIT_SWEEP_THRESHOLD_USD, ".0f")
             + ", доля: " + format(PROFIT_SWEEP_PCT, ".0f") + "%")

    if pnl < PROFIT_SWEEP_THRESHOLD_USD:
        need = PROFIT_SWEEP_THRESHOLD_USD - pnl
        L.append("")
        L.append("_До предложения осталось заработать $" + format(need, ".2f") + "._")
        _at_reply_kb(chat_id, chr(10).join(L),
                     [[{"text": "« Назад", "callback_data": "at_menu"}]])
        return

    L.append("К выводу сейчас: *$" + format(amount, ".2f") + "*")
    facts = _sweep_coin_facts()
    if facts:
        L.append("")
        L.append("*Как бот торговал эти монеты за 90 дней:*")
        for f in facts:
            L.append("  `" + f["base"].ljust(6) + "` "
                     + str(f["trades"]) + " сд · "
                     + format(f["win_rate"], ".0f") + "% · "
                     + format(f["total_r"], "+.1f") + "R")
        L.append("")
        L.append("_Это факты по работе бота, а не совет что покупать._")
    rows = [[{"text": f["base"], "callback_data": "sw_buy_" + f["base"]}]
            for f in facts]
    kb_rows = rows + [
        [{"text": "Другая монета", "callback_data": "sw_manual"}],
        [{"text": "Оставить в USDC", "callback_data": "sw_usdc"}],
        [{"text": "« Назад", "callback_data": "at_menu"}],
    ]
    _at_reply_kb(chat_id, chr(10).join(L), kb_rows)


def _sweep_handle_callback(cb_id: str, chat_id: int, user_id: int, data: str) -> bool:
    """Profit-sweep buttons. Returns True if handled.

    Every path that ends the offer calls sweep_commit, including 'skip' and
    'keep in USDC' — the profit has been considered, and re-offering it would
    make the bot nag about the same money forever.

    A purchase happens ONLY here, on an explicit press. The job that produced
    the offer never touches money.
    """
    if not data.startswith("sw_"):
        return False
    if chat_id != user_id:
        _answer_callback(cb_id, "Открой это меню в личном чате с ботом.")
        return True
    u = at_get(user_id)
    if not u or not u.get("allowed"):
        _answer_callback(cb_id, "Нет доступа.")
        return True

    pnl, amount = _sweep_pending(u)
    if pnl is None:
        _answer_callback(cb_id, "OKX не подтвердил результат за этот период.")
        return True
    if amount < PROFIT_SWEEP_MIN_ORDER_USD:
        _answer_callback(cb_id, "Прибыль уже учтена.")
        return True

    if data == "sw_skip":
        sweep_commit(user_id, 0.0)
        _answer_callback(cb_id, "Пропускаем.")
        _reply(chat_id, "Понял, ничего не покупаю. Предложу в следующий раз.")
        return True

    if data == "sw_usdc":
        sweep_commit(user_id, amount)
        _answer_callback(cb_id, "Оставляем в USDC.")
        _reply(chat_id, "$" + format(amount, ".2f") + " остаются в USDC." + chr(10)
                        + "_Ничего не покупал. Чтобы они перестали работать под "
                          "плечом, выведи их с торгового счёта._")
        return True

    if data == "sw_manual":
        _sweep_pending_manual[user_id] = amount
        _answer_callback(cb_id)
        _reply(chat_id, "Напиши тикер монеты, например `SOL`." + chr(10)
                        + "Куплю на $" + format(amount, ".2f")
                        + " по рынку, спот, без плеча.")
        return True

    if data.startswith("sw_buy_"):
        _sweep_execute_buy(chat_id, user_id, u, data[len("sw_buy_"):].upper(),
                           amount, cb_id)
        return True

    _answer_callback(cb_id)
    return True


def _at_handle_callback(cb_id: str, chat_id: int, user_id: int, data: str) -> bool:
    """Autotrade inline-button presses (user side). Returns True if handled."""
    if not data.startswith("at_"):
        return False
    u = at_get(user_id)
    if not u or not u.get("allowed"):
        _answer_callback(cb_id, "Нет доступа.")
        return True

    if data == "at_closed_results":
        if chat_id != user_id:
            _answer_callback(cb_id, "Результаты OKX доступны в личном чате.")
            return True
        if not u.get("api_key_enc"):
            _answer_callback(cb_id, "Подключи OKX в «Автотрейдинге».")
            return True
        from src.okx_closed_pnl import start_user_report
        started = start_user_report(user_id, u, lambda message: _reply(chat_id, message))
        _answer_callback(cb_id, "Проверяю историю OKX." if started else "Проверка уже запущена.")
        return True

    if data == "at_confirm":
        if not AUTOTRADE_ENABLED:
            _answer_callback(cb_id, "Живая торговля пока не включена.")
            _reply(chat_id, "⏸ Живая торговля сейчас выключена глобально. Настройки сохранены, но новые позиции не откроются.")
            return True
        at_set_active(user_id, True)
        _answer_callback(cb_id, "Автотрейдинг включён!")
        _reply(chat_id, "🟢 *Автотрейдинг включён.* Сделки будут открываться автоматически по сигналам бота.")
    elif data == "at_cancel":
        _answer_callback(cb_id)
        _reply(chat_id, "Ок, автотрейдинг не включён. Нажми «🤖 Автотрейдинг» когда будешь готов.")
    elif data.startswith("at_reset_dd:"):
        if chat_id != user_id:
            _answer_callback(cb_id, "Сброс доступен в личном чате с ботом.")
            return True
        result, new_state = autotrader.reset_user_drawdown(user_id, data.removeprefix("at_reset_dd:"))
        notices = {
            "busy": "⏳ Бот сейчас проверяет счёт. Попробуй ещё раз.",
            "stale": "Пауза уже изменилась. Показано текущее состояние.",
            "not_connected": "Для сброса нужно подключение к OKX.",
            "balance_unavailable": "⚠️ OKX не вернул свежий баланс. Пауза сохранена.",
            "unavailable": "⚠️ Сброс сейчас недоступен. Пауза сохранена.",
        }
        if result == "reset":
            u = dict(u, last_balance=new_state["equity"])
            notice = "✅ Пауза по общей просадке сброшена."
            if new_state["daily_paused"]:
                notice += " Дневная пауза действует до следующего дня UTC."
        else:
            notice = notices[result]
        _answer_callback(cb_id)
        _at_show_menu(chat_id, u, notice=notice)
    elif data == "at_toggle":
        newly_active = not u.get("active")
        if newly_active and not AUTOTRADE_ENABLED:
            _answer_callback(cb_id, "Живая торговля пока не включена.")
            _reply(chat_id, "⏸ Живая торговля сейчас выключена глобально. Попробуй включить её позже.")
            return True
        at_set_active(user_id, newly_active)
        _answer_callback(cb_id)
        if newly_active:
            _reply(chat_id, "🟢 Автотрейдинг снова включён.")
        else:
            _reply(chat_id, "⏸ Автотрейдинг выключен. Новые сделки открываться не будут.\n"
                            "Уже открытые позиции бот продолжит вести до закрытия.")
    elif data == "at_resize":
        bal = u.get("last_balance")
        creds = autotrader._creds_of(u)
        if creds:
            ok, live_bal = _okx_trade.get_balance(creds)
            if ok:
                bal = live_bal
                at_set_balance(user_id, bal)
        _at_onboarding[chat_id] = {"step": "", "data": {}}
        _at_ask_size(chat_id, float(bal or 0), resize=True)
        _answer_callback(cb_id)
    elif data == "at_rekey":
        _answer_callback(cb_id)
        _at_begin_keys(chat_id)
    elif data in ("at_tp1auto50", "at_tp1set25", "at_tp1set50", "at_tp1set75"):
        minimum = data == "at_tp1auto50"
        pct = 50.0 if minimum else float(data.removeprefix("at_tp1set"))
        at_set_tp1_close_pct(user_id, pct, minimum_close=minimum)
        _at_onboarding.pop(chat_id, None)
        _answer_callback(cb_id, "Настройка TP1 сохранена")
        detail = ("Половина позиции с учётом минимального объёма биржи. "
            "Если на допустимые части она не делится, закроется целиком на TP1."
            if minimum else f"Выбрано {pct:g}% позиции; объём округляется вниз до шага биржи.")
        _reply(chat_id, "✅ " + detail + "\nТолько для новых сделок. Уже выставленные ордера не меняются.")
        _at_show_menu(chat_id, dict(u, tp1_close_pct=pct, tp1_minimum_close=int(minimum)))
    elif data == "at_tp1pct":
        _at_onboarding[chat_id] = {"step": "tp1pct_change", "data": {}}
        _answer_callback(cb_id)
        _at_reply_kb(chat_id,
               "Какой % позиции закрывать на TP1? Напиши число *0-100* "
               "(0 = не закрывать, оставить всё под трейлинг).\n\n"
               "_На небольшой позиции малый процент может быть меньше одного "
               "контракта; фактическую долю бот покажет при открытии._",
               [[{"text": "50% / минимум лот (неделимую — целиком)", "callback_data": "at_tp1auto50"}],
                [{"text": f"{p}%", "callback_data": f"at_tp1set{p}"} for p in (25,50,75)]])
    elif data == "at_pnl":
        if chat_id != user_id:
            _answer_callback(cb_id, "Результат доступен в личном чате с ботом.")
            return True
        _answer_callback(cb_id)
        _sweep_show_report(chat_id, user_id, u)
    elif data == "at_menu":
        _answer_callback(cb_id)
        _at_show_menu(chat_id, u)
    else:
        _answer_callback(cb_id)
    return True


@app.route("/webhook", methods=["POST"])
def webhook():
    supplied = flask_request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    secret = _telegram_webhook_secret()
    if not secret or not supplied.isascii() or not hmac.compare_digest(supplied, secret):
        return "unauthorized", 401
    data = flask_request.get_json(silent=True)
    if not data:
        return "ok", 200

    # ── Inline button press ───────────────────────────────────────────────────
    cb = data.get("callback_query")
    if cb:
        user_id    = cb.get("from", {}).get("id")
        chat_id    = cb.get("message", {}).get("chat", {}).get("id")
        message_id = cb.get("message", {}).get("message_id")
        cb_data    = cb.get("data", "")
        cb_id      = cb.get("id")
        if cb.get("message", {}).get("photo"):
            _mark_photo_panel_message(chat_id, message_id)
        if (DEPLOYMENT_MODE == "shadow" and cb_data.startswith(("at_", "sw_"))
                and cb_data != "at_closed_results"):
            _answer_callback(cb_id, "Теневой режим: реальные операции отключены")
            _reply(chat_id, "🛡 Сейчас бот только фиксирует paper-сделки. Реальные ордера запрещены.")
        elif cb_data == "prayer_commandments":
            _answer_callback(cb_id)
            send_commandments(chat_id)
        elif cb_data == "evening_ritual":
            _answer_callback(cb_id)
            send_evening_ritual(chat_id)
        elif cb_data.startswith("at_"):
            _at_handle_callback(cb_id, chat_id, user_id, cb_data)
        elif cb_data.startswith("sw_"):
            _sweep_handle_callback(cb_id, chat_id, user_id, cb_data)
        elif _is_admin(user_id):
            _handle_admin_callback(cb_id, chat_id, message_id, cb_data, user_id)
        else:
            _answer_callback(cb_id, "Нет доступа.")
        return "ok", 200

    message = data.get("message") or data.get("channel_post")
    if not message:
        return "ok", 200

    chat_id  = message.get("chat", {}).get("id")
    user_id  = message.get("from", {}).get("id")
    from_obj = message.get("from", {})
    text_raw = message.get("text", "").strip()
    text     = text_raw.lower()

    if not chat_id:
        return "ok", 200

    # Track every user who interacts with the bot
    if user_id:
        try:
            upsert_user(
                user_id,
                username=from_obj.get("username"),
                first_name=from_obj.get("first_name"),
                last_name=from_obj.get("last_name"),
            )
        except Exception as _ue:
            log.warning(f"upsert_user failed: {_ue}")

    if not text:
        return "ok", 200

    # DM = positive chat_id (private chat with bot)
    is_dm = isinstance(chat_id, int) and chat_id > 0

    # ── Autotrade onboarding dialog (DM only, consumes key/size inputs) ──────
    if is_dm and chat_id in _at_onboarding:
        try:
            msg_id = message.get("message_id")
            if _at_handle_text(chat_id, user_id, text_raw, msg_id):
                return "ok", 200
        except Exception as e:
            log.warning(f"autotrade onboarding failed for {user_id}: {e}")
            _at_onboarding.pop(chat_id, None)
            _reply(chat_id, f"❌ Что-то пошло не так. Нажми «🤖 Автотрейдинг» и попробуй заново.")
            return "ok", 200

    # ── Pending "add admin/moderator" state — super-admin just typed an ID ───
    if is_dm and _is_super_admin(user_id) and chat_id in _pending_add_admin:
        _pending_role = _pending_add_admin.pop(chat_id)
        raw_id = text_raw.strip()
        if raw_id.lstrip("-").isdigit():
            new_id = int(raw_id)
            # Try to look up name from users table (may already have interacted)
            u_info = get_user_by_id(new_id) or {}
            add_dynamic_admin(
                new_id,
                username=u_info.get("username"),
                first_name=u_info.get("first_name"),
                added_by=user_id,
                role=_pending_role,
            )
            label = "Модератор" if _pending_role == "moderator" else "Администратор"
            _reply(chat_id,
                   f"✅ {label} `{new_id}` добавлен.\n"
                   f"Ему нужно написать /start чтобы получить панель.")
        else:
            _reply(chat_id, "❌ Не похоже на Telegram ID. Нужно число, например `123456789`.")
        return "ok", 200

    # ── Pending "add autotrade" state — admin typed a user's ID ──────────────
    if is_dm and _is_admin(user_id) and _pending_add_autotrade.pop(chat_id, False):
        raw_id = text_raw.strip()
        if raw_id.lstrip("-").isdigit():
            new_id = int(raw_id)
            at_add_allowed(new_id, added_by=user_id)
            _reply(chat_id,
                   f"✅ Пользователь `{new_id}` добавлен в автотрейдинг.\n"
                   f"Теперь у него в личке с ботом заработает кнопка 🤖 Автотрейдинг.")
            try:
                autotrader._dm(new_id,
                               "🤖 Тебе открыт доступ к автотрейдингу!\n"
                               "Нажми /start и выбери кнопку «🤖 Автотрейдинг» для подключения.")
            except Exception:
                pass
        else:
            _reply(chat_id, "❌ Не похоже на Telegram ID. Нужно число, например `123456789`.")
        return "ok", 200

    # ── Pending "users search" state — admin typed a search query ────────────
    if is_dm and _is_admin(user_id) and _pending_users_search.pop(chat_id, False):
        query = text_raw.strip().lstrip("@")
        _reply(chat_id, f"🔍 Ищу: `{query}`...")
        _back_kb = {"inline_keyboard": [[{"text": "« К панели", "callback_data": "adm_open_new"}]]}
        try:
            total = get_users_count(query)
            users = get_all_users(limit=_USERS_PER_PAGE, offset=0, query=query)
            if not users:
                _send_admin_text(chat_id, f"👥 *Поиск `{query}`*\n\nНикто не найден.", _back_kb)
            else:
                lines = [f"👥 *Поиск `{query}`* — {total} чел.\n"]
                for u in users:
                    fn    = _esc(u.get("first_name") or "")
                    name  = fn.strip() or "—"
                    uname = f"`@{u['username']}`" if u.get("username") else f"`{u['user_id']}`"
                    last  = datetime.fromtimestamp(u["last_seen"], tz=_riga_tz()).strftime("%d.%m %H:%M")
                    lines.append(f"• {name} {uname} `{u['user_id']}` — {last}")
                _send_admin_text(chat_id, "\n".join(lines), _back_kb)
        except Exception as e:
            _send_admin_text(chat_id, f"Ошибка поиска: {e}", _back_kb)
        return "ok", 200

    # ── Setup-history date — only after pressing "Другая дата" (armed state) ──
    # Works in DM and in the signal group (no is_dm gate); a bare date typed
    # without arming the button is intentionally ignored.
    if _is_admin(user_id) and chat_id in _pending_setups_date:
        _pending_setups_date.pop(chat_id, None)
        _send_setups_for_date(chat_id, text_raw.strip())
        return "ok", 200

    # ── Full-report start date — armed by "Своя дата" ────────────────────────
    if _is_admin(user_id) and chat_id in _pending_report_date:
        _pending_report_date.pop(chat_id, None)
        _raw = text_raw.strip()
        _ts = _parse_date_to_ts(_raw)
        if _ts is None:
            _send_admin_text(
                chat_id,
                f"❌ Не понял дату *{_raw}*.\nФормат: `26.07` или `26.07.2026`",
                _KB_ANALYTICS,
            )
        else:
            _build_and_send_report(chat_id, None, _ts, f"с {_raw}")
        return "ok", 200

    # ── Variant-report start date — armed by "Своя дата" in 🧪 Тест фильтров ──
    if _is_admin(user_id) and chat_id in _pending_variant_date:
        _pending_variant_date.pop(chat_id, None)
        _raw = text_raw.strip()
        _ts = _parse_date_to_ts(_raw)
        if _ts is None:
            _send_admin_text(
                chat_id,
                f"❌ Не понял дату *{_raw}*.\nФормат: `03.08` или `03.08.2026`",
                _KB_ANALYTICS,
            )
        else:
            _build_and_send_variant_report(chat_id, None, _ts, f"с {_raw}")
        return "ok", 200

    # ── Pending "manual block" state — admin typed a symbol to block ──────────
    # NOT gated on is_dm (fixed 2026-08-09): the admin panel works in the group
    # too, so the prompt appeared there, the admin typed the symbol there, and
    # this handler silently skipped it — the reported "type a coin and nothing
    # happens". The pending dict is already keyed by chat, and _is_admin still
    # gates it, so the DM requirement protected nothing.
    # Manual ticker for a profit sweep. Checked before the admin block prompt so
    # a user who is also an admin does not have his coin swallowed by that flow.
    approved_amount = _sweep_pending_manual.pop(user_id, None) if is_dm and chat_id == user_id else None
    if approved_amount is not None:
        base = (text_raw or "").strip().upper()
        for q in ("USDC", "USDT"):
            if base.endswith(q):
                base = base[:-len(q)]
        base = base.replace("-", "").replace("/", "").replace("_", "")
        u = at_get(user_id)
        if not base or not u or not u.get("allowed"):
            _reply(chat_id, "Не понял тикер. Нажми кнопку в предложении ещё раз.")
            return "ok", 200
        pnl, available = _sweep_pending(u)
        amount = min(approved_amount, available)
        if pnl is None or amount < PROFIT_SWEEP_MIN_ORDER_USD:
            _reply(chat_id, "Доступная сумма изменилась. Открой «Прибыль и вывод», чтобы проверить её.")
            return "ok", 200
        _sweep_execute_buy(chat_id, user_id, u, base, amount)
        return "ok", 200

    if _is_admin(user_id) and chat_id in _pending_block_chat:
        days = _pending_block_chat.pop(chat_id)
        raw_sym = text_raw.strip().upper().replace("-", "").replace("/", "").replace("_", "")
        # Normalize any quote (USDC display / USDT internal / bare base) → internal USDT
        for q in ("USDC", "USDT"):
            if raw_sym.endswith(q):
                raw_sym = raw_sym[:-len(q)]
                break
        raw_sym = raw_sym + "USDT"
        try:
            set_symbol_block(raw_sym, days=days, reason="Manual block by admin")
            # Was "на {days}ч (24ч)" — days is DAYS, so a 7-day block read as "7ч".
            _reply(chat_id, f"🚫 *{_disp_sym(raw_sym)}* заблокирована: "
                            f"{_block_days_label(days)}.\n"
                            "Открой 🔒 Блок монет чтобы проверить.")
        except Exception as e:
            _reply(chat_id, f"Ошибка: {e}")
        return "ok", 200

    # /start → постоянное меню (у админов расширенное — ЛС и группа; автотрейд-
    # кнопка всё равно только в ЛС, это решает is_dm внутри _send_persistent_menu)
    if text == "/start":
        _send_persistent_menu(chat_id, is_admin=_is_admin(user_id), is_dm=is_dm)

    # 🛠 Кнопка "Админ панель" → инлайн-панель
    elif text == "🛠 админ панель":
        if _is_admin(user_id):
            _send_keyboard(chat_id, "🛠 *TUSA Admin Panel*\nВыбери раздел:")
        else:
            _reply(chat_id, "Нет доступа.")

    # 🤖 Автотрейдинг — только в личке, только для допущенных админом
    elif text == "🛡 режим":
        _reply(chat_id,
               "🛡 *РЕЖИМ ИСПОЛНЕНИЯ*\n\n"
               "Работает замороженная 15m Profit-First модель X-Perp.\n"
               "Сигналы фиксируются по рынку и проверяются одинаково в PAPER и LIVE.\n"
               "Прежний forward-гейт отозван; идёт точная проверка порядка выходов.\n"
               "Нейросеть не принимает торговых решений.\n"
               f"{_execution_state_text()}.\n"
               f"{autotrader._shared_capacity.status_text()}\n\n"
               + _crypto_filter_results() + "\n\n" + _crypto_scan_status_text())

    elif text == "🤖 автотрейдинг":
        if DEPLOYMENT_MODE == "shadow":
            _reply(chat_id, "🛡 Автотрейдинг отключён: идёт forward-проверка в paper-режиме.")
        elif not is_dm:
            _reply(chat_id, "🤖 Автотрейдинг настраивается только в личном чате с ботом.")
        else:
            u = at_get(user_id)
            if not u or not u.get("allowed"):
                _reply(chat_id,
                       f"⛔ У тебя нет права доступа к автотрейдингу.\n"
                       f"Чтобы подключиться — напиши `{AUTOTRADE_CONTACT}`.")
            elif not keystore_ready():
                _reply(chat_id, f"⚠️ Автотрейдинг временно недоступен (техническая настройка). Напиши `{AUTOTRADE_CONTACT}`.")
            elif u.get("api_key_enc") and u.get("size_mode") == "percent":
                _at_show_menu(chat_id, u)
            elif u.get("api_key_enc"):
                _at_onboarding[chat_id] = {"step": "", "data": {}}
                _at_ask_size(chat_id, float(u.get("last_balance") or 0))
            else:
                _at_begin_keys(chat_id)

    # 📋 Открытые сделки
    elif text in ("📋 открытые сделки", "📋 paper-сделки"):
        try:
            sigs = get_open_signals()
            if not sigs:
                _reply(chat_id, "📋 *Открытые сделки*\n\nНет активных позиций.")
            else:
                lines = ["📋 *Открытые сделки*\n"]
                for s in sigs:
                    lines.append(_format_open_signal(s))
                _reply(chat_id, "\n\n".join(lines))
        except Exception as e:
            _reply(chat_id, f"Ошибка: {e}")

    # 📈 Результаты
    elif text in ("📈 результаты", "📈 paper-результаты"):
        try:
            _send_paper_results(chat_id, user_id)
        except Exception as e:
            log.exception("Paper results failed")
            _reply(chat_id, f"Не удалось посчитать результаты: {e}")

    # 📰 Новости на сегодня
    elif text == "📰 новости на сегодня":
        try:
            _reply(chat_id, _format_day_news())
        except Exception as e:
            _reply(chat_id, f"Ошибка: {e}")

    # ❓ Помощь
    elif text == "❓ помощь":
        _reply(
            chat_id,
            "❓ *Как пользоваться ботом*\n\n"
            "📋 *Открытые сделки* — текущая цена, результат от входа, ближайшая цель и стоп.\n"
            "📈 *Результаты* — статистика PAPER. В личке подключённым пользователям доступна история OKX.\n"
            "🛡 *Режим* — активная стратегия и состояние реальных ордеров.\n\n"
            "*Как читать сигнал*\n"
            "LONG — ожидается рост, SHORT — снижение. Вход фиксируется по рыночной цене "
            "X-Perp в момент сигнала. Стоп равен 1R; первая цель фиксирует малую часть, "
            "остаток ведётся к дальней цели по правилам модуля.\n\n"
            "*Как считаются результаты*\n"
            "Доля прибыльных = прибыльные / закрытые. Открытые сделки в неё не входят. "
            "Модель депозита использует выбранный клиентом процент маржи и плечо ×10.\n\n"
            "🧪 PAPER — виртуальная сделка для forward-проверки. Биржевой ордер не создаётся.")

    # /admin works in groups too; group privacy mode still delivers commands.
    elif text.startswith("/admin") or text in ("admin", "admin panel", "panel"):
        if _is_admin(user_id):
            _send_keyboard(chat_id, "🛠 *TUSA Admin Panel*\nВыбери раздел:")
        else:
            _reply(chat_id, "Нет доступа.")

    # /status — подробный статус
    elif text in ("/status", "/старт"):
        _reply(chat_id,
               f"🤖 *TUSA CRYPTO BOT*\n"
               f"🧪 Режим: *{DEPLOYMENT_MODE.upper()}*\n"
               f"⏱ Интервал: {SCAN_INTERVAL_MINUTES} мин\n"
               f"📊 Сигналов в кэше: {len(_signal_cache)}\n"
               f"💾 Данные: OKX\n"
               f"🧩 Решение: 15m Profit-First HGB\n"
               f"🛡 {_execution_state_text()}\n\n"
               f"{_crypto_scan_status_text()}")

    # /stats — тот же проверяемый расчёт, что и у кнопки.
    elif text in ("/stats", "/статистика"):
        try:
            _send_paper_results(chat_id, user_id)
        except Exception as e:
            log.exception("Paper stats command failed")
            _reply(chat_id, f"Не удалось посчитать результаты: {e}")

    return "ok", 200


def _reply(chat_id: int, text: str):
    """Send a reply to a specific chat. Falls back to plain text when Telegram
    rejects the Markdown (e.g. an unbalanced `_` from a @username)."""
    try:
        resp = _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=10,
        )
        if resp.status_code != 200 and "parse" in _telegram_error(resp).lower():
            _requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                json={"chat_id": chat_id, "text": text},
                timeout=10,
            )
    except Exception as e:
        log.warning(f"Reply failed: {e}")


# ── Signal deduplication cache ────────────────────────────────────────────────
# Prevents sending the same signal for the same coin repeatedly.
# Format: { "BTCUSDT": ("LONG", 1714000000.0) }
_signal_cache: dict[str, tuple[str, float]] = {}

# ── News alert deduplication cache ────────────────────────────────────────────
# Prevents re-sending the same major event alert for 6 hours.
# Format: { "event name": timestamp_sent }
_news_alert_cache: dict[str, float] = {}
_NEWS_ALERT_COOLDOWN_HOURS = 6

# ── Scan-pause state ───────────────────────────────────────────────────────────
# Send "scan paused" only on the FIRST blocked scan, "scan resumed" when it lifts.
_scan_paused: bool = False

# The scheduler fires the position monitor and the signal scan on the same
# minute.  APScheduler may run them on different worker threads, so the scan
# could otherwise read the book before this minute's TP/SL closes were stored.
# Serialise both paths and make run_scan reconcile the book itself before it
# evaluates exposure and the daily loss pause.
_portfolio_state_lock = threading.RLock()

# ── Live price cache ───────────────────────────────────────────────────────────
# Updated every 1 min by _check_open_signals() from kline close data.
# Used by _format_open_signal() so "open trades" never makes a live API call.
_last_prices: dict[str, float] = {}  # symbol → last known close price


def _cooldowns_load() -> None:
    """Restore both cooldown caches from the DB at boot.

    They used to live only in process memory, so every redeploy silently reset
    SIGNAL_COOLDOWN_HOURS and REJECT_COOLDOWN_HOURS to zero — and this project
    redeploys often. The open-position guard (get_open_signals) covered the
    worst case, but a coin whose trade had already CLOSED could be re-signalled
    immediately after a restart, and a setup Claude had just rejected could be
    re-asked on the very next scan.
    """
    global _signal_cache, _reject_cache
    try:
        raw = get_bot_state("cooldown_signals")
        if raw:
            _signal_cache = {k: (v[0], float(v[1])) for k, v in json.loads(raw).items()}
        raw = get_bot_state("cooldown_rejects")
        if raw:
            _reject_cache = {tuple(k.split("|", 1)): (float(v[0]), float(v[1]), float(v[2]))
                             for k, v in json.loads(raw).items()}
        log.info(f"Cooldowns restored: {len(_signal_cache)} signal, {len(_reject_cache)} reject")
    except Exception as e:
        log.warning(f"Cooldown restore failed (starting empty): {e}")


def _cooldowns_save() -> None:
    """Persist both caches. Called after every mutation — they are tiny
    (bounded by the scanned universe) and a scan is minutes apart."""
    try:
        set_bot_state("cooldown_signals", json.dumps(
            {k: [v[0], v[1]] for k, v in _signal_cache.items()}))
        set_bot_state("cooldown_rejects", json.dumps(
            {f"{k[0]}|{k[1]}": [v[0], v[1], v[2]] for k, v in _reject_cache.items()}))
    except Exception as e:
        log.warning(f"Cooldown save failed: {e}")


def _cache_signal(symbol: str, direction: str):
    _signal_cache[f"{symbol}|{direction}"] = (direction, time.time())
    _cooldowns_save()


def _venue_signal_on_cooldown(symbol: str, direction: str, now: float | None = None) -> bool:
    """Match the frozen portfolio's three-hour symbol+direction cooldown."""
    now = time.time() if now is None else float(now)
    for key in (f"{symbol}|{direction}", symbol):
        cached = _signal_cache.get(key)
        if cached and cached[0] == direction \
                and now - float(cached[1]) < SIGNAL_COOLDOWN_HOURS * 3600:
            return True
    return False


def _venue_daily_loss_pause() -> bool:
    day_start = int(time.time() // 86400) * 86400
    return (VENUE_LOSS_PAUSE_STREAK > 0
            and get_today_sl_streak(day_start, live_only=DEPLOYMENT_MODE == 'live')
            >= VENUE_LOSS_PAUSE_STREAK)


# ── Reject cooldown ────────────────────────────────────────────────────────────
# Claude said NO TRADE → the setup used to come back on EVERY 5-min scan at the
# same price, and его non-determinism eventually approved one of the retries
# (seen live: BASED rejected twice as overbought chop at 10:01/10:06, approved
# 10:11 at the identical entry — then stopped out). Cooldown: same symbol +
# direction is not re-asked while price stays within 1 ATR of the rejected
# entry, for REJECT_COOLDOWN_HOURS. Price escaping the zone = new situation.
# {(symbol, direction): (rejected_price, atr, ts)}
_reject_cache: dict = {}


# ── Open-signal monitor (updates TP/SL hits in DB) ────────────────────────────
def _slice_candles_from_open(candles: dict, after_ts: float) -> dict:
    """Return only candles that opened after after_ts to avoid counting pre-entry moves."""
    idxs = [i for i, ts in enumerate(candles.get("time", [])) if float(ts) >= float(after_ts)]
    return {k: [v[i] for i in idxs] for k, v in candles.items()}


def _post_tp1_trail_mult(direction: str, entry: float, tp1: float, tp2: float,
                         high: float, low: float, close: float) -> float:
    """Context-aware runner trail chosen from the TP1-acceptance candle (post_tp1_v2).

    Strong follow-through past TP1 (close or wick well into the TP1→TP2 leg) → trail
    WIDE so the winner can run. Weak/rejected acceptance (closed back below TP1) →
    trail TIGHT to lock the gain. Falls back to the flat TRAIL_ATR_MULT for other
    exit profiles. Validated: lets winners run while bounding give-back.
    """
    base = max(0.0, float(TRAIL_ATR_MULT))
    if str(EXIT_PROFILE).lower() != "post_tp1_v2":
        return base
    leg = abs(float(tp2) - float(tp1))
    if leg <= 0:
        return base
    if str(direction).upper() == "LONG":
        close_progress = (float(close) - float(tp1)) / leg
        wick_progress  = (float(high) - float(tp1)) / leg
        failed_close   = float(close) < float(tp1)
    else:
        close_progress = (float(tp1) - float(close)) / leg
        wick_progress  = (float(tp1) - float(low)) / leg
        failed_close   = float(close) > float(tp1)
    if close_progress >= POST_TP1_STRONG_CLOSE_PROGRESS or wick_progress >= POST_TP1_STRONG_WICK_PROGRESS:
        return max(base, float(POST_TP1_STRONG_TRAIL_ATR_MULT))
    if failed_close or close_progress <= POST_TP1_WEAK_CLOSE_PROGRESS:
        return min(base, float(POST_TP1_WEAK_TRAIL_ATR_MULT))
    return base


def _tp1_volume_parallel_r(sig: dict, *, realized_r: float | None,
                           reached_tp1: bool, entry: float, sl: float,
                           tp1: float) -> float | None:
    """Final R of the frozen volume-bank challenger, alongside the baseline."""
    if sig.get("strategy_tp1_volume_threshold") is None or realized_r is None:
        return None
    baseline = float(realized_r)
    extra_fraction = float(sig.get("tp1_extra_close_frac") or 0.0)
    if not reached_tp1 or extra_fraction <= 0:
        return round(baseline, 4)
    extra_price = sig.get("tp1_extra_exit_price")
    base_fraction = float(sig.get("strategy_tp1_close_frac") or 0.0)
    risk = abs(float(entry) - float(sl))
    if extra_price is None or risk <= 0 or base_fraction >= 1:
        return round(baseline, 4)
    sign = 1.0 if str(sig.get("direction")) == "LONG" else -1.0
    extra_r = sign * (float(extra_price) - float(entry)) / risk
    runner_r = (
        baseline - base_fraction * float(abs(tp1 - entry) / risk)
    ) / (1.0 - base_fraction)
    return tp1_volume_candidate_r(
        tp1_fraction=base_fraction,
        tp1_r=abs(tp1 - entry) / risk,
        extra_fraction=extra_fraction,
        extra_r=extra_r,
        runner_r=runner_r,
    )


def _deep_feed_breached(symbol: str, sl: float, direction: str,
                        monitor_from: float, candle_lim: int,
                        stop_close_confirm=None, bar_seconds: int = 900):
    """Did the DEEP global feed also breach this stop? None = unknown.

    One implementation for two callers: the sl_xperp_only diagnostic and
    the optional STOP_REQUIRE_GLOBAL_CONFIRM gate. The stop rule already
    exists in three places in this project; it does not need a fourth.

    Compares like with like: under a close-confirmed stop the X-Perp side
    triggered on a CLOSE, so asking the deep feed only for a wick touch
    would answer a different, near-always-yes question.
    """
    try:
        if int(bar_seconds) == 300:
            g = get_klines(symbol, interval="5m", limit=candle_lim,
                           interval_sec=300)
        else:
            g = get_klines(symbol, limit=candle_lim)
        gd = _slice_candles_from_open(g, monitor_from)
        close_confirm = (STOP_CLOSE_CONFIRM if stop_close_confirm is None
                         else bool(stop_close_confirm))
        if close_confirm:
            return any((float(x) <= sl) if direction == "LONG" else (float(x) >= sl)
                       for x in gd.get("close", []))
        if direction == "LONG":
            return any(float(x) <= sl for x in gd.get("low", []))
        return any(float(x) >= sl for x in gd.get("high", []))
    except Exception as _we:
        log.debug(f"  deep-feed stop check failed {symbol}: {_we}")
        return None


def _is_native_xperp_signal(row: dict) -> bool:
    # The crypto journal persists the router's reason on every generated row.
    return str(row.get("reason") or "").startswith((
        "Frozen X-Perp module: ", "Forward X-Perp shadow module: "))


def _check_open_signals():
    """For each OPEN signal in DB, fetch current price and update status."""
    active_signals = get_open_signals()
    if not active_signals:
        return

    now = time.time()
    notifications = []

    def queue_private(user_id, message):
        notifications.append((autotrader._dm, (user_id, message)))

    for sig in active_signals:
        try:
            opened_at  = float(sig["opened_at"])
            native_signal = _is_native_xperp_signal(sig)
            age_hours  = (now - opened_at) / 3600
            bar_seconds = max(60, int(sig.get("strategy_bar_seconds") or 900))
            bars_per_hour = max(1, int(round(3600 / bar_seconds)))
            candle_lim = max(8, min(620, int(age_hours * bars_per_hour) + 6))
            if sig.get("strategy_tp1_volume_threshold") is not None:
                candle_lim = max(candle_lim, min(
                    620, int(age_hours * bars_per_hour)
                    + TP1_VOLUME_LOOKBACK + 6))
            # Judge TP/SL on the X-Perp (user's actual market) — its wicks are
            # what the user's position really experiences. Legacy global signals
            # can still use their original feed when X-Perp data is unavailable.
            # include_forming=True: catch SL/TP touches within the current still-
            # forming 15m candle instead of waiting up to ~15min (avg ~7.5min) for
            # it to close — was causing the SL_HIT notification to lag the real
            # exchange-side stop fill by minutes (found 2026-07-22, live report).
            interval = ("5m" if bar_seconds == 300
                        else "1h" if bar_seconds == 3600 else "15m")
            df_all = get_klines_xperp(
                sig["symbol"], limit=candle_lim, include_forming=True,
                interval=interval)
            if not (df_all and df_all.get("close")) and native_signal:
                log.warning("Native exit data unavailable for %s; retrying on OKX",
                            sig["symbol"])
                continue
            if not df_all:
                if bar_seconds == 300:
                    df_all = get_klines(
                        sig["symbol"], interval="5m", limit=candle_lim,
                        interval_sec=300, closed_only=False)
                elif bar_seconds == 3600:
                    df_all = get_klines(
                        sig["symbol"], interval="1h", limit=candle_lim,
                        interval_sec=3600, closed_only=False)
                else:
                    df_all = get_klines(sig["symbol"], limit=candle_lim)

            # Cache last close price — used by "open trades" display (no extra API call)
            if df_all.get("close"):
                _last_prices[sig["symbol"]] = df_all["close"][-1]

            status    = sig["status"]
            direction = sig["direction"]
            entry     = float(sig["entry_price"])
            tp1, tp2, sl = float(sig["tp1"]), float(sig["tp2"]), float(sig["sl"])
            runner_mode = str(sig.get("strategy_runner_mode") or "").lower()
            fixed_be_runner = runner_mode == "fixed_be"
            single_target = runner_mode == "single_target"

            # Inspect only candles that opened after signal time (OPEN)
            # or after TP1 was recorded (TP1_PARTIAL) to avoid pre-entry moves
            if status == "OPEN":
                monitor_from = (math.floor(opened_at / bar_seconds) * bar_seconds
                                if native_signal else float(sig.get("strategy_entry_bar_ts") or opened_at))
            elif fixed_be_runner:
                monitor_from = float(sig.get("runner_activation_bar_ts")
                                     or sig.get("tp1_hit_at") or opened_at)
            else:
                monitor_from = float(sig.get("tp1_hit_at") or opened_at)
            df = _slice_candles_from_open(df_all, monitor_from)
            native_bar_monitor = native_signal and bar_seconds in (300, 900, 3600)
            if native_bar_monitor and (status == "OPEN" or fixed_be_runner):
                from src.binance_client import (get_xperp_entry_minutes, get_xperp_entry_seconds,
                                                get_xperp_entry_second_trades)
                from src.entry_window import EntryWindowUnavailable, clip_native_entry_bar, resolve_fixed_runner_conflict

                def load_minutes(start, end):
                    return get_xperp_entry_minutes(sig['symbol'], start, end)

                def load_seconds(start):
                    return get_xperp_entry_seconds(sig['symbol'], start)

                def load_trades(start):
                    return get_xperp_entry_second_trades(sig['symbol'], start)

                try:
                    df = clip_native_entry_bar(df, opened_at=opened_at, bar_seconds=bar_seconds,
                        direction=direction, sl=sl, tp1=tp1, tp2=tp2, now=time.time(),
                        load_minutes=load_minutes, load_seconds=load_seconds, load_second_trades=load_trades)
                except Exception as exc:
                    reason = str(exc) if type(exc) is EntryWindowUnavailable else type(exc).__name__
                    log.warning('Native entry-window verification deferred #%s (%s)', sig['id'], reason)
                    continue

            # A stock-style session expiry and the crypto 72-bar expiry are
            # strategy data, not global bot settings.  Trim first so a delayed
            # poll can never award a target touched only after the tested exit.
            expire_at = float(sig.get("strategy_expire_at") or 0.0)
            if expire_at:
                keep = [i for i, stamp in enumerate(df.get("time", []))
                        if float(stamp) < expire_at]
                df = {key: [values[i] for i in keep]
                      for key, values in df.items()}
            max_bars = int(sig.get("strategy_max_bars") or 0)
            max_bars_reached = False
            if max_bars > 0:
                strategy_start = float(sig.get("strategy_entry_bar_ts")
                                       or math.floor(opened_at / bar_seconds) * bar_seconds)
                strategy_end = strategy_start + max_bars * bar_seconds
                max_bars_reached = now >= strategy_end
                keep = [i for i, stamp in enumerate(df.get("time", []))
                        if float(stamp) < strategy_end]
                df = {key: [values[i] for i in keep] for key, values in df.items()}

            new_status   = None
            realized_r   = None
            crossed_tp1_before_close = False
            runner_trail_atr_mult = None   # frozen at TP1 candle, reused next cycles
            runner_activation_bar_ts = None
            live_trail_stop = None         # current trail level → autotrade SL amend
            exit_px      = df_all["close"][-1] if df_all.get("close") else entry

            # Runner exit after TP1 (post_tp1_v2): keep TP1_CLOSE_FRAC of the position
            # closed at TP1, trail the rest by a context-chosen ATR multiple.
            atr        = float(sig.get("atr") or 0.0)
            risk       = abs(entry - sl)
            tp1_r      = (abs(tp1 - entry) / risk) if risk > 0 else 0.0
            tp2_r      = (abs(tp2 - entry) / risk) if risk > 0 else 0.0
            strategy_frac = sig.get("strategy_tp1_close_frac")
            tp1_close_frac = max(0.0, min(1.0, float(
                TP1_CLOSE_FRAC if strategy_frac is None else strategy_frac)))
            runner_frac    = 1.0 - tp1_close_frac
            use_trail  = (TRAIL_RUNNER_ENABLED and atr > 0 and risk > 0
                          and not fixed_be_runner)
            strategy_stop = sig.get("strategy_stop_on_close")
            stop_close_confirm = (STOP_CLOSE_CONFIRM if strategy_stop is None
                                  else bool(strategy_stop))
            best_price = entry   # running peak since TP1
            # Trail multiple: reuse the one frozen at the TP1 candle; legacy rows
            # without it fall back to the flat base and recompute on first bar below.
            stored_trail_mult = sig.get("runner_trail_atr_mult")
            if stored_trail_mult not in (None, ""):
                try:
                    trail_atr_mult = max(0.0, float(stored_trail_mult))
                except (TypeError, ValueError):
                    trail_atr_mult = max(0.0, float(TRAIL_ATR_MULT))
            else:
                trail_atr_mult = max(0.0, float(TRAIL_ATR_MULT))

            def _record_volume_bank_if_ready() -> None:
                """Freeze one completed TP1-bar observation for the challenger."""
                if (not fixed_be_runner
                        or sig.get("strategy_tp1_volume_threshold") is None
                        or sig.get("tp1_hit_volume_ratio") is not None):
                    return
                activation = float(sig.get("runner_activation_bar_ts") or 0.0)
                if activation <= 0:
                    return
                observed = tp1_volume_observation(
                    df_all, activation_ts=activation,
                    bar_seconds=bar_seconds, now=now)
                if observed is None:
                    return
                price = float(observed["exit_price"])
                # At the next open, breakeven and TP2 have priority.
                if not min(entry, tp2) < price < max(entry, tp2):
                    return
                threshold = float(sig["strategy_tp1_volume_threshold"])
                configured_extra = float(
                    sig.get("strategy_tp1_extra_close_frac") or 0.0)
                extra = (configured_extra
                         if float(observed["volume_ratio"]) < threshold else 0.0)
                inserted = record_tp1_volume_observation(
                    sig["id"], volume_ratio=float(observed["volume_ratio"]),
                    extra_fraction=extra,
                    exit_price=float(observed["exit_price"]),
                    observed_at=float(observed["observed_at"]))
                if inserted:
                    sig["tp1_hit_volume_ratio"] = float(observed["volume_ratio"])
                    sig["tp1_extra_close_frac"] = extra
                    sig["tp1_extra_exit_price"] = float(observed["exit_price"])
                    sig["tp1_extra_exit_at"] = float(observed["observed_at"])
                    log.info(
                        "  Signal #%s %s volume-bank shadow: %.3fx, extra %.0f%%",
                        sig["id"], sig["symbol"],
                        float(observed["volume_ratio"]), 100.0 * extra)

            from src.live_accounting import trailing_observation, marked_r
            if not df_all.get('close'):
                continue
            latest_quote = float(df_all['close'][-1])
            from src.candle_evidence import bar_has_trade, traded_bars
            trade_df = traded_bars(df)
            fresh_quote = bar_has_trade(df_all, len(df_all['close']) - 1)
            if status == 'TP1_PARTIAL' and use_trail and trade_df.get('close'):
                live_trail_stop, crossed = trailing_observation(trade_df, direction=direction,
                    entry=entry, atr=atr, multiple=trail_atr_mult, quote=latest_quote)
                if not fresh_quote:
                    live_trail_stop, crossed = None, False
                resting_tp2_hit = (max(trade_df['high']) >= tp2
                    if direction == 'LONG' else min(trade_df['low']) <= tp2)
                if resting_tp2_hit or crossed:
                    new_status = 'TP2_HIT' if resting_tp2_hit else 'TP1_TRAIL'
                    exit_px = tp2 if resting_tp2_hit else latest_quote
                    realized_r = marked_r(direction=direction, entry=entry,
                        exit_price=exit_px, sl=sl, tp1=tp1,
                        tp1_fraction=tp1_close_frac, reached_tp1=True)
            _conf_flags = df.get("confirmed") or []
            activation_ts = float(sig.get("runner_activation_bar_ts") or 0.0)
            for i in range(0 if status == "TP1_PARTIAL" and use_trail else len(df.get("close", []))):
                if not bar_has_trade(df, i):
                    continue
                opening = float(df["open"][i])
                high  = float(df["high"][i])
                low   = float(df["low"][i])
                close = float(df["close"][i])
                stamp = float(df["time"][i])
                strategy_bar = math.floor(stamp/bar_seconds)*bar_seconds if native_signal else stamp
                exit_px = close
                # Close-confirmed stop: the level must be breached by a CLOSED
                # candle's close, not by a wick. Unconfirmed (still-forming)
                # candles can never trigger it — their "close" is just the
                # current price, which is exactly the intrabar touch we mean to
                # ignore.
                #
                # Only get_klines_xperp() builds these flags; the global-feed
                # fallback beside it does not. Defaulting to "confirmed" there
                # made the LAST bar — always the forming one — able to trigger
                # the stop on its running price, so on that path the rule
                # silently became touch-the-level while backtest.py still
                # required a closed bar. Without flags, assume every bar but the
                # last is closed.
                if i < len(_conf_flags):
                    _is_confirmed = bool(_conf_flags[i])
                else:
                    _is_confirmed = i < len(df["close"]) - 1
                # A close-confirmed strategy still has a real exchange disaster
                # stop. Replay that backstop before any target so one wide bar
                # cannot be booked as TP2 after the exchange would have exited.
                _hard_stop = sl
                _hard_stop_breached = False
                if stop_close_confirm and risk > 0:
                    _backstop_r = max(1.0, float(STOP_EXCHANGE_BACKSTOP_R))
                    _hard_stop = (entry - risk * _backstop_r
                                  if direction == "LONG"
                                  else entry + risk * _backstop_r)
                    _hard_stop_breached = (
                        low <= _hard_stop if direction == "LONG"
                        else high >= _hard_stop)
                _close_stop_breached = stop_close_confirm and _is_confirmed and (
                    close <= sl if direction == "LONG" else close >= sl)
                # A stop-market fills beyond its trigger when a later candle
                # opens through the level.  The exact audits already price
                # this at the candle open; the live monitor previously booked
                # an impossible exact -1R.  Exclude the first observed bar so
                # its pre-publication path can never be mistaken for a gap.
                _post_entry_bar = stamp > monitor_from
                _gap_stop_breached = (
                    not stop_close_confirm and _post_entry_bar and (
                        opening <= sl if direction == "LONG" else opening >= sl))
                _sl_breached = (_hard_stop_breached or _close_stop_breached
                                if stop_close_confirm else
                                (_gap_stop_breached or
                                 (low <= sl if direction == "LONG" else high >= sl)))
                _sl_exit_px = (_hard_stop if _hard_stop_breached else
                               close if stop_close_confirm else sl)
                _sl_r = -1.0
                if _gap_stop_breached and risk > 0:
                    _sl_exit_px = opening
                    _sl_r = round(
                        ((_sl_exit_px - entry) if direction == "LONG" else
                         (entry - _sl_exit_px)) / risk,
                        4,
                    )
                if stop_close_confirm and risk > 0:
                    _sl_r = round(
                        ((_sl_exit_px - entry) if direction == "LONG" else (entry - _sl_exit_px)) / risk,
                        4,
                    )

                same_activation_bar = fixed_be_runner and activation_ts and strategy_bar <= activation_ts
                if native_bar_monitor and fixed_be_runner and not stop_close_confirm and risk > 0:
                    before_tp1 = status == "OPEN"
                    tp_level = tp1 if before_tp1 else tp2
                    active_stop = sl if before_tp1 or same_activation_bar else entry
                    two_touches = (low <= active_stop and high >= tp_level if direction == "LONG"
                                   else high >= active_stop and low <= tp_level)
                    if two_touches:
                        outcome, exit_px, reached = resolve_fixed_runner_conflict(
                            df, i, direction=direction, stop=active_stop, tp1=tp1, tp2=tp2,
                            reached_tp1=not before_tp1, strategy_seconds=bar_seconds, now=now,
                            load_minutes=load_minutes, load_seconds=load_seconds, load_second_trades=load_trades)
                        crossed_tp1_before_close = before_tp1 and reached
                        if crossed_tp1_before_close:
                            runner_activation_bar_ts = strategy_bar
                        if outcome == "target":
                            new_status = "TP2_HIT"
                        elif not reached:
                            new_status = "SL_HIT"
                        elif before_tp1 or same_activation_bar:
                            new_status = "TP1_STOP"
                        else:
                            new_status = "BREAKEVEN"
                        realized_r = marked_r(direction=direction, entry=entry, exit_price=exit_px,
                                             sl=sl, tp1=tp1, tp1_fraction=tp1_close_frac, reached_tp1=reached)
                        break

                if status == "OPEN":
                    if direction == "LONG":
                        if _sl_breached:          realized_r = _sl_r; new_status, exit_px = "SL_HIT", _sl_exit_px;  break
                        if high >= tp2:
                            crossed_tp1_before_close = True
                            runner_trail_atr_mult = _post_tp1_trail_mult(
                                direction, entry, tp1, tp2, high, low, close)
                            if fixed_be_runner:
                                runner_activation_bar_ts = strategy_bar
                            realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                            new_status, exit_px = "TP2_HIT", tp2; break
                        if high >= tp1:
                            runner_trail_atr_mult = _post_tp1_trail_mult(direction, entry, tp1, tp2, high, low, close)
                            if fixed_be_runner:
                                runner_activation_bar_ts = strategy_bar
                            new_status, exit_px = "TP1_PARTIAL", tp1; break
                    else:
                        if _sl_breached:          realized_r = _sl_r; new_status, exit_px = "SL_HIT", _sl_exit_px;  break
                        if low <= tp2:
                            crossed_tp1_before_close = True
                            runner_trail_atr_mult = _post_tp1_trail_mult(
                                direction, entry, tp1, tp2, high, low, close)
                            if fixed_be_runner:
                                runner_activation_bar_ts = strategy_bar
                            realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                            new_status, exit_px = "TP2_HIT", tp2; break
                        if low <= tp1:
                            runner_trail_atr_mult = _post_tp1_trail_mult(direction, entry, tp1, tp2, high, low, close)
                            if fixed_be_runner:
                                runner_activation_bar_ts = strategy_bar
                            new_status, exit_px = "TP1_PARTIAL", tp1; break

                elif status == "TP1_PARTIAL":
                    if use_trail:
                        # Recompute the trail on the first bar for legacy rows missing it.
                        if i == 0 and stored_trail_mult in (None, ""):
                            trail_atr_mult = _post_tp1_trail_mult(direction, entry, tp1, tp2, high, low, close)
                        if direction == "LONG":
                            best_price = max(best_price, high)
                            trail_stop = max(entry, best_price - atr * trail_atr_mult)
                            live_trail_stop = trail_stop
                            if low <= trail_stop:
                                runner_r   = max(0.0, (trail_stop - entry) / risk)
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, runner_r)
                                new_status, exit_px = "TP1_TRAIL", trail_stop; break
                            if high >= tp2:
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                new_status, exit_px = "TP2_HIT", tp2; break
                        else:
                            best_price = min(best_price, low)
                            trail_stop = min(entry, best_price + atr * trail_atr_mult)
                            live_trail_stop = trail_stop
                            if high >= trail_stop:
                                runner_r   = max(0.0, (entry - trail_stop) / risk)
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, runner_r)
                                new_status, exit_px = "TP1_TRAIL", trail_stop; break
                            if low <= tp2:
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                new_status, exit_px = "TP2_HIT", tp2; break
                    else:
                        # Fixed runner: TP2 remains active on the TP1 bar, while
                        # breakeven starts only on the next strategy bar.
                        if direction == "LONG":
                            if same_activation_bar:
                                if low <= sl:
                                    realized_r = blended_r(
                                        tp1_close_frac, tp1_r,
                                        runner_frac, -1.0)
                                    new_status, exit_px = "TP1_STOP", sl
                                    break
                                if high >= tp2:
                                    realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                    new_status, exit_px = "TP2_HIT", tp2; break
                                _record_volume_bank_if_ready()
                                continue
                            if low <= entry:
                                be_fill = min(opening, entry) if _post_entry_bar else entry
                                realized_r = marked_r(
                                    direction=direction, entry=entry, exit_price=be_fill,
                                    sl=sl, tp1=tp1, tp1_fraction=tp1_close_frac, reached_tp1=True)
                                new_status, exit_px = "BREAKEVEN", be_fill; break
                            if high >= tp2:
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                new_status, exit_px = "TP2_HIT", tp2; break
                        else:
                            if same_activation_bar:
                                if high >= sl:
                                    realized_r = blended_r(
                                        tp1_close_frac, tp1_r,
                                        runner_frac, -1.0)
                                    new_status, exit_px = "TP1_STOP", sl
                                    break
                                if low <= tp2:
                                    realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                    new_status, exit_px = "TP2_HIT", tp2; break
                                _record_volume_bank_if_ready()
                                continue
                            if high >= entry:
                                be_fill = max(opening, entry) if _post_entry_bar else entry
                                realized_r = marked_r(
                                    direction=direction, entry=entry, exit_price=be_fill,
                                    sl=sl, tp1=tp1, tp1_fraction=tp1_close_frac, reached_tp1=True)
                                new_status, exit_px = "BREAKEVEN", be_fill; break
                            if low <= tp2:
                                realized_r = blended_r(tp1_close_frac, tp1_r, runner_frac, tp2_r)
                                new_status, exit_px = "TP2_HIT", tp2; break

            strategy_expired = (max_bars_reached
                                or bool(expire_at and now >= expire_at))
            global_expired = (not max_bars and not expire_at
                              and age_hours > SIGNAL_EXPIRY_HOURS)
            if new_status is None and (strategy_expired or global_expired):
                new_status = "TP1_EXPIRED" if status == "TP1_PARTIAL" else "EXPIRED"
                exit_px = (float(df["close"][-1])
                           if strategy_expired and df.get("close") else latest_quote)
                realized_r = marked_r(
                    direction=direction, entry=entry, exit_price=exit_px,
                    sl=sl, tp1=tp1, tp1_fraction=tp1_close_frac,
                    reached_tp1=status == 'TP1_PARTIAL')

            # Optional second opinion before closing: the position trades on the
            # X-Perp, but the levels come from the deep feed and so does every
            # figure the model reports. With this on, a stop needs both to agree.
            # Default off -- see STOP_REQUIRE_GLOBAL_CONFIRM in config.py for the
            # measured share of X-Perp-only stops and the risk of holding on.
            _deep_ok = None
            if new_status == "SL_HIT":
                from config import STOP_REQUIRE_GLOBAL_CONFIRM as _REQ_DEEP
                _deep_ok = _deep_feed_breached(sig["symbol"], sl, direction,
                                               monitor_from, candle_lim,
                                               stop_close_confirm, bar_seconds)
                if (_REQ_DEEP and _deep_ok is False
                        and not (stop_close_confirm and _hard_stop_breached)):
                    log.info(f"  #{sig['id']} {sig['symbol']} — стоп только на X-Perp, "
                             f"глубокий фид не подтверждает, держим")
                    new_status = None
            if new_status == 'SL_HIT' and stop_close_confirm:
                if not _hard_stop_breached:
                    exit_px = latest_quote
                realized_r = marked_r(direction=direction, entry=entry,
                    exit_price=exit_px, sl=sl, tp1=tp1)
            if new_status:
                volume_candidate_r = None
                if sig.get("strategy_tp1_volume_threshold") is not None:
                    volume_candidate_r = _tp1_volume_parallel_r(
                        sig, realized_r=realized_r,
                        reached_tp1=(status == "TP1_PARTIAL"
                                     or crossed_tp1_before_close),
                        entry=entry, sl=sl, tp1=tp1)
                # Preserve a verified TP1 and its notification when the same
                # poll also establishes the position's terminal outcome.
                if (crossed_tp1_before_close and status == "OPEN"
                        and not single_target):
                    update_signal_status(
                        sig["id"], "TP1_PARTIAL", tp1,
                        runner_trail_atr_mult=runner_trail_atr_mult,
                        runner_activation_bar_ts=runner_activation_bar_ts)
                    log.info(f"  Signal #{sig['id']} {sig['symbol']} → TP1_PARTIAL (same poll as {new_status})")
                    notifications.append((send_signal_update, (sig, "TP1_PARTIAL", tp1)))
                observed_at = time.time() if new_status == "TP1_PARTIAL" else None
                update_signal_status(sig["id"], new_status, exit_px, realized_r=realized_r,
                                     runner_trail_atr_mult=runner_trail_atr_mult,
                                     runner_activation_bar_ts=runner_activation_bar_ts,
                                     tp1_volume_candidate_r=volume_candidate_r)
                # SL-wick diagnostic: was this stop a real reversal (deep global
                # feed also breached SL) or thin-X-Perp execution noise (only the
                # X-Perp wicked to it)? Shadow-only, no trade effect.
                if new_status == "SL_HIT" and _deep_ok is not None:
                    set_sl_xperp_only(sig["id"], 0 if _deep_ok else 1)
                log.info(f"  Signal #{sig['id']} {sig['symbol']} → {new_status}")
                notifications.append((send_signal_update, (sig, new_status, exit_px)))
                # Autotrade: mirror the transition on the exchange (close /
                # start-trailing) for every user holding this signal live.
                try:
                    exchange_signal = dict(sig, tp1_hit_at=observed_at) if observed_at is not None else sig
                    autotrader.mirror_transition(exchange_signal, new_status, exit_px, notify=queue_private)
                except Exception as _ae:
                    log.warning(f"  Autotrade mirror failed #{sig['id']}: {_ae}")
            elif status == "TP1_PARTIAL" and live_trail_stop is not None:
                # No transition, trail may have moved — sync users' exchange SL.
                try:
                    autotrader.update_trailing(sig, live_trail_stop)
                except Exception as _ae:
                    log.warning(f"  Autotrade trail sync failed #{sig['id']}: {_ae}")

        except Exception as e:
            log.warning(f"  Could not check signal #{sig['id']}: {e}")

    for deliver, args in notifications:
        try:
            deliver(*args)
        except Exception as exc:
            log.warning("Signal lifecycle notification failed (%s)", type(exc).__name__)



# ── Exact counterfactual tracker for blocked venue setups ────────────────────
def _fixed_be_counterfactual(setup: dict, candles: dict, *, require_ordered_candles=False):
    """Replay a fixed-runner setup with breakeven active from the next bar.

    Unsent setups have no chronologically verified execution path. Use the
    original stop inside the TP1 candle and breakeven from the next candle.
    Ambiguous bars use conservative precedence unless ordered evidence is
    required by the caller, in which case they remain unverified.
    """
    direction = str(setup["direction"])
    sign = 1.0 if direction == "LONG" else -1.0
    entry = float(setup["entry_price"])
    stop = float(setup["sl"])
    tp1 = float(setup["tp1"])
    tp2 = float(setup["tp2"])
    risk = abs(entry - stop)
    if risk <= 0:
        raise ValueError("blocked setup has no positive stop distance")
    fraction = max(0.0, min(1.0, float(
        setup.get("strategy_tp1_close_frac") or 0.0)))
    tp1_r = sign * (tp1 - entry) / risk
    tp2_r = sign * (tp2 - entry) / risk
    stop_on_close = bool(setup.get("strategy_stop_on_close"))
    reached = False
    activation_index = None
    banked = 0.0

    from src.candle_evidence import bar_has_trade
    for i in range(len(candles.get("time") or [])):
        if not bar_has_trade(candles, i):
            continue
        o = float(candles["open"][i])
        h = float(candles["high"][i])
        l = float(candles["low"][i])
        c = float(candles["close"][i])
        active_stop = entry if reached and i > int(activation_index) else stop
        stop_hit = (c <= active_stop if sign > 0 else c >= active_stop)
        if not stop_on_close:
            stop_hit = l <= active_stop if sign > 0 else h >= active_stop
        target1_hit = h >= tp1 if sign > 0 else l <= tp1
        target2_hit = h >= tp2 if sign > 0 else l <= tp2
        if require_ordered_candles and (
                (i == 0 and (stop_hit or target1_hit or target2_hit))
                or (stop_hit and (target2_hit or (not reached and target1_hit)))):
            return "UNVERIFIED_INTRABAR", 0, 0, None
        if stop_hit:
            fill = (min(o, active_stop) if sign > 0
                    else max(o, active_stop))
            runner_r = sign * (fill - entry) / risk
            net_r = banked + (1.0 - fraction) * runner_r if reached else runner_r
            return ("TP1" if reached else "SL", int(reached), 0, net_r)

        if target2_hit:
            if not reached:
                banked = fraction * tp1_r
            net_r = banked + (1.0 - fraction) * tp2_r
            return "TP2", 1, 1, net_r

        if not reached and target1_hit:
            reached = True
            activation_index = i
            banked = fraction * tp1_r
            if fraction >= 1.0:
                return "TP1", 1, 0, banked

    last_close = float(candles["close"][-1])
    if reached:
        # The runner is still open. The caller decides whether the persisted
        # horizon has actually ended; resolving TP1 here would discard a later
        # TP2 or breakeven on the next scheduler pass.
        from src.live_accounting import marked_r
        value = marked_r(direction=direction, entry=entry, exit_price=last_close,
                         sl=stop, tp1=tp1, tp1_fraction=fraction, reached_tp1=True)
        return "PENDING_TP1", 1, 0, value
    return "EXPIRED", 0, 0, sign * (last_close - entry) / risk


def _resolve_unsent_venue_setup(setup: dict, candles: dict,
                                now: float | None = None):
    """Resolve one capped market entry under its persisted execution contract."""
    now = time.time() if now is None else float(now)
    bar_seconds = int(setup.get("strategy_bar_seconds") or 0)
    max_bars = int(setup.get("strategy_max_bars") or 0)
    entry_bar = float(setup.get("strategy_entry_bar_ts") or 0.0)
    if bar_seconds <= 0 or max_bars <= 0 or entry_bar <= 0:
        return None
    sliced = _slice_candles_from_open(candles, entry_bar)
    expire_at = float(setup.get("strategy_expire_at") or 0.0)
    if expire_at:
        keep = [i for i, stamp in enumerate(sliced.get("time") or [])
                if float(stamp) < expire_at]
        sliced = {key: [values[i] for i in keep]
                  for key, values in sliced.items()}
    if not sliced.get("time"):
        return None
    sliced = {key: values[:max_bars] for key, values in sliced.items()}
    from src.candle_evidence import bar_has_trade
    trade_indices = [i for i in range(len(sliced['time'])) if bar_has_trade(sliced, i)]
    if not trade_indices:
        return None

    runner_mode = str(setup.get("strategy_runner_mode") or "").lower()
    if runner_mode == "fixed_be":
        pause_research = setup.get("source") == LOSS_PAUSE_RESEARCH_SOURCE
        if pause_research and any(float(ts) != entry_bar + i * bar_seconds
                                  for i, ts in enumerate(sliced["time"])):
            return ("UNVERIFIED_GAP", 0, 0, None) if now >= entry_bar + max_bars * bar_seconds else None
        value = _fixed_be_counterfactual(setup, sliced, require_ordered_candles=pause_research)
    else:
        result = simulate_exit(
            sliced, trade_indices,
            direction=setup["direction"],
            entry=float(setup["entry_price"]), sl=float(setup["sl"]),
            tp1=float(setup["tp1"]), tp2=float(setup["tp2"]),
            atr=float(setup.get("atr") or abs(
                float(setup["entry_price"]) - float(setup["sl"]))),
            tp1_fraction=1.0, trail=False, trail_mult=0.0,
            stop_on_close=bool(setup.get("strategy_stop_on_close")),
            backstop_r=STOP_EXCHANGE_BACKSTOP_R,
            choose_trail=lambda _h, _l, _c: 0.0,
        )
        value = (result.outcome, int(result.reached_tp1),
                 int(result.outcome == "TP2"), result.gross_r)

    if value[0] not in {"EXPIRED", "PENDING_TP1"}:
        return value
    horizon_end = entry_bar + max_bars * bar_seconds
    terminal = (len(sliced["time"]) >= max_bars and now >= horizon_end)
    if expire_at:
        terminal = terminal or now >= expire_at
    if not terminal:
        return None
    if not bar_has_trade(sliced, len(sliced['time']) - 1):
        return None
    if value[0] == "PENDING_TP1":
        return "TP1", value[1], value[2], value[3]
    return value


def _track_blocked_venue_setups() -> None:
    """Resolve capped paper entries on the same X-Perp bars as live signals."""
    try:
        pending = get_unresolved_venue_setups(limit=200)
        if not pending:
            return
        grouped: dict[tuple[str, int], list[dict]] = {}
        for row in pending:
            key = (str(row["symbol"]), int(row["strategy_bar_seconds"]))
            grouped.setdefault(key, []).append(row)
        resolved = 0
        now = time.time()
        interval_for = {300: "5m", 900: "15m", 3600: "1H"}
        for (symbol, bar_seconds), rows in grouped.items():
            interval = interval_for.get(bar_seconds)
            if not interval:
                log.warning("Blocked setup tracker: unsupported %ss bars for %s",
                            bar_seconds, symbol)
                continue
            oldest = min(float(row["strategy_entry_bar_ts"]) for row in rows)
            age_bars = max(0, int((now - oldest) // bar_seconds) + 3)
            needed = max(age_bars,
                         max(int(row["strategy_max_bars"]) for row in rows) + 3)
            candles = get_klines_xperp(
                symbol, limit=min(2000, needed), include_forming=False,
                interval=interval)
            if not candles:
                continue
            for row in rows:
                value = _resolve_unsent_venue_setup(row, candles, now=now)
                if value is None:
                    continue
                outcome, reached_tp1, reached_tp2, net_r = value
                mark_setup_resolved(
                    row["id"], outcome, reached_tp1, reached_tp2,
                    net_r=net_r)
                resolved += 1
        if resolved:
            log.info("Blocked venue tracker: resolved %s setup outcome(s)",
                     resolved)
    except Exception as exc:
        log.warning("Blocked venue tracker failed: %s", exc)


# ── Main scanning function ────────────────────────────────────────────────────
_OI_MIN_DELTA_PCT = 0.3  # ignore OI moves below this (noise floor)
# The exact replay enters at the next 15-minute bar open.  The normal :01 scan
# needs a short OKX settlement buffer, but the :06 retry is already a different
# market entry and must not inherit the replay's result.


def _base_of_symbol(symbol: str) -> str:
    return symbol[:-4] if symbol.endswith("USDT") else symbol


def _record_candidate_decision_books(
        candidates: list[tuple[dict, int]]) -> None:
    """Collect public books for PAPER and rejected candidates after publishing.

    The account thread may later replace this with the exact executable
    pre-entry book after a protected fill. Recording every decision first keeps
    skipped live entries measurable while keeping this research I/O off the
    market-entry critical path.
    """
    if not candidates:
        return
    try:
        instruments = get_xperp_instruments()
    except Exception as exc:
        log.warning("Decision-book instrument map unavailable: %s", exc)
        return
    for analysis, setup_id in candidates:
        symbol = str(analysis.get("symbol") or "")
        inst_id = instruments.get(_base_of_symbol(symbol))
        if not setup_id or not inst_id:
            continue
        try:
            preflight = analysis.get('_publication_book')
            context = analysis.get("_decision_context") or {}
            if preflight and context.get("family") == "breakout" and context.get("breakout_level"):
                snap, book_observed_at = preflight
                record_breakout_publication_quote(setup_id, bid=snap.best_bid, ask=snap.best_ask,
                                                 observed_at=book_observed_at)
            spec = _okx_trade.get_xperp_spec(inst_id)
            if not spec:
                continue
            if preflight:
                snap, book_observed_at = preflight
                depth_usd = snap.depth_usd * float(spec['ctVal'])
            else:
                book = _okx_trade.get_order_book(inst_id)
                book_observed_at = time.time()
                if not book:
                    continue
                snap = order_book_snapshot(book, spec['ctVal'])
                depth_usd = snap.depth_usd
            record_setup_decision_book(
                setup_id, spread_bps=snap.spread_bps,
                depth_usd=depth_usd, imbalance=snap.imbalance,
                observed_at=book_observed_at)
        except Exception as exc:
            # A missing research snapshot must never affect signal delivery or
            # a live account. The next candidate will retry independently.
            log.warning("Decision-book snapshot failed for %s: %s", symbol, exc)


def _venue_analysis(symbol: str, setup: dict, btc_change: float = 0.0) -> dict:
    """Translate the frozen direct-venue setup into the existing signal schema."""
    direction = setup["direction"]
    shadow_experiment = bool(setup.get("_shadow_experiment"))
    five_minute_oi = bool(setup.get("_five_minute_oi_shadow"))
    hourly_hgb = bool(setup.get("_hourly_hgb_shadow"))
    literal_material = bool(setup.get("_literal_material_shadow"))
    profit_first = bool(setup.get("_profit_first_material_shadow"))
    prequalified_2r = bool(setup.get("_prequalified_2r_shadow"))
    tags = [f"Venue module {setup['module']}",
            f"BTC regime {setup['btc_regime']}",
            f"Fixed target {setup['target_r']:.2f}R"]
    first_target_move_pct = float(setup.get("first_target_move_pct") or (
        100.0 * float(setup["atr"]) * 2.0 * float(setup["target_r"])
        / float(setup["entry"])))
    tags.append(f"First target move {first_target_move_pct:.2f}%")
    if hourly_hgb:
        tags.append(f"Frozen HGB quality {float(setup['model_quality']):.4f}")
        tags.append("Families " + ", ".join(setup.get("families") or []))
        if setup.get("route_policy"):
            tags.append(f"Stable route {setup['route_policy']}")
            tags.append(
                f"Fixed hourly bracket "
                f"{float(setup.get('selected_target_pct') or .5):.1f}% / "
                f"{int(setup.get('hold_bars') or 12)}h")
        else:
            tags.append(
                f"Target cascade "
                f"{float(setup.get('selected_target_pct') or .5):.1f}% / "
                f"{int(setup.get('hold_bars') or 12)}h")
    if literal_material:
        tags.append(
            f"Literal bracket {first_target_move_pct:.2f}% target / "
            f"{200.0 * float(setup['atr']) / float(setup['entry']):.2f}% stop")
    fixed_runner = five_minute_oi or profit_first
    if fixed_runner:
        runner_target_r = float(setup.get("runner_target_r") or 2.0)
        tp1_close_fraction = float(
            setup.get("tp1_close_fraction") or (.05 if profit_first else .70))
        if five_minute_oi:
            tags.append(
                f"Lagged OI 168h {setup['oi_change_168h'] * 100:+.2f}%")
            if setup.get("observed_atr_pct") is not None:
                tags.append(f"Observed ATR {float(setup['observed_atr_pct']):.2f}%")
        runner_move_pct = (
            100.0 * float(setup["atr"]) * 2.0 * runner_target_r
            / float(setup["entry"]))
        tags.append(
            f"Barbell {tp1_close_fraction * 100:.0f}% @ "
            f"+{first_target_move_pct:.2f}%, runner "
            f"{(1-tp1_close_fraction) * 100:.0f}% @ +{runner_move_pct:.2f}%")
    if profit_first:
        tags.append(f"Frozen material HGB quality {float(setup['model_quality']):.4f}")
        if setup.get("entry_reference_price") is not None:
            tags.append(
                f"Model entry {float(setup['entry_reference_price']):.8g}; "
                f"market drift {float(setup.get('entry_drift_pct') or 0):+.3f}%")
    return {
        "symbol": symbol, "direction": direction, "decision": direction,
        "confidence": "HIGH", "risk_score": 1,
        "reason": (f"Forward X-Perp shadow module: {setup['module']}"
                   if shadow_experiment
                   else f"Frozen X-Perp module: {setup['module']}"),
        "counter": "The active direct-venue regime may change after entry",
        "current_price": setup["entry"], "market_price": setup["entry"],
        "entry_reference_price": setup.get("entry_reference_price"),
        "_decision_context": setup,
        "weak_long_impulse_candidate": setup.get("weak_long_impulse_candidate"),
        "strategy_model_quality": setup.get("model_quality"),
        "atr": setup["atr"], "fixed_stop_atr": 2.0,
        "fixed_target_r": setup["target_r"], "entry_source": "MARKET",
        # Persist the shadow module's fixed absolute-move bracket so a restart
        # cannot fall back to the global 15m trail.
        "fixed_runner_target_r": (runner_target_r
                                  if fixed_runner else None),
        "strategy_tp1_close_frac": (tp1_close_fraction
                                    if fixed_runner else None),
        # Paper comparison only. The exchange order path ignores these fields.
        "strategy_tp1_volume_threshold": 1.5 if profit_first else None,
        "strategy_tp1_extra_close_frac": .75 if profit_first else None,
        "strategy_runner_mode": ("fixed_be"
                                 if fixed_runner else None),
        "strategy_bar_seconds": (300 if five_minute_oi else
                                 900 if (literal_material or profit_first
                                         or prequalified_2r)
                                 else 3600 if hourly_hgb else None),
        "strategy_entry_bar_ts": (
            float(setup["signal_bar_ts"]) + (
                300 if five_minute_oi else
                900 if (literal_material or profit_first or prequalified_2r)
                else 3600)
            if (five_minute_oi or literal_material or profit_first
                or prequalified_2r or hourly_hgb)
            else None),
        "strategy_stop_on_close": (
            False if (five_minute_oi or literal_material or profit_first
                      or prequalified_2r or hourly_hgb)
            else None),
        "strategy_max_bars": (72 if five_minute_oi else
                              int(setup.get("hold_bars") or 48)
                              if profit_first or prequalified_2r else
                              int(setup.get("hold_bars") or 64)
                              if literal_material else
                              int(setup.get("hold_bars") or 12)
                              if hourly_hgb else None),
        "entry_low": setup["entry"], "entry_high": setup["entry"],
        "mtf_score": 18, "mtf_score_max": 18, "rsi": 50,
        "volume_ratio": 1.0, "session": setup["utc_session"],
        "swing_trend": "bull" if direction == "LONG" else "bear",
        "signals": tags,
        "source": ("venue_shadow_1h_hgb" if hourly_hgb
                   else "venue_shadow_5m_oi" if five_minute_oi
                   else "venue_shadow_profit_first_2r" if profit_first
                   else "venue_shadow_2r_union" if prequalified_2r
                   else "venue_shadow_experiment" if shadow_experiment
                   else "venue_regime"),
        "signal_bar_ts": float(setup["signal_bar_ts"]),
        "route_policy": setup.get("route_policy"),
        "eff_ratio": setup["eff_ratio"], "btc_change": btc_change,
        # Every published signal in the current deployment is visible in
        # Telegram and tracked in the DB.  Silent research rows reuse this
        # schema but are blocked before publication below.
        # Experimental modules remain untradeable even if the deployment is
        # later switched to live.  This is a second barrier in addition to the
        # live-mode scan gate below and autotrader's shadow-only refusal.
        "_shadow_only": ((shadow_experiment and not profit_first)
                         or DEPLOYMENT_MODE == "shadow"),
        "_five_minute_oi_shadow": five_minute_oi,
        "_hourly_hgb_shadow": hourly_hgb,
        "_literal_material_shadow": literal_material,
        "_profit_first_material_shadow": profit_first,
        "_prequalified_2r_shadow": prequalified_2r,
    }


def _five_minute_oi_setup(symbol: str, candles_5m: dict | None,
                          btc_5m: dict | None, market: float) -> dict | None:
    """Evaluate the shadow supplement and avoid OI I/O unless price qualifies."""
    if DEPLOYMENT_MODE != "shadow" or not candles_5m or not btc_5m:
        return None
    context = five_minute_oi_candidate_context(candles_5m, btc_5m)
    entry_time = float(candles_5m["time"][-1]) + 300
    if (not context
            or not five_minute_oi_symbol_context_allowed(
                symbol, context, entry_time)):
        return None
    oi_history = get_xperp_open_interest_history(symbol, limit=170)
    if not oi_history:
        return None
    return five_minute_oi_shadow_setup(
        candles_5m, btc_5m, oi_history,
        entry_time=entry_time,
        market_price=float(market), symbol=symbol,
    )


def _venue_scan_universe(available: set[str]) -> list[str]:
    """Return the frozen direct-venue universe supported by X-Perp."""
    scan_universe = set(ROBUST_SYMBOLS)
    return sorted(
        symbol for symbol in scan_universe if _base_of_symbol(symbol) in available)


def _publish_venue_candidates(
        candidates: list[tuple[dict, int]],
        open_direction_counts: dict[str, int] | None = None,
        reject_audit: dict[str, int] | None = None, *,
        instruments: dict[str, str] | None = None) -> int:
    """Publish a bounded, deterministic slice of one scan's candidates.

    Candidates are already stored in setup_log. Overflow rows are marked so
    the same closed candle cannot leak another batch into the next scheduler
    tick five minutes later.
    """
    published = 0
    direction_counts = dict(open_direction_counts or {})
    recent_hour_count = 0
    if candidates:
        try:
            cutoff = time.time() - 3600
            recent_hour_count = sum(
                float(row.get("opened_at") or 0) >= cutoff
                for row in get_recent_signals(limit=100))
        except Exception as exc:
            # The audited portfolio includes the rolling two-entry hourly cap.
            # Losing the persistent count must not silently disable that rail.
            log.warning("Venue portfolio hourly count unavailable: %s", exc)
            recent_hour_count = 2
    source_priority = {
        "venue_regime": 1,
        "venue_shadow_profit_first_2r": 2,
        "venue_shadow_1h_hgb": 3,
        "venue_shadow_experiment": 4,
        "venue_shadow_5m_oi": 5,
    }
    ordered = sorted(candidates, key=lambda item: (
        source_priority.get(item[0].get("source", "venue_regime"), 1),
        item[0].get("symbol", ""), item[0].get("direction", "")))
    for analysis, setup_id in ordered:
        if recent_hour_count >= 2:
            mark_setup_blocked(setup_id, "hour_cap")
            if reject_audit is not None:
                reject_audit["hour_cap"] = reject_audit.get("hour_cap", 0) + 1
            continue
        if published >= VENUE_MAX_SIGNALS_PER_SCAN:
            mark_setup_blocked(setup_id, "scan_cap")
            if reject_audit is not None:
                reject_audit["scan_cap"] = reject_audit.get("scan_cap", 0) + 1
            continue
        direction = analysis.get("direction", "")
        if direction_counts.get(direction, 0) >= MAX_SAME_DIRECTION_POSITIONS:
            mark_setup_blocked(setup_id, "dir_cap")
            if reject_audit is not None:
                reject_audit["dir_cap"] = reject_audit.get("dir_cap", 0) + 1
            continue
        entry_bar = analysis.get("strategy_entry_bar_ts")
        if entry_bar and time.time() - float(entry_bar) > _MAX_VENUE_ENTRY_DELAY_SEC:
            mark_setup_blocked(setup_id, "stale_at_publish")
            if reject_audit is not None:
                reject_audit["stale_at_publish"] = reject_audit.get("stale_at_publish", 0) + 1
            continue
        live_candidate = not analysis.get("_shadow_only", True)
        paper_reason = None
        context = analysis.get("_decision_context") or {}
        if live_candidate and analysis.get("_profit_first_material_shadow"):
            if context.get("family") == "range_reversion" and not CRYPTO_RANGE_REVERSION_AUTOTRADE_ENABLED:
                paper_reason = "range_reversion"
            elif long_pullback_against_btc(direction, context):
                paper_reason = "long_pullback_weak_btc"
        if instruments is not None and entry_bar and live_candidate:
            from src.publication_book import publication_book
            inst_id = instruments.get(_base_of_symbol(analysis['symbol']))
            wide = False
            if inst_id:
                book_started = time.time()
                receipts = []

                def fetch_publication_book():
                    try:
                        return _okx_trade.get_order_book(inst_id, timeout=1.0)
                    finally:
                        receipts.append(round(time.time() * 1000))

                wide, snapshot, observed_at = publication_book(
                    fetch_publication_book,
                    clock=time.time,
                )
                log.info("venue publication book timing setup=%s symbol=%s bar=%s started_ms=%s receipts_ms=%s wide=%s",
                         setup_id, analysis['symbol'], entry_bar, round(book_started * 1000),
                         ','.join(map(str, receipts)), wide)
                if snapshot is not None:
                    analysis['_publication_book'] = (snapshot, observed_at)
            late = time.time() - float(entry_bar) >= _MAX_VENUE_ENTRY_DELAY_SEC
            if wide or late:
                reason = 'stale_at_publish' if late else 'spread_at_publish'
                mark_setup_blocked(setup_id, reason)
                if reject_audit is not None:
                    reject_audit[reason] = reject_audit.get(reason, 0) + 1
                if not late and not paper_reason and analysis.get("_profit_first_material_shadow"):
                    try:
                        from src import rpi_entry_observer
                        tp1, tp2, sl = bracket_for_analysis(analysis, analysis["current_price"])
                        rpi_entry_observer.record('publication', setup_id, inst_id, direction, stop=sl,
                                                  tp1=tp1, tp2=tp2, reason='spread exceeds limit',
                                                  deadline_ms=int((float(entry_bar) + _MAX_VENUE_ENTRY_DELAY_SEC) * 1000))
                    except Exception as audit_error:
                        log.debug('RPI publication observation skipped (%s)', type(audit_error).__name__)
                continue
        if paper_reason:
            # A PAPER decision keeps the normal market preflight and scan quota.
            analysis["_shadow_only"] = True
            analysis["_paper_reason"] = paper_reason
            log.info("Venue paper setup=%s symbol=%s reason=%s", setup_id, analysis["symbol"], paper_reason)
        send_started = time.monotonic()
        sent = send_signal(analysis)
        if entry_bar and live_candidate:
            log.info("venue publication dispatch timing setup=%s signal=%s send_ms=%s sent=%s "
                     "family=%s direction=%s btc_regime=%s route=%s", setup_id, analysis.get('_signal_id'),
                     round((time.monotonic() - send_started) * 1000), sent, context.get("family") or "unknown",
                     direction, context.get("btc_regime") or "unknown", "PAPER" if paper_reason else "LIVE")
        if not sent:
            mark_setup_blocked(setup_id, "send_failed")
            if reject_audit is not None:
                reject_audit["send_failed"] = reject_audit.get("send_failed", 0) + 1
            continue
        mark_setup_sent(setup_id)
        _cache_signal(analysis["symbol"], analysis["direction"])
        signal_id = analysis.get("_signal_id")
        if signal_id:
            link_setup_to_signal(setup_id, signal_id)
            if not analysis.get("_shadow_only", True):
                signal = get_signal_by_id(signal_id)
                if signal is None:
                    log.error("Live signal %s disappeared before autotrade", signal_id)
                else:
                    # The saved signal is observable even when the account guard skips entry.
                    log.info("Venue signal bracket signal=%s symbol=%s bar=%s direction=%s "
                             "entry=%s stop=%s tp1=%s tp2=%s expires=%s",
                             signal_id, analysis["symbol"], entry_bar, direction,
                             signal.get("entry_price"), signal.get("sl"), signal.get("tp1"),
                             signal.get("tp2"), signal.get("strategy_expire_at"))
                    if "_relative_hour_shadow" in analysis:
                        signal = dict(signal, _relative_hour_shadow=analysis["_relative_hour_shadow"])
                    autotrader.open_positions_for_signal(signal)
        published += 1
        recent_hour_count += 1
        direction_counts[direction] = direction_counts.get(direction, 0) + 1
    return published


def _persist_crypto_scan_audit(
        payload: dict, state_key: str = "crypto_scan_audit") -> None:
    """Persist why the latest scan did or did not produce a paper signal."""
    if state_key == "crypto_scan_audit":
        strategy = payload.get("strategy") or {}
        log.info("Crypto X-Perp scan funnel %s", json.dumps({
            "entry_bar": payload.get("entry_bar"),
            "early": payload.get("early"),
            "result": payload.get("result"),
            "pause_observation_result": payload.get("pause_observation_result"),
            "fetched": payload.get("fetched"),
            "targets": payload.get("targets"),
            "evaluated": strategy.get("symbols_evaluated"),
            "family_signals": strategy.get("family_signals"),
            "raw_setups": payload.get("raw_setups"),
            "strategy_results": strategy.get("results", {}),
            "strategy_rejects": strategy.get("rejected", {}),
            "portfolio_rejects": payload.get("portfolio_rejects", {}),
            "publish_candidates": payload.get("publish_candidates"),
            "publication_rejects": payload.get("publish_rejects", {}),
            "published": payload.get("published"),
        }, separators=(",", ":")))
    try:
        set_bot_state(state_key, json.dumps(payload, ensure_ascii=False))
    except Exception as exc:
        log.warning("Crypto scan audit persistence failed: %s", exc)


def _run_venue_strategy_scan(*, early: bool = False, observation_only: bool = False) -> None:
    """Fast deterministic path for the frozen X-Perp precision portfolio.

    It deliberately skips Claude, news scoring, legacy SMC and adaptive sizing.
    In shadow deployment it publishes ordinary-looking paper signals while the
    DB flag prevents every autotrade path from acting on them.
    """
    now_utc = datetime.now(timezone.utc)
    if not TRADE_WEEKENDS and now_utc.weekday() >= 5:
        _persist_crypto_scan_audit({
            "ts": time.time(), "result": "weekend", "targets": 0,
            "fetched": 0, "published": 0,
        })
        log.info("Venue scan skipped: weekend")
        return
    if not (TRADING_HOURS_START <= now_utc.hour < TRADING_HOURS_END):
        _persist_crypto_scan_audit({
            "ts": time.time(), "result": "outside_trading_hours",
            "targets": 0, "fetched": 0, "published": 0,
        })
        log.info("Venue scan skipped: outside configured hours")
        return
    if REGIME_FILTER_MODE == "off":
        _persist_crypto_scan_audit({
            "ts": time.time(), "result": "filter_disabled", "targets": 0,
            "fetched": 0, "published": 0,
        })
        log.warning("Venue scan disabled by REGIME_FILTER_MODE=off")
        return
    loss_paused = observation_only or _venue_daily_loss_pause()
    entry_bar = int(now_utc.timestamp()) // KLINES_INTERVAL_SEC * KLINES_INTERVAL_SEC

    def record_scan(audit, state_key="crypto_scan_audit"):
        if loss_paused:
            audit = dict(audit, result="daily_loss_pause", pause_observation_result=audit["result"],
                         loss_pause_streak=VENUE_LOSS_PAUSE_STREAK, entry_bar=entry_bar)
        if observation_only:
            # Market reads run without the live monitor lock. Recheck the
            # pause while saving, so a late observation cannot replace a live
            # scan recorded after recovery.
            with _portfolio_state_lock:
                if _venue_daily_loss_pause():
                    _persist_crypto_scan_audit(audit, state_key)
        else:
            _persist_crypto_scan_audit(audit, state_key)

    if loss_paused:
        try:
            last = json.loads(get_bot_state("crypto_scan_audit") or "{}")
            if (last.get("result") == "daily_loss_pause" and last.get("entry_bar") == entry_bar
                    and (last.get("strategy") or {}).get("symbols_evaluated")):
                return
        except (ValueError, AttributeError, TypeError):
            pass
        if now_utc.timestamp() - entry_bar >= _MAX_VENUE_ENTRY_DELAY_SEC:
            record_scan(dict(ts=time.time(), result="waiting_fresh_bar", targets=0, fetched=0, published=0))
            return

    instruments = get_xperp_instruments()
    available = set(instruments)
    symbols = _venue_scan_universe(available)
    if "BTCUSDT" not in symbols:
        record_scan({
            "ts": time.time(), "result": "btc_instrument_unavailable",
            "available_instruments": len(available), "targets": len(symbols),
            "fetched": 0, "published": 0,
        })
        log.warning("Venue scan refused: BTC X-Perp context is unavailable")
        return
    fetched = {}
    market_prices = {}
    entry_references = {}
    reference_samples = {}
    def _fetch(symbol: str):
        # These constants come from the feature builders themselves.  Keeping
        # the fetch tied to them prevents a shorter magic limit from silently
        # making every model call return no setup.
        candles = get_klines_xperp(
            symbol, limit=(REQUIRED_BTC_HISTORY_BARS
                           if symbol == "BTCUSDT"
                           else REQUIRED_SYMBOL_HISTORY_BARS),
            include_forming=True)
        from src.decision_context import forming_entry_evidence
        sample = forming_entry_evidence(candles, time.time())
        fifteen = candles
        reference = market = None
        try:
            if candles and not bool(candles["confirmed"][-1]):
                fifteen = {key: values[:-1] for key, values in candles.items()}
                if (len(candles["time"]) >= 2
                        and candles["time"][-1] - candles["time"][-2] == KLINES_INTERVAL_SEC):
                    reference = float(candles["open"][-1])
                    market = float(candles["close"][-1])
        except (KeyError, IndexError, TypeError, ValueError):
            fifteen = None
        if not fifteen or not fifteen.get("time"):
            fifteen = None
        return symbol, fifteen, market, reference, sample
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(_fetch, symbol) for symbol in symbols]):
            try:
                symbol, candles, market, reference, sample = future.result()
                if candles:
                    fetched[symbol] = candles
                if market:
                    market_prices[symbol] = float(market)
                if reference:
                    entry_references[symbol] = float(reference)
                if sample:
                    reference_samples[symbol] = sample
            except Exception as exc:
                log.warning("Venue candle fetch failed: %s", exc)

    if early and any(
            symbol not in market_prices
            or fetched[symbol]["time"][-1] + KLINES_INTERVAL_SEC != entry_bar
            for symbol in symbols):
        record_scan({
            "ts": time.time(), "result": "waiting_fresh_bar",
            "targets": len(symbols), "fetched": len(fetched), "published": 0,
        })
        return
    btc = fetched.get("BTCUSDT")
    if not btc:
        record_scan({
            "ts": time.time(), "result": "btc_history_unavailable",
            "available_instruments": len(available), "targets": len(symbols),
            "fetched": len(fetched), "published": 0,
        })
        log.warning("Venue scan refused: BTC candles are unavailable")
        return
    active_rows = get_open_signals()
    active = {row["symbol"] for row in active_rows}
    open_direction_counts = {
        direction: sum(row.get("direction") == direction for row in active_rows)
        for direction in ("LONG", "SHORT")
    }
    # Blocked symbols are skipped here too. The admin panel could block a ticker
    # and this scan would keep publishing it, which made the control a placebo.
    blocked = {row["symbol"] for row in get_active_symbol_blocks()}
    if blocked:
        log.info("Venue scan: %d blocked symbol(s) skipped", len(blocked))
    candidates = []
    raw_setups = 0
    breakout_observations = []
    strategy_audit = {
        "weak_long_impulse_candidates": 0,
        "symbols_evaluated": 0, "family_signals": 0,
        "results": {}, "rejected": {}, "silent_2r_candidates": 0,
    }
    portfolio_rejects = {
        "already_open": 0, "symbol_blocked": 0, "missing_history": 0,
        "missing_entry_snapshot": 0,
        "stale_bar": 0, "duplicate_bar": 0, "cooldown": 0, "btc_bar_mismatch": 0,
        "strategy_error": 0,
    }
    for symbol in symbols:
        candles = fetched.get(symbol)
        if not candles:
            portfolio_rejects["missing_history"] += 1
            continue
        if symbol in active:
            portfolio_rejects["already_open"] += 1
            continue
        if symbol in blocked:
            portfolio_rejects["symbol_blocked"] += 1
            continue
        try:
            entry_time = float(candles["time"][-1]) + KLINES_INTERVAL_SEC
            # The audit enters at the next 15m bar open. A restart in the
            # middle of that bar must not turn an old close into a late market
            # entry. One scheduler interval plus feed-settlement tolerance is
            # the maximum admissible delay.
            if not 0 <= time.time() - entry_time < _MAX_VENUE_ENTRY_DELAY_SEC:
                portfolio_rejects["stale_bar"] += 1
                log.info("Venue setup skipped for %s: closed bar outside entry window", symbol)
                continue
            market = market_prices.get(symbol)
            reference = entry_references.get(symbol)
            if market is None or reference is None:
                portfolio_rejects["missing_entry_snapshot"] += 1
                log.info(
                    "Venue setup skipped for %s: forming entry snapshot unavailable",
                    symbol)
                continue
            # The normal retry can receive market responses from different
            # caches. The router and audit require the same closed 15m bar.
            if candles["time"][-1] != btc["time"][-1]:
                portfolio_rejects["btc_bar_mismatch"] += 1
                log.info("Venue setup skipped for %s: signal bar=%s, BTC bar=%s",
                         symbol, candles["time"][-1], btc["time"][-1])
                continue
            route_audit = {}
            rows = profit_first_material_shadow_setups(
                candles, btc,
                entry_time=entry_time,
                market_price=float(market), model_price=float(reference),
                symbol=symbol,
                diagnostics=route_audit,
            )
            strategy_audit["symbols_evaluated"] += 1
            strategy_audit["weak_long_impulse_candidates"] += int(
                route_audit.get("weak_long_impulse_candidate", False))
            strategy_audit["family_signals"] += int(
                route_audit.get("family_signals") or 0)
            route_result = str(route_audit.get("result") or "unknown")
            strategy_audit["results"][route_result] = (
                int(strategy_audit["results"].get(route_result, 0)) + 1)
            for reason, count in (route_audit.get("rejected") or {}).items():
                strategy_audit["rejected"][reason] = (
                    int(strategy_audit["rejected"].get(reason, 0)) + int(count))
            raw_setups += len(rows)
            for row in rows:
                if row.get("family") == "breakout":
                    breakout_observations.append((symbol, row))
                row.update(reference_samples.get(symbol, {}))
                row.update(countertrend_wick_evidence(candles, btc, row["direction"]))
                row.update(breadth_evidence(fetched, symbol, row["direction"], entry_time))
                row.update(relative_four_hour(candles, btc, row["direction"], entry_time))
                target_observation = breakout_target_observation(candles, row)
                row.update(target_observation)
                # The 5m supplement already carries its own bar timestamp.
                # Production 15m rows do not, so only fill a missing value.
                row.setdefault("signal_bar_ts", candles["time"][-1])
                analysis = _venue_analysis(symbol, row)
                analysis["_relative_hour_shadow"] = signed_relative_hour(
                    candles, btc, entry_time, analysis["direction"])
                if loss_paused:
                    analysis.update(source=LOSS_PAUSE_RESEARCH_SOURCE, _shadow_only=True)
                    setup_id = log_setup_candidate_once(analysis, block_reason="daily_loss_pause")
                else:
                    setup_id = log_setup_candidate_once(analysis)
                if not setup_id:
                    portfolio_rejects["duplicate_bar"] += 1
                    continue
                if target_observation:
                    log.info("Crypto target shadow setup=%s symbol=%s bar=%s profile=%s repeated=%s level=%s "
                             "distance_r=%s entry=%s stop=%s tp1_r=%s tp2_r=%s",
                             setup_id, symbol, entry_time, target_observation['target_structure_profile'],
                             target_observation['target_structure_repeated'],
                             target_observation.get('target_structure_level'),
                             target_observation.get('target_structure_distance_r'), row['entry'], row['sl'],
                             row['target_r'], row['runner_target_r'])
                analysis["_setup_log_id"] = setup_id
                if "hour_opposed" in row:
                    log.info("Crypto breadth audit setup=%s symbol=%s bar=%s direction=%s opposed=%s "
                             "peers_against=%s peers=%s signed_asset=%.6f signed_btc=%.6f",
                             setup_id, symbol, entry_time, row["direction"], row["hour_opposed"],
                             row["hour_peer_against"], row["hour_peer_count"],
                             row["hour_asset_signed"], row["hour_btc_signed"])
                if _venue_signal_on_cooldown(symbol, analysis["direction"]):
                    portfolio_rejects["cooldown"] += 1
                    mark_setup_blocked(setup_id, "cooldown")
                    continue
                candidates.append((analysis, setup_id))

            if loss_paused:
                continue

            # The prequalified 2R union improved aggregate sealed checks but
            # missed the newest monthly non-inferiority gate.  Persist exact
            # paper outcomes without consuming Telegram or portfolio capacity.
            # A distinct source keeps its atomic dedup independent from the
            # published Profit-First shadow signal on the same closed bar.
            silent_rows = prequalified_2r_shadow_setups(
                candles, btc,
                entry_time=entry_time,
                market_price=float(market), symbol=symbol,
            )
            strategy_audit["silent_2r_candidates"] += len(silent_rows)
            for row in silent_rows:
                row.update(reference_samples.get(symbol, {}))
                row.setdefault("signal_bar_ts", candles["time"][-1])
                analysis = _venue_analysis(symbol, row)
                setup_id = log_setup_candidate_once(analysis)
                if not setup_id:
                    continue
                mark_setup_blocked(setup_id, "research_shadow")
        except Exception as exc:
            portfolio_rejects["strategy_error"] += 1
            log.warning("Venue strategy failed for %s: %s", symbol, exc)
    publish_rejects = {}
    published = 0
    if not loss_paused:
        published = _publish_venue_candidates(
            candidates, open_direction_counts, publish_rejects, instruments=instruments)
    _record_candidate_decision_books(candidates)
    try:
        from src.breakout_reclaim import observer
        for sym, origin, side, level, risk, close, evidence in observer.observe(
                fetched, entry_bar, breakout_observations):
            log.info("Breakout reclaim observation symbol=%s bar=%s origin=%s direction=%s "
                     "level=%s risk_distance=%s closed_price=%s signed_btc=%s signed_asset=%s",
                     sym, entry_bar, origin, side, level, risk, close,
                     evidence["four_hour_btc_signed"], evidence["four_hour_asset_signed"])
    except Exception as exc:
        log.warning("Breakout reclaim observation unavailable (%s)", type(exc).__name__)
    now = time.time()
    symbol_lengths = [len(row.get("close") or []) for key, row in fetched.items()
                      if key != "BTCUSDT"]
    audit = {
        "ts": now,
        "entry_bar": entry_bar,
        "scan_started_at": now_utc.timestamp(),
        "early": early,
        "result": (
            "published" if published else
            "qualified_but_not_published" if candidates else
            "waiting_fresh_bar"
            if (not strategy_audit["symbols_evaluated"]
                and portfolio_rejects["stale_bar"])
            else "no_candidate_passed"),
        "available_instruments": len(available),
        "targets": len(symbols),
        "fetched": len(fetched),
        "minimum_symbol_bars": min(symbol_lengths) if symbol_lengths else 0,
        "maximum_symbol_bars": max(symbol_lengths) if symbol_lengths else 0,
        "required_symbol_history_bars": REQUIRED_SYMBOL_HISTORY_BARS,
        "btc_history_bars": len(btc.get("close") or []),
        "required_btc_history_bars": REQUIRED_BTC_HISTORY_BARS,
        "strategy": strategy_audit,
        "raw_setups": raw_setups,
        "portfolio_rejects": portfolio_rejects,
        "publish_rejects": publish_rejects,
        "publish_candidates": 0 if loss_paused else len(candidates),
        "pause_observed": len(candidates) if loss_paused else 0,
        "published": published,
        "open_long": open_direction_counts.get("LONG", 0),
        "open_short": open_direction_counts.get("SHORT", 0),
    }
    if early and not loss_paused:
        set_bot_state("crypto_completed_early_bar", str(entry_bar))
    record_scan(audit)
    if strategy_audit["symbols_evaluated"]:
        record_scan(audit, "crypto_decision_audit")
    _last_scan_stats.update(
        coins=len(fetched), setups=raw_setups, fresh=len(candidates),
        enriched=len(candidates), sent=published, ts=now)
    log.info("Venue scan complete: %s symbols, %s candidates, %s paper signals",
             len(symbols), len(candidates), published)


_loss_pause_observer_lock = threading.Lock()


def run_scan(early: bool = False):
    """Publish paper signals from the frozen X-Perp precision portfolio.

    The old SMC scan was removed on 2026-09-16. It was not a fallback but a
    second strategy writing into the same tables, and a flag that can switch it
    back on is a trapdoor rather than an off switch.
    """
    with _portfolio_state_lock:
        if not early:
            entry_bar = int(time.time()) // KLINES_INTERVAL_SEC * KLINES_INTERVAL_SEC
            if get_bot_state("crypto_completed_early_bar") == str(entry_bar):
                return
        try:
            _check_open_signals()
        except Exception as exc:
            # Exposure and the loss-pause streak are unknown until open signals
            # have been reconciled.  Failing closed prevents a stale book from
            # admitting a new batch after stops or while positions are open.
            log.warning("Venue scan refused: open-signal reconciliation failed: %s", exc)
            return None
        if not _venue_daily_loss_pause():
            if early:
                return _run_venue_strategy_scan(early=True)
            return _run_venue_strategy_scan()

    if not _loss_pause_observer_lock.acquire(blocking=False):
        return None
    try:
        return _run_venue_strategy_scan(early=early, observation_only=True)
    finally:
        _loss_pause_observer_lock.release()


# ── Morning digest ────────────────────────────────────────────────────────────
def run_morning_digest():
    """Fetch last 18h headlines, ask Groq to rank top 5, send to Telegram."""
    log.info("=== Morning digest started ===")
    try:
        digest = get_daily_digest()
        send_morning_digest(digest)
        log.info(
            f"Morning digest sent — {len(digest.get('items', []))} items, "
            f"overall={digest.get('overall')}"
        )
    except Exception as e:
        log.error(f"Morning digest failed: {e}")


# ── Daily prayer (Mon–Fri 08:00 Riga) ────────────────────────────────────────
def run_daily_prayer():
    """Send the morning Dimoslav prayer with commandments button."""
    log.info("=== Daily prayer started ===")
    try:
        ok = send_daily_prayer()
        log.info(f"Daily prayer {'sent' if ok else 'FAILED'}")
    except Exception as e:
        log.error(f"Daily prayer failed: {e}")


# ── Evening prayer (Mon–Fri 23:50 Riga) ──────────────────────────────────────
def run_evening_prayer():
    """Send the evening Dimoslav prayer with ritual button."""
    log.info("=== Evening prayer started ===")
    try:
        ok = send_evening_prayer()
        log.info(f"Evening prayer {'sent' if ok else 'FAILED'}")
    except Exception as e:
        log.error(f"Evening prayer failed: {e}")


# ── Weekly digest (Sunday 22:00 Riga = 19:00 UTC summer) ─────────────────────
def run_weekly_digest():
    """Collect 7-day trade stats, generate Groq commentary, send to Telegram."""
    log.info("=== Weekly digest started ===")
    try:
        stats = get_weekly_stats()
        commentary = generate_weekly_commentary(stats)
        send_weekly_digest(stats, commentary)
        log.info(
            f"Weekly digest sent — {stats['n_total']} trades, "
            f"WR={stats['wr']}%, R={stats['total_r']:+.2f}"
        )
    except Exception as e:
        log.error(f"Weekly digest failed: {e}")


# ── Self-ping (keeps Render free tier awake) ──────────────────────────────────
def _app_url() -> str:
    """Return the public URL of this deployment from any known env var."""
    for key in ("APP_URL", "RENDER_EXTERNAL_URL", "RAILWAY_PUBLIC_DOMAIN"):
        val = os.environ.get(key, "").strip().rstrip("/")
        if val:
            # RAILWAY_PUBLIC_DOMAIN gives just the domain, add https://
            if not val.startswith("http"):
                val = f"https://{val}"
            return val
    return ""


def _self_ping():
    """Ping own health endpoint every 4 minutes to keep the service alive."""
    url = _app_url()
    if not url:
        log.info("No APP_URL set — self-ping disabled (local run)")
        return
    while True:
        time.sleep(240)  # 4 minutes
        try:
            _requests.get(f"{url}/", timeout=10)
            log.info("Self-ping OK")
        except Exception as e:
            log.warning(f"Self-ping failed: {e}")


# ── Webhook setup ────────────────────────────────────────────────────────────
_webhook_registered = False


def _telegram_webhook_secret():
    if not TELEGRAM_TOKEN:
        return ""
    return hmac.new(TELEGRAM_TOKEN.encode(), b"tusa-crypto:webhook:v1", hashlib.sha256).hexdigest()


def _setup_webhook():
    """Register Telegram webhook so bot can receive messages."""
    global _webhook_registered
    if _webhook_registered:
        return
    url = _app_url()
    secret = _telegram_webhook_secret()
    if not url or not secret:
        return
    webhook_url = f"{url}/webhook"
    try:
        resp = _requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/setWebhook",
            json={"url": webhook_url, "secret_token": secret},
            timeout=10,
        )
        _webhook_registered = resp.status_code == 200 and resp.json().get("ok") is True
        if _webhook_registered:
            log.info("Authenticated Telegram webhook registration confirmed")
        else:
            log.warning("Telegram webhook registration refused (HTTP %s)", resp.status_code)
    except Exception as exc:
        log.warning("Webhook setup failed (%s)", type(exc).__name__)


# ── Startup ───────────────────────────────────────────────────────────────────
def _monitor_open_signals():
    """Lightweight 1-min job: check open trades for TP1/SL/BE hits. 24/7."""
    try:
        with _portfolio_state_lock:
            _check_open_signals()
    except Exception as e:
        log.warning(f"Open-signal monitor failed: {e}")
    # Real exchange position state, independent of the engine's own (slower,
    # kline-based) status detection — catches SL/TP/trail fires within one
    # cycle instead of waiting minutes for _check_open_signals to notice.
    try:
        autotrader.poll_exchange_closes()
    except Exception as e:
        log.warning(f"Autotrade exchange-close poll failed: {e}")


# Each (csv, flag) seeds once. Add new batches as new tuples — already-seeded
# batches skip via their own bot_state flag, so redeploys never re-seed and new
# batches load independently of old ones.
_BT_SEED_DIR = os.path.dirname(os.path.abspath(__file__))
_BT_SEED_BATCHES = [
    # Corrected priors, 2026-07-31. The three earlier batches (2022/2024/2024_b,
    # 31,829 rows) were generated under the BACKTEST_TP_WINDOW bug (12h instead
    # of 48h), on Bybit data, with btc_change_pct=0.0 and the pre-0.7 TP
    # geometry. Their fingerprint: 6,591 rows (21%) EXPIRED — pure artifact of
    # the short clock — and a 60.0% win rate against the corrected backtest's
    # 82.5%. Outnumbering live history ~1000:1, they dominated everything
    # Claude read about its own edge, and it had started rejecting nearly every
    # setup citing that record. Replaced by one batch rebuilt from eight
    # sequential OKX windows spanning 2022-08 -> 2026-07: 10,300 trades,
    # 81.1% WR, EXPIRED down to 0.9%.
    # Regime coverage is the whole point of priors — win rate by year:
    #   2022 82.1% (includes the November FTX collapse)   2023 79.9% (bear)
    #   2024 80.9%   2025 81.2%   2026 82.4%
    # A 2.5-point spread across four very different markets, which is what
    # makes these usable as a base rate rather than a bull-run artifact.
    # NB: run the windows SEQUENTIALLY when regenerating — three concurrent
    # deep backtests tripped OKX rate limits and silently lost 14 of 18
    # symbols on the first attempt.
    # Superseded 2026-08-25 by the honest-fill rebuild below. Kept in the list
    # only as a comment so the file's purpose is not lost:
    #   ("backtest_seed_okx_2026.csv", "bt_seed_okx2026_done"),
    #
    # 6,594 trades, 2022-07 -> 2026-07, eight sequential OKX windows regenerated
    # on the corrected execution model. Exported RAW (no live gates, since those
    # are portfolio constraints and Claude judges one setup) and at UNIT SIZE
    # (no symbol/tier/session multipliers, or the per-coin sizing would leak
    # into what reads as a base rate).
    ("backtest_seed_okx_honest.csv", "bt_seed_okx_honest_done"),
]

# Bumping this purges ALL source='backtest' rows once, then the batches above
# re-seed. Raise it whenever the priors themselves become invalid (config or
# data-source change), NOT for ordinary redeploys.
# RESOLVED 2026-08-25. The previous generation was flagged here as stale and
# accepted "for now": generated at TP1_R_MULT=0.7 and, worse, with the
# backtest's unconditional fill at the zone midpoint. It claimed 81.1% WR over
# 10,300 trades. Regenerated on the corrected model over the same eight
# windows: 6,594 trades, 72.1% WR, +0.194R/trade — a 9.6-point inflation in the
# number Claude reads as his historical base rate. Trade count fell because a
# setup only becomes a trade when price actually returns to the zone.
# The new spread by year is 69.0% (2023 bear) to 74.0% (2026); the old one was
# 79.9-82.4%, and that flatness across four very different markets was itself
# the tell.
_BT_SEED_GENERATION = "okx_honest_2026_08_25"


def start_bot():
    log.info("Starting Crypto Signal Bot...")
    # Data source diagnostics — OKX public API (EU region: no geoblock, no proxy)
    _okx_base = os.environ.get("OKX_BASE_URL", "")
    log.info(f"Data source: OKX{' via '+_okx_base if _okx_base else ' (default hosts)'}")

    # Initialise signal-tracking DB
    try:
        init_db()
        log.info("Database initialised")
    except Exception as e:
        log.warning(f"DB init failed: {e}")

    # Cooldowns survive redeploys (2026-08-03) — must load before the first scan.
    _cooldowns_load()

    # Self-healing backfill (2026-07-31 fix): link any sent setup_log rows from
    # before this fix to their real signal, so their outcome gets corrected
    # from real data on the next shadow-tracker tick instead of keeping a
    # possibly-wrong independently-simulated one. Cheap and idempotent — only
    # ever matches sent=1 rows still missing signal_id.
    try:
        _n = backfill_setup_signal_links()
        if _n:
            log.info(f"Linked {_n} pre-fix sent setup(s) to their real signal")
        # Resolve immediately rather than waiting for the 15-min tick, so a
        # freshly-linked row is corrected from real data at boot instead of
        # sitting stale (or, before the 2026-07-31 follow-up, invisible).
        _r = resolve_sent_setups_from_signals()
        if _r:
            log.info(f"Corrected {_r} sent setup outcome(s) from real signals at boot")
    except Exception as e:
        log.warning(f"Setup-signal backfill failed: {e}")

    # Dedup guard: only send once per 60s per container (prevents
    # double-message during Render zero-downtime deploys where old + new
    # instances briefly overlap).
    _flag = "/tmp/tusa_started"
    try:
        skip = False
        if os.path.exists(_flag):
            if time.time() - os.path.getmtime(_flag) < 60:
                skip = True
        if not skip:
            open(_flag, "w").close()
            # Hours are derived from config, not hardcoded — they were stale
            # ("Пн-Пт, 10:00–02:00") for a while after the switch to 24/7.
            if TRADE_WEEKENDS and TRADING_HOURS_START == 0 and TRADING_HOURS_END >= 24:
                _sched = "круглосуточно, без выходных"
            else:
                _days = "ежедневно" if TRADE_WEEKENDS else "Пн-Пт"
                _sched = (f"{_days}, {TRADING_HOURS_START:02d}:00–"
                          f"{TRADING_HOURS_END % 24:02d}:00 UTC")
            send_status(
                "🤖 *Crypto Bot Online*\n"
                f"15m Profit-First X-Perp, скан каждые "
                f"{SCAN_INTERVAL_MINUTES} мин ({_sched}).\n"
                "5% @ 0.5R, 95% @ 2R; последовательная forward-проверка продолжается.\n"
                f"{_execution_state_text()}. Генеративная нейросеть не принимает решений."
            )
    except Exception as e:
        log.warning(f"Could not send startup message: {e}")

    # APScheduler's default misfire_grace_time is ONE SECOND: a job whose
    # run time slips by more than that is dropped outright, not run late.
    # For this process that meant the 1-min position monitor could simply
    # not run - leaving an open trade with a stale exchange stop and no
    # trail update - and a dropped zone-watch tick meant entering later and
    # worse. Running late beats not running at all here. max_instances=1
    # still prevents two copies of the same job overlapping, and coalesce
    # collapses a backlog into a single run rather than a burst.
    scheduler = BackgroundScheduler(
        daemon=True,
        job_defaults={"max_instances": 1, "coalesce": True,
                      "misfire_grace_time": 60},
    )

    def _job_problem(event):
        kind = {EVENT_JOB_MISSED: "MISSED (ran too late, dropped)",
                EVENT_JOB_MAX_INSTANCES: "SKIPPED (previous run still going)",
                EVENT_JOB_ERROR: "ERROR"}.get(event.code, str(event.code))
        log.warning(f"Scheduler job {event.job_id}: {kind}")

    scheduler.add_listener(_job_problem,
                           EVENT_JOB_MISSED | EVENT_JOB_MAX_INSTANCES |
                           EVENT_JOB_ERROR)

    # Try a complete fresh snapshot at +10s before the existing retry.
    scheduler.add_job(
        run_scan, "cron", minute="0,15,30,45", second=10,
        kwargs={"early": True}, timezone="UTC",
    )

    # Signal scan — every 5 min aligned to candle closes.
    # 15m candles close at :00/:15/:30/:45 → scan at :01/:16/:31/:46 (+1 min buffer).
    scheduler.add_job(
        run_scan, "cron",
        minute="1,6,11,16,21,26,31,36,41,46,51,56",
        timezone="UTC",
    )

    # TP/SL monitor — every 1 min, 24/7, lightweight (only price checks).
    scheduler.add_job(
        _monitor_open_signals, "cron",
        minute="*",
        timezone="UTC",
    )

    # The venue path enters at market, so no zone watcher is needed. Capped
    # candidates still need exact paper outcomes: otherwise the correlation and
    # hourly limits can never be measured and the admin report quietly lies.
    scheduler.add_job(
        _track_blocked_venue_setups, "cron",
        minute="3,18,33,48",
        timezone="UTC",
    )

    # Profit sweep — hourly check, but PROFIT_SWEEP_MIN_GAP_H is what actually
    # decides how often a user hears from it. Offer only; nothing is bought
    # without a button press.
    scheduler.add_job(
        _check_profit_sweeps, "cron",
        minute="20",
        timezone="UTC",
    )

    scheduler.add_job(
        run_morning_digest, "cron",
        day_of_week="mon-fri", hour=10, minute=0,
        timezone="Europe/Riga",
    )

    # Morning prayer — Mon–Fri 08:00 Riga
    scheduler.add_job(
        run_daily_prayer, "cron",
        day_of_week="mon-fri", hour=8, minute=0,
        timezone="Europe/Riga",
    )

    # Evening prayer — Mon–Fri 23:50 Riga
    scheduler.add_job(
        run_evening_prayer, "cron",
        day_of_week="mon-fri", hour=23, minute=50,
        timezone="Europe/Riga",
    )

    # Weekly digest — Sunday 22:00 Riga (19:00 UTC summer / 20:00 UTC winter, DST auto)
    scheduler.add_job(
        run_weekly_digest, "cron",
        day_of_week="sun", hour=22, minute=0,
        timezone="Europe/Riga",
    )
    if AUTOTRADE_ENABLED:
        scheduler.add_job(autotrader.maintain_equity_guards,'interval',seconds=60,
                          id='equity_guard_recovery',max_instances=1,coalesce=True)
        from src.entry_execution import audit_entry_fills
        scheduler.add_job(audit_entry_fills, 'interval', seconds=60,
                          id='entry_fill_verification', next_run_time=datetime.now(timezone.utc))
        from src.exit_execution import audit_exit_fills
        scheduler.add_job(audit_exit_fills, 'interval', seconds=60,
                          id='exit_fill_verification', max_instances=1, coalesce=True)
        from src.crypto_breakout_exit_observer import observe_breakout_exits
        scheduler.add_job(observe_breakout_exits, 'cron', minute='0,15,30,45', second=18, timezone='UTC',
                          id='breakout_exit_observer', misfire_grace_time=10)
    scheduler.add_job(_setup_webhook, 'interval', seconds=60,
                      id='telegram_webhook_setup', max_instances=1, coalesce=True)
    scheduler.start()
    if AUTOTRADE_ENABLED:
        threading.Thread(target=autotrader.maintain_equity_guards,daemon=True).start()
    if autotrader._shared_capacity.enabled:
        scheduler.add_job(autotrader.maintain_shared_capacity,'interval',seconds=60,
                          id='shared_capacity_maintenance',max_instances=1,coalesce=True)
        threading.Thread(target=autotrader.maintain_shared_capacity,daemon=True).start()
    log.info("Scheduler: signal scan every 5 min (:01/:06/...), TP/SL monitor every 1 min")

    # Register Telegram webhook
    _setup_webhook()

    # First scan immediately
    threading.Thread(target=run_scan, daemon=True).start()

    # Self-ping — only needed on hosts that idle-sleep (e.g. Render free tier).
    # Off by default: Railway runs the container 24/7, so it's pointless there.
    # Set SELF_PING_ENABLED=1 to re-enable if moving back to a sleeping host.
    if os.getenv("SELF_PING_ENABLED", "0") != "0":
        threading.Thread(target=_self_ping, daemon=True).start()
        log.info("Self-ping enabled")
    else:
        log.info("Self-ping disabled (Railway does not idle-sleep)")


if os.getenv("BOT_STARTUP_ENABLED", "1") != "0":
    start_bot()  # gunicorn startup; disabled explicitly by offline verification

def _warn_stop_rule_coupling() -> None:
    """Shout if STOP_CLOSE_CONFIRM is off, because it silently changes TWO things.

    The obvious one is the monitor's stop rule. The one that costs money is in
    src/autotrader.py: moving the exchange stop out to STOP_EXCHANGE_BACKSTOP_R
    is gated on this same flag, so switching it off ALSO plants the exchange OCO
    directly on the signal's stop, where it fires on the first wick — exactly
    what the close-confirmed rule exists to prevent.

    Added 2026-08-29 after live data showed ten of twenty-four stops booked at
    the level rather than beyond it, and an average stop of -1.209R against the
    backtest's -1.534R. Both are signatures of touch-triggered exits. Whether
    the flag really is off in this deployment is the account owner's to check —
    this makes the answer visible in the logs instead of inferable from fills.
    """
    if STOP_CLOSE_CONFIRM:
        return
    log.warning("=" * 70)
    log.warning("STOP_CLOSE_CONFIRM=0 — stops fire on a WICK TOUCH, not a close.")
    log.warning("  This also stops the exchange SL being moved out to the %.1fR",
                float(STOP_EXCHANGE_BACKSTOP_R))
    log.warning("  backstop, so the exchange OCO sits ON the signal stop and")
    log.warning("  triggers first on any spike. The backtest models the OTHER")
    log.warning("  rule, so its figures will not describe this deployment.")
    log.warning("=" * 70)


_warn_stop_rule_coupling()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
