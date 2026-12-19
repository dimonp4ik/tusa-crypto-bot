import math
"""
SQLite database for tracking signal performance.

Lifecycle:
  OPEN         -> signal is live, TP1 not reached yet
  TP1_PARTIAL  -> TP1 hit, 50% position closed, remaining 50% has SL moved to breakeven
  TP2_HIT      -> final target reached after TP1
  BREAKEVEN    -> TP1 hit; entry-level stop, realized_r includes known gaps
  SL_HIT       -> initial stop hit before TP1
  EXPIRED      -> no TP1/SL within 24h
  TP1_EXPIRED  -> TP1 hit, then rest expired before TP2/BE
  TP1_STOP     -> TP1 banked, remainder hit the original stop in that bar
"""

import sqlite3
import uuid
import time as time_mod
import json
import logging
import sys
import os
from contextlib import contextmanager
from src.decision_context import context_json, long_pullback_against_btc, short_breakout_during_btc_rebound

_log = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DB_PATH, AUTO_BLOCK_ENABLED, AUTO_BLOCK_LOOKBACK_TRADES, AUTO_BLOCK_MIN_TRADES,
    AUTO_BLOCK_MAX_PROFIT_FACTOR, AUTO_BLOCK_MAX_WIN_RATE, AUTO_BLOCK_DAYS,
    TP1_R_MULT, TP2_R_MULT, TP1_CLOSE_FRAC, LIVE_HIST_EPOCH_TS,
    BACKTEST_FEE_RATE, BACKTEST_SLIPPAGE_RATE,
)

# Shadow bookkeeping (blocked setups, the mirror experiment) only ever knows
# whether a setup reached TP1 or stopped — it never simulates the runner, so it
# needs a value for each event. These were TP1_R_MULT (0.6) and 1.0, which is
# the arithmetic of a 50%-at-TP1 profile the bot no longer runs: reaching TP1
# banks nothing now, the position trails, and a close-confirmed stop overshoots
# the level. Measured over 1758 backtest trades on 2026-08-16:
#   trades that reached TP1 and trailed out  →  +0.735R mean (1444 of them)
#   trades that stopped                      →  -1.312R mean (252)
# Both sides were understated before, which flattered nothing in particular —
# it simply made every shadow R too small by a different factor per side.
# Re-measured 2026-08-25 on the honest fill model and the shipped exit config
# (trail 0.05, RISK_MAX_PCT 0.035), normalised back to unit size so the per-coin
# and session multipliers do not leak in — 903 trades:
#   reached TP1 (trailed out or ran to TP2)  ->  +0.758R mean (698)
#   stopped                                  ->  -1.230R mean (205)
# The 2026-08-16 pair was measured on the pre-fix backtest; the TP1 side barely
# moved, the stop side was 6% too harsh.
_SHADOW_R_TP1  = 0.76   # value of a setup that reached TP1
_SHADOW_R_STOP = 1.23   # cost of a setup that stopped

ACTIVE_STATUSES = ("OPEN", "TP1_PARTIAL")
FINAL_STATUSES  = ("TP2_HIT", "BREAKEVEN", "SL_HIT", "EXPIRED", "TP1_EXPIRED", "TP1_HIT", "TP1_TRAIL", "TP1_STOP")
TP1_STATUSES    = ("TP1_PARTIAL", "TP2_HIT", "BREAKEVEN", "TP1_EXPIRED", "TP1_HIT", "TP1_TRAIL", "TP1_STOP")
PROFIT_STATUSES = ("TP2_HIT", "BREAKEVEN", "TP1_EXPIRED", "TP1_HIT", "TP1_TRAIL")


@contextmanager
def _conn(timeout=30.0):
    """One connection per call, in WAL with a generous busy timeout.

    Nine scheduled jobs share this file — scan, position monitor, zone watch,
    shadow tracker, sweeps, digests — and none of them catch
    sqlite3.OperationalError. In the default rollback journal a writer blocks
    readers outright, and the 5-second default timeout then raises rather than
    waits: reproduced by holding a transaction for 7 seconds, at which point an
    unrelated set_bot_state() dies with "database is locked". The job it belongs
    to dies with it, and if that job is the position monitor, an open trade goes
    a cycle unwatched.

    WAL lets readers run while a writer works, which removes most of the
    contention outright; the timeout covers what is left. Both are set per
    connection — journal_mode is a property of the FILE and persists, the
    pragma is idempotent.
    """
    c = sqlite3.connect(DB_PATH, timeout=timeout)
    c.row_factory = sqlite3.Row
    try:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute(f"PRAGMA busy_timeout={round(timeout * 1000)}")
        c.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.Error:
        # A filesystem that cannot do WAL is still usable in the old mode —
        # slower under contention, but nothing here should fail to open.
        pass
    try:
        with c:
            yield c
    finally:
        c.close()


def _ensure_column(conn, table: str, column: str, ddl: str) -> None:
    """SQLite-safe migration helper."""
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def init_db():
    """Create tables if missing and migrate older DBs in place."""
    with _conn() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol        TEXT NOT NULL,
                direction     TEXT NOT NULL,
                entry_price   REAL NOT NULL,
                tp1           REAL NOT NULL,
                tp2           REAL NOT NULL,
                sl            REAL NOT NULL,
                opened_at     REAL NOT NULL,
                status        TEXT NOT NULL DEFAULT 'OPEN',
                closed_at     REAL,
                exit_price    REAL,
                confidence    TEXT,
                reason        TEXT,
                tp1_hit_at    REAL,
                tp1_exit_price REAL,
                entry_low     REAL,
                entry_high    REAL,
                entry_source  TEXT,
                market_price  REAL,
                -- Strategy's own price at signal time, BEFORE it is overwritten
                -- with the live quote. Without it the drift between the bar the
                -- model fills at and the price the order actually pays cannot be
                -- measured at all — three separate live-vs-model conclusions were
                -- retracted for want of this one number.
                zone_entry_price REAL,
                mtf_score     INTEGER,
                mtf_score_max INTEGER,
                premium       INTEGER DEFAULT 0,
                atr           REAL,
                realized_r    REAL,
                runner_trail_atr_mult REAL,
                strategy_tp1_close_frac REAL,
                strategy_runner_mode TEXT,
                strategy_runner_target_r REAL,
                strategy_bar_seconds INTEGER,
                strategy_entry_bar_ts REAL,
                strategy_stop_on_close INTEGER,
                strategy_max_bars INTEGER,
                strategy_expire_at REAL,
                runner_activation_bar_ts REAL,
                strategy_tp1_volume_threshold REAL,
                strategy_tp1_extra_close_frac REAL,
                tp1_hit_volume_ratio REAL,
                tp1_extra_close_frac REAL,
                tp1_extra_exit_price REAL,
                tp1_extra_exit_at REAL,
                tp1_volume_candidate_r REAL
            )
        """)
        # Migrate older DBs
        for col, ddl in {
            "tp1_hit_at":    "REAL",
            "tp1_exit_price": "REAL",
            "entry_low":     "REAL",
            "entry_high":    "REAL",
            "entry_source":  "TEXT",
            "market_price":  "REAL",
            "zone_entry_price": "REAL",
            "entry_reference_price": "REAL",
            "mtf_score":     "INTEGER",
            "mtf_score_max": "INTEGER",
            "premium":       "INTEGER DEFAULT 0",
            "atr":           "REAL",
            "realized_r":    "REAL",
            "runner_trail_atr_mult": "REAL",
            # Per-signal execution contract for independently audited shadow
            # families.  Keeping it on the row prevents the global 15m exit
            # profile from silently changing a 5m forward test after restart.
            "strategy_tp1_close_frac": "REAL",
            "strategy_runner_mode": "TEXT",
            "strategy_runner_target_r": "REAL",
            "strategy_bar_seconds": "INTEGER",
            "strategy_entry_bar_ts": "REAL",
            "weak_long_impulse_candidate": "INTEGER",
            "strategy_model_quality": "REAL",
            "strategy_stop_on_close": "INTEGER",
            "strategy_max_bars": "INTEGER",
            "strategy_expire_at": "REAL",
            "runner_activation_bar_ts": "REAL",
            # Frozen TP1-volume shadow challenger.  These fields are parallel
            # paper accounting only; realized_r remains the baseline contract.
            "strategy_tp1_volume_threshold": "REAL",
            "strategy_tp1_extra_close_frac": "REAL",
            "tp1_hit_volume_ratio": "REAL",
            "tp1_extra_close_frac": "REAL",
            "tp1_extra_exit_price": "REAL",
            "tp1_extra_exit_at": "REAL",
            "tp1_volume_candidate_r": "REAL",
            # Signals forced through only to measure a disabled Claude gate stay
            # visible and resolvable, but must never reach a real-money opener.
            "autotrade_eligible": "INTEGER NOT NULL DEFAULT 1",
            # SL-wick diagnostic (2026-07-22): on an SL_HIT, 1 = the deep global
            # feed (BTC-USDT-SWAP) ALSO breached the stop (real reversal),
            # 0 = only the thin X-Perp wicked to it (execution noise, not a real
            # move). NULL = not an SL or check unavailable. Lets us measure how
            # much of the live SL rate is X-Perp thin-book noise vs true reversals.
            "sl_xperp_only": "INTEGER",
            # Sniper label (config.py SNIPER_TAG_ENABLED) — the historically
            # best-resolving 2.5% of the stream. A marker, never a gate: it
            # changes no signal, it only lets the position be sized by hand and
            # its live win rate compared to the backtest's 85.1%/+0.641R.
            "sniper":        "INTEGER DEFAULT 0",
            # Sizing context (2026-08-24). The autotrader sizes from the DB row,
            # not from the in-memory setup, so any field a size multiplier keys
            # on has to survive the insert or the rule silently applies in the
            # backtest only — see SESSION_SIZE_MULT / HTF_NEUTRAL_4H_SIZE_MULT.
            "session":       "TEXT",
            "trend_4h":      "TEXT",
            "bos_extension_atr": "REAL",
            "vol_atr_pct":       "REAL",
            # 2026-08-26. Same reason as the block above: LONDON_VOL_MIN keys
            # on volume_ratio and HTF_NEUTRAL_1H_SIZE_MULT on trend_1h, and
            # neither existed on the row, so both rules would have sized
            # correctly in the backtest and done nothing at all in production.
            "volume_ratio":  "REAL",
            "trend_1h":      "TEXT",
            # 2026-08-27: CHOP_SIZE_MULT keys on eff_ratio as well, and it was
            # the one field of the three not on the row.
            "eff_ratio":     "REAL",
            # 2026-08-27: OPEN_SPACE_SIZE_MULT needs the distance to the nearest
            # HTF level. Stored RAW (both directions) rather than pre-derived,
            # so the autotrader can pick overhead/underfoot by direction exactly
            # as backtest._size_mult_for does — same derivation from the same
            # inputs keeps the two paths honest.
            "overhead_atr":  "REAL",
            "underfoot_atr": "REAL",
            # 2026-08-28: PARABOLIC_SIZE_MULT keys on accel_ratio.
            "accel_ratio":   "REAL",
            "buy_pressure":  "REAL",
            # 2026-09-03: RSI_STRETCH_SIZE_MULT keys on the RSI at entry.
            # It was shown to Claude and printed in the signal, but never
            # stored, so the rule could not have fired live no matter what
            # the config said — the same gap trend_1h had on the other desk.
            "rsi":           "REAL",
            # 2026-09-06: the three inputs to the fitted quality score
            # (SETUP_QUALITY_MIN in config.py). trend_score and
            # entry_quality_score were computed and shown but never stored;
            # entry_range_atr did not exist in the live filter at all. Without
            # all three on the row the autotrader cannot size on the score, so
            # the rule would be inert live however well it measures.
            "trend_score":        "REAL",
            "entry_quality_score": "REAL",
            "entry_range_atr":    "REAL",
            # 2026-09-03: the size multiplier ACTUALLY used when this signal
            # was opened. Every input above was already stored, but the
            # product was not, so the only way to weight a past trade by its
            # size was to re-derive it — with TODAY's rules, against a trade
            # opened before half of them existed. Store the answer, not just
            # the ingredients. NULL on rows written before this migration,
            # which the reader treats as 1.0.
            "size_mult":     "REAL",
        }.items():
            _ensure_column(c, "signals", col, ddl)

        c.execute("""
            CREATE TABLE IF NOT EXISTS symbol_blocks (
                symbol        TEXT PRIMARY KEY,
                blocked_until REAL NOT NULL,
                reason        TEXT,
                created_at    REAL NOT NULL,
                stats_json    TEXT
            )
        """)

        # ── User tracking ────────────────────────────────────────────────────
        c.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id       INTEGER PRIMARY KEY,
                username      TEXT,
                first_name    TEXT,
                last_name     TEXT,
                first_seen    REAL NOT NULL,
                last_seen     REAL NOT NULL,
                message_count INTEGER NOT NULL DEFAULT 1
            )
        """)

        # ── Dynamic admins (added via bot; super-admins stay in config.py) ──
        c.execute("""
            CREATE TABLE IF NOT EXISTS admins (
                user_id    INTEGER PRIMARY KEY,
                username   TEXT,
                first_name TEXT,
                added_by   INTEGER,
                added_at   REAL NOT NULL,
                role       TEXT NOT NULL DEFAULT 'admin'
            )
        """)
        _ensure_column(c, "admins", "role", "TEXT NOT NULL DEFAULT 'admin'")

        # ── Persistent bot state (survives restarts) ─────────────────────────
        c.execute("""
            CREATE TABLE IF NOT EXISTS bot_state (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        # ── Claude API budget tracking ────────────────────────────────────────
        # One row per API call. Queried by summing today's spend.
        c.execute("""
            CREATE TABLE IF NOT EXISTS claude_usage (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                ts           REAL NOT NULL,
                tier         TEXT NOT NULL,   -- 'LIGHT' | 'HEAVY'
                input_tok    INTEGER NOT NULL DEFAULT 0,
                output_tok   INTEGER NOT NULL DEFAULT 0,
                cache_write  INTEGER NOT NULL DEFAULT 0,
                cache_read   INTEGER NOT NULL DEFAULT 0,
                cost_usd     REAL NOT NULL DEFAULT 0.0,
                ok           INTEGER NOT NULL DEFAULT 1  -- 0 = failed/timeout
            )
        """)

        # ── Setup log (all setups sent to Claude, approved or rejected) ──────
        c.execute("""
            CREATE TABLE IF NOT EXISTS setup_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                ts          REAL NOT NULL,
                symbol      TEXT NOT NULL,
                direction   TEXT NOT NULL,
                entry_price REAL,
                tp1         REAL,
                tp2         REAL,
                sl          REAL,
                mtf_score   INTEGER,
                decision    TEXT,
                confidence  TEXT,
                risk_score  INTEGER,
                reason      TEXT,
                sent        INTEGER NOT NULL DEFAULT 0,
                session     TEXT,
                entry_source TEXT,
                -- ATR the strategy measured at signal time. The live monitor and
                -- backtest both trail on THIS value; without it the shadow
                -- tracker had to estimate one from forward candles, and the two
                -- disagreed on 13% of outcomes.
                atr         REAL,
                outcome     TEXT,
                reached_tp1 INTEGER NOT NULL DEFAULT 0,
                reached_tp2 INTEGER NOT NULL DEFAULT 0,
                resolved    INTEGER NOT NULL DEFAULT 0,
                resolved_ts REAL,
                trend       TEXT
            )
        """)
        # Migrate older setup_log DBs: outcome-tracking columns (shadow tracker).
        for col, ddl in {
            "atr":          "REAL",
            "sl":           "REAL",
            "session":      "TEXT",
            "entry_source": "TEXT",
            "outcome":      "TEXT",
            "reached_tp1":  "INTEGER NOT NULL DEFAULT 0",
            "reached_tp2":  "INTEGER NOT NULL DEFAULT 0",
            "resolved":     "INTEGER NOT NULL DEFAULT 0",
            "resolved_ts":  "REAL",
            "trend":        "TEXT",
            # Funding is fetched every scan, shown to Claude and used as a HARD
            # gate (skip LONG above +0.05%, SHORT below -0.05%) -- and then
            # thrown away. So the gate that refuses trades has never been
            # measured against outcomes, and its cost cannot be compared with
            # what it avoids: at the median 1.77% stop, 0.05% of funding is
            # 0.028R against a book averaging +0.296R per trade.
            "funding_rate": "REAL",
            # Open Interest shadow feature (logged, not yet acted on).
            "oi_delta_pct": "REAL",
            "oi_regime":    "TEXT",
            "oi_confirms":  "INTEGER",
            # 'live' = judged by Claude in production; 'backtest' = seeded
            # historical outcome (Claude memory prior, excluded from stats).
            "source":       "TEXT NOT NULL DEFAULT 'live'",
            "signal_bar_ts": "REAL",
            "decision_context_json": "TEXT",
            # Immutable execution contract for blocked venue candidates. The
            # signal row already carries these fields, but a capped candidate
            # never becomes a signal. Without a copy here its counterfactual
            # result cannot be replayed on the correct timeframe/horizon.
            "strategy_tp1_close_frac": "REAL",
            "strategy_runner_mode": "TEXT",
            "strategy_runner_target_r": "REAL",
            "strategy_bar_seconds": "INTEGER",
            "strategy_entry_bar_ts": "REAL",
            "strategy_stop_on_close": "INTEGER",
            "strategy_max_bars": "INTEGER",
            "strategy_expire_at": "REAL",
            # Filter-variant A/B experiment (2026-07-24): comma-separated list of
            # variant codes whose filter settings WOULD have admitted this setup
            # (e.g. "A,C,E"). Claude judges each setup ONCE; the verdict is then
            # replayed per-variant, so variants are compared on identical verdicts
            # (no Claude non-determinism between arms) and no extra API cost.
            "variants":     "TEXT",
            # Why a setup Claude APPROVED was still not published. Empty for
            # normal rows. Without this a capped setup is indistinguishable
            # from one Claude rejected (both land at sent=0), which understates
            # Claude's accuracy and pollutes the mirror experiment with setups
            # it actually liked. Values: 'dir_cap' (same-direction correlation
            # cap), 'scan_cap' (MAX_SIGNALS_PER_SCAN).
            "block_reason": "TEXT",
            # How many positions in THIS setup's direction were already open
            # when Claude judged it. Lets us ask whether Claude's own rejection
            # rate responds to a skewed book, separately from the hard cap.
            "open_same_dir": "INTEGER",
            # FK to signals.id once this setup is actually sent. Found
            # 2026-07-31 (live data, AAVEUSDT): a sent setup was independently
            # shadow-tracked on the GLOBAL feed AND separately monitored for
            # real on the X-Perp feed — these can (and did) disagree, e.g. the
            # shadow sim said TP1 while the real position hit SL_HIT at -1.17R.
            # A setup with a real position has an authoritative outcome; it
            # must not run a second, independent simulation that can contradict
            # it. See link_setup_to_signal() / resolve_sent_setups_from_signals().
            "signal_id":    "INTEGER",
            # Realised R of the trade (backtest: real net_r incl. trailed
            # runner; live: left NULL, derived from bracket at read time).
            # Powers expectancy (avg R) in Claude's self-feedback block.
            "net_r":        "REAL",
            # Claude's stated strongest failure mode for the trade — collected
            # for future counter-argument-vs-outcome analysis (which of its
            # own worries actually materialize).
            "counter":      "TEXT",
            # ── Shadow features (2026-08-07): collected, NEVER shown to Claude
            # and NEVER used to filter. Reason for existing: a walk-forward test
            # that day (train 2022-24, test 2025-26) showed the price-shaped
            # features cannot predict a stop at all — a model separating them
            # 23% vs 10% in-sample went flat out-of-sample (17.0% vs 16.8%,
            # AUC 0.52). So the only candidates left are NON-price, and none of
            # them exist in the historical seed, which means they can only be
            # validated by accumulating live. These columns start that clock.
            # Analyse before adding any of them to the prompt — the OI columns
            # above are the cautionary tale: their designed signal (oi_confirms)
            # came out BACKWARDS on 109 live rows.
            #
            # Order book of the X-Perp actually traded, sampled at decision time.
            # Targets a measured failure mode rather than a guess: a third of
            # the stops in the 2026-08-07 report were "X-Perp only" — the deep
            # feed never confirmed the break — i.e. thin-book artefacts. Depth
            # and spread are the direct measure of that thinness.
            "book_spread_bps":  "REAL",   # (ask-bid)/mid in basis points
            "book_depth_usd":   "REAL",   # notional across 20 levels, both sides
            "book_imbalance":   "REAL",   # (bid_depth-ask_depth)/total, -1..+1
            "book_sample_kind": "TEXT",   # live_execution / decision_snapshot
            "book_observed_ts": "REAL",
            # Hours until the next high-impact scheduled macro event, and its
            # title. Genuinely absent from candles by construction.
            "hours_to_event":   "REAL",
            "next_event":       "TEXT",
            # Sniper label (config.py SNIPER_TAG_ENABLED) — a marker on the
            # normal stream, never a gate. Stored so its live win rate can be
            # tracked against the backtest's 85.1%/+0.641R.
            "sniper":           "INTEGER",
        }.items():
            _ensure_column(c, "setup_log", col, ddl)

        # ── Autotrading: allow-listed users + their encrypted OKX keys ───────
        # allowed  — admin put the user on the list (gate for the DM button)
        # active   — onboarding finished, bot opens real positions
        # size_mode is always 'percent' (1-10% of the latest balance)
        c.execute("""
            CREATE TABLE IF NOT EXISTS autotrade_users (
                user_id        INTEGER PRIMARY KEY,
                allowed        INTEGER NOT NULL DEFAULT 1,
                active         INTEGER NOT NULL DEFAULT 0,
                api_key_enc    TEXT,
                api_secret_enc TEXT,
                passphrase_enc TEXT,
                size_mode      TEXT,
                size_value     REAL,
                last_balance   REAL,
                mode_prompt_pending INTEGER NOT NULL DEFAULT 0,
                tp1_close_pct  REAL NOT NULL DEFAULT 0,
                added_by       INTEGER,
                added_at       REAL,
                activated_at   REAL
            )
        """)
        _ensure_column(c, "autotrade_users", "tp1_close_pct", "REAL NOT NULL DEFAULT 0")
        _ensure_column(c, "autotrade_users", "tp1_minimum_close", "INTEGER NOT NULL DEFAULT 0")
        # Legacy releases offered a fixed-dollar mode below $100. Values in the
        # supported 1-10 range represent the same number the clients intended
        # as their per-trade percentage. Unsafe legacy values require a fresh
        # percentage choice and remain inactive until then.
        c.execute("""
            UPDATE autotrade_users
            SET size_mode = 'percent', mode_prompt_pending = 0
            WHERE size_mode = 'fixed' AND size_value BETWEEN 1 AND 10
        """)
        c.execute("""
            UPDATE autotrade_users
            SET active = 0, size_mode = NULL, size_value = NULL,
                mode_prompt_pending = 0
            WHERE size_mode = 'fixed'
        """)
        # Require every user to opt into the new live strategy rollout.  This
        # runs once per persisted database and prevents an old active flag from
        # opening orders immediately after Railway changes deployment mode.
        rollout_key = "autotrade_reconsent_20261104"
        rollout = c.execute(
            "SELECT value FROM bot_state WHERE key = ?", (rollout_key,)
        ).fetchone()
        if rollout is None:
            c.execute("UPDATE autotrade_users SET active = 0")
            c.execute(
                "INSERT INTO bot_state (key, value) VALUES (?, ?)",
                (rollout_key, "done"),
            )

        # ── Zone watch: setups approved but not yet published ─────────────────
        # Claude has said yes; we are holding until price trades back INTO the
        # setup's own zone (config.py ZONE_WATCH_ENABLED). In the DB rather than
        # in memory on purpose: this project redeploys often and an in-memory
        # watch list would silently drop every pending setup on every deploy —
        # the same bug class as the cooldowns fixed on 2026-08-03.
        # status: watching -> published | expired | cancelled
        c.execute("""
            CREATE TABLE IF NOT EXISTS signal_watch (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol      TEXT NOT NULL,
                direction   TEXT NOT NULL,
                zone_low    REAL NOT NULL,
                zone_high   REAL NOT NULL,
                payload     TEXT NOT NULL,   -- full analysis dict as JSON
                created_at  REAL NOT NULL,
                expires_at  REAL NOT NULL,
                status      TEXT NOT NULL DEFAULT 'watching',
                resolved_at REAL,
                fill_price  REAL
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_watch_status ON signal_watch(status)")

        # ── Autotrading: one row per live position per user per signal ───────
        c.execute("""
            CREATE TABLE IF NOT EXISTS autotrade_positions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                signal_id   INTEGER NOT NULL,
                user_id     INTEGER NOT NULL,
                inst_id     TEXT NOT NULL,
                direction   TEXT NOT NULL,
                sz          REAL NOT NULL,
                entry_px    REAL,
                margin_usd  REAL,
                sl_algo_id  TEXT,
                sl_px       REAL,
                tp1_algo_id TEXT,
                tp1_sz      REAL,
                status      TEXT NOT NULL DEFAULT 'OPEN',
                opened_at   REAL NOT NULL,
                closed_at   REAL,
                close_reason TEXT,
                error       TEXT
            )
        """)
        _ensure_column(c, "autotrade_positions", "tp1_algo_id", "TEXT")
        _ensure_column(c, "autotrade_positions", "tp1_sz", "REAL")
        _ensure_column(c, "autotrade_positions", "tp1_skipped_minimum", "INTEGER")
        _ensure_column(c, "autotrade_positions", "entry_filled_sz", "REAL")
        _ensure_column(c, "autotrade_positions", "entry_last_fill_ms", "INTEGER")
        _ensure_column(c, "autotrade_positions", "entry_order_avg_px", "REAL")
        _ensure_column(c, "autotrade_positions", "entry_fill_checked_at", "REAL")
        _ensure_column(c, "autotrade_positions", "exit_receipt_json", "TEXT")
        _ensure_column(c, "autotrade_positions", "exit_receipt_checked_at", "REAL")
        c.execute("""
            CREATE TABLE IF NOT EXISTS autotrade_market_closes (
                client_order_id TEXT PRIMARY KEY NOT NULL,
                position_id INTEGER NOT NULL,
                requested_at REAL NOT NULL
            )
        """)
        c.execute("""CREATE INDEX IF NOT EXISTS idx_autotrade_market_closes_position
                     ON autotrade_market_closes(position_id, requested_at DESC)""")
        _ensure_column(c, "autotrade_positions", "client_order_id", "TEXT")
        _ensure_column(c, "autotrade_positions", "entry_submit_started_at", "REAL")
        _ensure_column(c, "autotrade_positions", "entry_account_short_count", "INTEGER")
        _ensure_column(c, "autotrade_positions", "entry_account_unknown_side_count", "INTEGER")
        _ensure_column(c, "autotrade_positions", "account_key", "TEXT")
        _ensure_column(c, "autotrade_positions", "shared_claim_id", "TEXT")
        _ensure_column(c, "autotrade_positions", "shared_epoch", "TEXT")
        _ensure_column(c, "autotrade_positions", "shared_released_at", "REAL DEFAULT 0")
        c.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_autotrade_client_order
            ON autotrade_positions(user_id, client_order_id)
            WHERE client_order_id IS NOT NULL AND client_order_id != ''
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS rpi_entry_observations (
                stage TEXT NOT NULL, candidate_id INTEGER NOT NULL, observed_at REAL NOT NULL,
                rescued INTEGER NOT NULL, evidence_json TEXT NOT NULL,
                PRIMARY KEY (stage, candidate_id)
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_rpi_entries_observed ON rpi_entry_observations(observed_at)")
        c.execute("""
            CREATE TABLE IF NOT EXISTS swap_entry_observations (
                stage TEXT NOT NULL, candidate_id INTEGER NOT NULL, observed_at REAL NOT NULL,
                rescued INTEGER NOT NULL, evidence_json TEXT NOT NULL,
                PRIMARY KEY (stage, candidate_id)
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_swap_entries_observed ON swap_entry_observations(observed_at)")
        c.execute("""
            CREATE TABLE IF NOT EXISTS breakout_exit_observations (
                position_id INTEGER NOT NULL, boundary INTEGER NOT NULL, observed_at REAL NOT NULL,
                evidence_json TEXT NOT NULL, PRIMARY KEY(position_id,boundary)
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_breakout_exit_observed ON breakout_exit_observations(observed_at)")


def record_rpi_entry_observation(stage: str, candidate_id: int, observed_at: float, evidence: dict) -> bool:
    """Keep the first contemporaneous comparison for a signal and stage."""
    with _conn() as c:
        c.execute("DELETE FROM rpi_entry_observations WHERE observed_at < ?", (observed_at - 35 * 86400,))
        return c.execute("""
            INSERT INTO rpi_entry_observations (stage,candidate_id,observed_at,rescued,evidence_json)
            VALUES (?,?,?,?,?) ON CONFLICT(stage,candidate_id) DO NOTHING
        """, (stage, candidate_id, observed_at, int(evidence['rescued']),
              json.dumps(evidence, allow_nan=False, separators=(',', ':')))).rowcount == 1


def get_rpi_entry_counts(since: float) -> dict:
    with _conn() as c:
        rows = c.execute("""
            SELECT stage, COUNT(*) AS checked, SUM(rescued) AS rescued
            FROM rpi_entry_observations WHERE observed_at >= ? GROUP BY stage
        """, (since,)).fetchall()
    return {row['stage']: (row['checked'], row['rescued']) for row in rows}


def record_swap_entry_observation(stage: str, candidate_id: int, observed_at: float, evidence: dict) -> bool:
    with _conn() as c:
        c.execute("DELETE FROM swap_entry_observations WHERE observed_at < ?", (observed_at - 35 * 86400,))
        return c.execute("""
            INSERT INTO swap_entry_observations (stage,candidate_id,observed_at,rescued,evidence_json)
            VALUES (?,?,?,?,?) ON CONFLICT(stage,candidate_id) DO NOTHING
        """, (stage, candidate_id, observed_at, int(evidence['rescued']),
              json.dumps(evidence, allow_nan=False, separators=(',', ':')))).rowcount == 1


def get_swap_entry_counts(since: float) -> tuple[int, int]:
    with _conn() as c:
        row = c.execute("""
            SELECT COUNT(*) AS checked, COALESCE(SUM(rescued),0) AS rescued
            FROM swap_entry_observations WHERE observed_at >= ?
        """, (since,)).fetchone()
    return row['checked'], row['rescued']


def breakout_exit_positions(boundary: int) -> list:
    """Use confirmed, protected entries still at their original size."""
    with _conn(timeout=2.) as c:
        rows = c.execute("""
            SELECT p.id, p.signal_id, p.inst_id, p.direction, p.entry_last_fill_ms, p.entry_filled_sz,
                   s.symbol, s.strategy_entry_bar_ts, s.entry_price, s.sl, s.tp1
            FROM autotrade_positions p JOIN signals s ON s.id=p.signal_id
            WHERE s.strategy_entry_bar_ts IN (?,?) AND s.status='OPEN' AND s.autotrade_eligible=1
              AND p.status='OPEN' AND p.sl_algo_id!='' AND p.sz=p.entry_filled_sz AND p.entry_filled_sz>0
              AND p.entry_last_fill_ms >= s.strategy_entry_bar_ts*1000 AND p.entry_last_fill_ms < ?
              AND NOT EXISTS (SELECT 1 FROM breakout_exit_observations o WHERE o.position_id=p.id AND o.boundary=?)
            ORDER BY p.id LIMIT 16
        """, (boundary-900,boundary-1800,boundary*1000,boundary)).fetchall()
    return [dict(row) for row in rows]


def record_breakout_exit_observation(position_id: int, boundary: int, observed_at: float, evidence: dict) -> bool:
    payload = json.dumps(evidence,allow_nan=False,separators=(',',':'))
    with _conn(timeout=2.) as c:
        c.execute('DELETE FROM breakout_exit_observations WHERE observed_at < ?',(observed_at-35*86400,))
        return c.execute("""
            INSERT INTO breakout_exit_observations (position_id,boundary,observed_at,evidence_json)
            SELECT p.id,?,?,? FROM autotrade_positions p JOIN signals s ON s.id=p.signal_id
            WHERE p.id=? AND p.status='OPEN' AND p.sz=p.entry_filled_sz AND s.status='OPEN'
            ON CONFLICT(position_id,boundary) DO NOTHING
        """, (boundary,observed_at,payload,position_id)).rowcount==1


def get_breakout_exit_counts(since: float) -> tuple[int,int,int]:
    with _conn(timeout=2.) as c:
        row = c.execute("""
            SELECT COUNT(*) AS checked,
                   COALESCE(SUM(json_extract(o.evidence_json,'$.status')='quoted'),0) AS quoted,
                   COALESCE(SUM(json_extract(o.evidence_json,'$.status')='quoted'
                       AND p.status='CLOSED'
                       AND json_extract(p.exit_receipt_json,'$.pnl_after_fees_usdc') IS NOT NULL
                       AND json_extract(p.exit_receipt_json,'$.last_exit_ms') > o.observed_at*1000),0) AS closed
            FROM breakout_exit_observations o JOIN autotrade_positions p ON p.id=o.position_id
            WHERE o.observed_at>=?
        """, (since,)).fetchone()
    return row['checked'],row['quoted'],row['closed']


def get_bot_state(key: str) -> str | None:
    """Read a persistent bot state value. Returns None if key not set."""
    with _conn() as c:
        row = c.execute("SELECT value FROM bot_state WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None


def set_bot_state(key: str, value: str) -> None:
    """Write a persistent bot state value (upsert)."""
    with _conn() as c:
        c.execute("""
            INSERT INTO bot_state (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """, (key, value))


def compare_and_set_bot_state(key: str, expected: str, value: str) -> bool:
    """Do not replace a risk snapshot that another worker changed meanwhile."""
    with _conn() as c:
        return c.execute('UPDATE bot_state SET value=? WHERE key=? AND value=?',
                         (value,key,expected)).rowcount == 1


def delete_signal(signal_id: int) -> bool:
    """Hard-delete a signal row by ID. Returns True if a row was removed."""
    with _conn() as c:
        cur = c.execute("DELETE FROM signals WHERE id = ?", (signal_id,))
        return cur.rowcount > 0


def get_recent_signals(limit: int = 20) -> list:
    """Return the most recent signals (any status) for admin review."""
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM signals ORDER BY opened_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def get_signals_count(symbol: str = None) -> int:
    """Total number of signals (optionally filtered by symbol)."""
    with _conn() as c:
        if symbol:
            row = c.execute(
                "SELECT COUNT(*) FROM signals WHERE symbol = ?", (symbol,)
            ).fetchone()
        else:
            row = c.execute("SELECT COUNT(*) FROM signals").fetchone()
        return int(row[0])


def get_signals_page(limit: int, offset: int, symbol: str = None) -> list:
    """Return a page of signals (newest first), optionally filtered by symbol."""
    with _conn() as c:
        if symbol:
            rows = c.execute(
                "SELECT * FROM signals WHERE symbol = ? "
                "ORDER BY opened_at DESC LIMIT ? OFFSET ?",
                (symbol, limit, offset),
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM signals ORDER BY opened_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [dict(r) for r in rows]


def get_distinct_signal_symbols() -> list:
    """All distinct symbols that ever appeared in the signals journal, A→Z."""
    with _conn() as c:
        rows = c.execute(
            "SELECT DISTINCT symbol FROM signals ORDER BY symbol ASC"
        ).fetchall()
        return [r["symbol"] for r in rows]


def log_signal(analysis: dict, tp1: float, tp2: float, sl: float) -> int:
    """Insert a new signal into DB. Status starts as OPEN. Returns its row id.

    The id matters: the send path used to re-find this row with
    get_latest_open_signal(symbol) — "newest OPEN row for this symbol" — and
    hand it to both the setup->signal link and the autotrade opener. That is a
    guess, correct only while at most one setup per symbol exists per scan and
    symbols with an open position are filtered out. Returning the real id
    removes the dependency on those invariants.
    """
    with _conn() as c:
        cur = c.execute("""
            INSERT INTO signals (
                symbol, direction, entry_price, tp1, tp2, sl, opened_at, status,
                confidence, reason, entry_low, entry_high, entry_source, market_price, zone_entry_price,
                mtf_score, mtf_score_max, premium, atr, sniper, session, trend_4h,
                bos_extension_atr, vol_atr_pct, volume_ratio, trend_1h, eff_ratio,
                overhead_atr, underfoot_atr, accel_ratio, buy_pressure, rsi,
                trend_score, entry_quality_score, entry_range_atr
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            analysis["symbol"], analysis["direction"], analysis["current_price"],
            tp1, tp2, sl, time_mod.time(),
            analysis.get("confidence", "?"), analysis.get("reason", ""),
            analysis.get("entry_low"), analysis.get("entry_high"),
            analysis.get("entry_source"), analysis.get("market_price"),
            analysis.get("zone_entry_price"),
            analysis.get("mtf_score"), analysis.get("mtf_score"),
            1 if analysis.get("premium") else 0,
            analysis.get("atr"),
            1 if analysis.get("sniper") else 0,
            analysis.get("session"),
            analysis.get("trend_4h"),
            analysis.get("bos_extension_atr"),
            analysis.get("vol_atr_pct"),
            analysis.get("volume_ratio"),
            analysis.get("trend_1h"),
            analysis.get("eff_ratio"),
            analysis.get("overhead_atr"),
            analysis.get("underfoot_atr"),
            analysis.get("accel_ratio"),
            analysis.get("buy_pressure"),
            analysis.get("rsi"),
            analysis.get("trend_score"),
            analysis.get("entry_quality_score"),
            analysis.get("entry_range_atr"),
        ))
        c.execute("""
            UPDATE signals SET
                strategy_tp1_close_frac = ?, strategy_runner_mode = ?,
                strategy_runner_target_r = ?, strategy_bar_seconds = ?,
                strategy_entry_bar_ts = ?, strategy_stop_on_close = ?,
                strategy_max_bars = ?, strategy_expire_at = ?,
                strategy_tp1_volume_threshold = ?,
                strategy_tp1_extra_close_frac = ?, entry_reference_price = ?,
                weak_long_impulse_candidate = ?, strategy_model_quality = ?
            WHERE id = ?
        """, (
            analysis.get("strategy_tp1_close_frac"),
            analysis.get("strategy_runner_mode"),
            analysis.get("fixed_runner_target_r"),
            analysis.get("strategy_bar_seconds"),
            analysis.get("strategy_entry_bar_ts"),
            analysis.get("strategy_stop_on_close"),
            analysis.get("strategy_max_bars"),
            analysis.get("strategy_expire_at"),
            analysis.get("strategy_tp1_volume_threshold"),
            analysis.get("strategy_tp1_extra_close_frac"),
            analysis.get("entry_reference_price"),
            analysis.get("weak_long_impulse_candidate"),
            analysis.get("strategy_model_quality"),
            cur.lastrowid,
        ))
        if analysis.get("_shadow_only"):
            c.execute("UPDATE signals SET autotrade_eligible=0 WHERE id=?", (cur.lastrowid,))
        return cur.lastrowid


def get_signal_by_id(signal_id: int) -> dict | None:
    with _conn() as c:
        row = c.execute("SELECT * FROM signals WHERE id = ?", (signal_id,)).fetchone()
        return dict(row) if row else None


def get_open_signals() -> list:
    """Return all signals that still need monitoring (OPEN + TP1_PARTIAL)."""
    placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
    with _conn() as c:
        rows = c.execute(
            f"SELECT * FROM signals WHERE status IN ({placeholders})",
            ACTIVE_STATUSES,
        ).fetchall()
        return [dict(r) for r in rows]


def update_signal_status(signal_id: int, status: str, exit_price=None, realized_r=None,
                         runner_trail_atr_mult=None, runner_activation_bar_ts=None,
                         tp1_volume_candidate_r=None):
    """
    Update signal lifecycle.
    TP1_PARTIAL records TP1 but keeps signal active for TP2/BE monitoring.
    All other statuses close the signal.
    `realized_r` (optional) stores the actual R for variable-exit closes (trailing).
    `runner_trail_atr_mult` (optional) freezes the context-aware trail chosen at the
    TP1 candle so later monitor cycles reuse it instead of recomputing (post_tp1_v2).
    """
    now = time_mod.time()
    with _conn() as c:
        if status == "TP1_PARTIAL":
            c.execute("""
                UPDATE signals
                SET status = 'TP1_PARTIAL', tp1_hit_at = ?, tp1_exit_price = ?,
                    runner_trail_atr_mult = ?, runner_activation_bar_ts = ?
                WHERE id = ? AND status = 'OPEN'
            """, (now, exit_price, runner_trail_atr_mult,
                  runner_activation_bar_ts, signal_id))
        else:
            c.execute("""
                UPDATE signals SET status = ?, closed_at = ?, exit_price = ?,
                    realized_r = ?, tp1_volume_candidate_r = ?
                WHERE id = ?
            """, (status, now, exit_price, realized_r,
                  tp1_volume_candidate_r, signal_id))


def record_tp1_volume_observation(signal_id: int, *, volume_ratio: float,
                                  extra_fraction: float, exit_price: float,
                                  observed_at: float) -> bool:
    """Persist the completed TP1 candle once for parallel paper accounting."""
    with _conn() as c:
        cursor = c.execute("""
            UPDATE signals SET tp1_hit_volume_ratio = ?,
                tp1_extra_close_frac = ?, tp1_extra_exit_price = ?,
                tp1_extra_exit_at = ?
            WHERE id = ? AND tp1_hit_volume_ratio IS NULL
        """, (float(volume_ratio), float(extra_fraction), float(exit_price),
              float(observed_at), signal_id))
        return cursor.rowcount == 1


def set_sl_xperp_only(signal_id: int, xperp_only: int) -> None:
    """Record the SL-wick diagnostic on a stopped-out signal (see schema note)."""
    with _conn() as c:
        c.execute("UPDATE signals SET sl_xperp_only = ? WHERE id = ?",
                  (int(xperp_only), signal_id))


def set_signal_size_mult(signal_id: int, mult: float) -> None:
    """Record the position-size multiplier this signal actually traded at.

    Written once, when the first autotrader opens the signal. The value is
    signal-level (it reads only the signal's own fields), so every user gets
    the same number and a repeat write is a no-op rather than a conflict.

    Kept OUT of the risk-normalisation step that follows it in the autotrader:
    that step exists to make 1R cost the same money whatever the stop width, so
    it does not scale R. The rule multipliers above it do, which is exactly
    what backtest._size_mult_for applies to gross_r and net_r.
    """
    with _conn() as c:
        c.execute("UPDATE signals SET size_mult = ? WHERE id = ?",
                  (float(mult), signal_id))


def get_sl_wick_stats(since_ts: float) -> dict:
    """Of SL closes since since_ts, how many were X-Perp-only wicks (thin-book
    noise) vs confirmed by the deep global feed (real reversals)."""
    with _conn() as c:
        rows = c.execute(
            "SELECT sl_xperp_only FROM signals "
            "WHERE status = 'SL_HIT' AND closed_at >= ? AND sl_xperp_only IS NOT NULL",
            (since_ts,),
        ).fetchall()
    n = len(rows)
    xperp_only = sum(1 for r in rows if r["sl_xperp_only"] == 1)
    return {
        "n": n,
        "xperp_only": xperp_only,
        "confirmed": n - xperp_only,
        "xperp_only_pct": (xperp_only / n * 100) if n else 0.0,
    }


def _status_to_r(status: str) -> float:
    """Approximate R from a status alone. Delegates — do not reimplement.

    This was a THIRD hand-written copy of the R model (TP2_HIT=1.5,
    TP1_HIT=0.5, "50% at 1R + 50% at 2R"), the arithmetic of a 50%-at-TP1
    profile the bot stopped running when EXIT_PROFILE became post_tp1_v2 and
    TP1 moved to 0.6R. It fed get_symbol_performance, which feeds
    auto_block_bad_symbols — a real decision that stops the bot trading a
    symbol. Counting BREAKEVEN as +0.5R made it score as a WIN, inflating both
    win rate and profit factor, so bad symbols were under-blocked.

    Found 2026-08-16 while auditing the two copies fixed earlier the same day.
    Kept as a name because several call sites use it; the body is gone.
    """
    return _status_r(status)


def get_symbol_performance(symbol: str, lookback: int = None) -> dict:
    """Return recent closed-signal performance for one symbol.

    Floored at LIVE_HIST_EPOCH_TS (2026-08-07). This feeds auto_block_bad_symbols,
    which STOPS THE BOT TRADING A SYMBOL — a real decision, not a report — and it
    had no time window at all, just "the last N closed signals". Checked against
    live data: BTCUSDT had 8 closed trades at a 25% win rate, every one of them
    from before the 31.07 parity fixes, against thresholds of 8 trades and 35%.
    The bot was one profit-factor check away from blocking its most important
    symbol for a week on the strength of a filter that no longer exists.

    Consequence of the floor: with little post-fix history most symbols now fall
    under AUTO_BLOCK_MIN_TRADES and nothing gets auto-blocked until real evidence
    accumulates. That is the correct failure direction — not blocking on unknown
    is cheaper than blocking on wrong."""
    lookback = lookback or AUTO_BLOCK_LOOKBACK_TRADES
    placeholders = ",".join("?" for _ in FINAL_STATUSES)
    with _conn() as c:
        rows = c.execute(
            f"SELECT status, realized_r, size_mult FROM signals WHERE symbol = ? AND status IN ({placeholders})"
            f" AND opened_at >= ?"
            f" ORDER BY opened_at DESC LIMIT ?",
            [symbol, *FINAL_STATUSES, LIVE_HIST_EPOCH_TS or 0.0, lookback],
        ).fetchall()

    # Prefer the R the monitor actually measured from the trade's own prices.
    # This used to read the status alone and approximate, discarding a stored
    # exact value — on a decision that can stop the bot trading a symbol.
    statuses = [r["status"] for r in rows]
    rs = [_row_r(r) for r in rows]
    gross_profit = sum(r for r in rs if r > 0)
    gross_loss   = abs(sum(r for r in rs if r < 0))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)
    wins  = sum(1 for r in rs if r > 0)
    total = len(rs)
    win_rate = wins / total * 100 if total else 0.0

    return {
        "symbol":        symbol,
        "trades":        total,
        "wins":          wins,
        "win_rate":      round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "total_r":       round(sum(rs), 2),
    }


def get_recent_outcomes(symbol: str, limit: int = 8) -> list:
    """Recent final outcomes for one symbol — fuel for HEAVY coin memory.
    Includes closed_at so the prompt can show recency (a same-symbol reversal
    a few hours after a stop is a whipsaw signal Sonnet can't see otherwise).

    Floored at LIVE_HIST_EPOCH_TS (added 2026-08-07): this had NO time window
    at all, so on a rarely-traded symbol the whole "memory" could be trades
    from the pre-parity-fix bot — a filter with a 50-candle 1h lookback, a 3%
    entry-drift allowance and a wick stop. Claude was being told "here is how
    this coin behaved for you" about software that no longer exists. Its only
    consumer is the HEAVY prompt, so the floor is safe to apply in here."""
    placeholders = ",".join("?" for _ in FINAL_STATUSES)
    with _conn() as c:
        rows = c.execute(
            f"SELECT direction, status, entry_price, exit_price, confidence, mtf_score, closed_at "
            f"FROM signals WHERE symbol = ? AND status IN ({placeholders}) "
            f"AND opened_at >= ? "
            f"ORDER BY opened_at DESC LIMIT ?",
            [symbol, *FINAL_STATUSES, LIVE_HIST_EPOCH_TS or 0.0, limit],
        ).fetchall()
    return [dict(r) for r in rows]


def set_symbol_block(symbol: str, days: int, reason: str, stats: dict = None) -> None:
    now   = time_mod.time()
    until = now + days * 86400
    with _conn() as c:
        c.execute("""
            INSERT INTO symbol_blocks (symbol, blocked_until, reason, created_at, stats_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                blocked_until = excluded.blocked_until,
                reason = excluded.reason,
                created_at = excluded.created_at,
                stats_json = excluded.stats_json
        """, (symbol, until, reason, now, json.dumps(stats or {}, ensure_ascii=False)))


def is_symbol_auto_blocked(symbol: str) -> bool:
    now = time_mod.time()
    with _conn() as c:
        row = c.execute(
            "SELECT blocked_until FROM symbol_blocks WHERE symbol = ?", (symbol,)
        ).fetchone()
        if not row:
            return False
        if float(row["blocked_until"]) <= now:
            c.execute("DELETE FROM symbol_blocks WHERE symbol = ?", (symbol,))
            return False
        return True


def get_active_symbol_blocks() -> list:
    now = time_mod.time()
    with _conn() as c:
        c.execute("DELETE FROM symbol_blocks WHERE blocked_until <= ?", (now,))
        rows = c.execute(
            "SELECT * FROM symbol_blocks WHERE blocked_until > ? ORDER BY blocked_until DESC",
            (now,),
        ).fetchall()
        return [dict(r) for r in rows]


def auto_block_bad_symbols() -> list:
    """Block symbols with consistently bad closed-signal stats. No API calls."""
    if not AUTO_BLOCK_ENABLED:
        return []

    placeholders = ",".join("?" for _ in FINAL_STATUSES)
    with _conn() as c:
        symbols = [
            r["symbol"] for r in c.execute(
                f"SELECT DISTINCT symbol FROM signals WHERE status IN ({placeholders})",
                FINAL_STATUSES,
            ).fetchall()
        ]

    blocked = []
    for symbol in symbols:
        if is_symbol_auto_blocked(symbol):
            continue
        perf = get_symbol_performance(symbol)
        if perf["trades"] < AUTO_BLOCK_MIN_TRADES:
            continue
        if perf["profit_factor"] <= AUTO_BLOCK_MAX_PROFIT_FACTOR and \
           perf["win_rate"] <= AUTO_BLOCK_MAX_WIN_RATE:
            reason = (
                f"Auto-block {AUTO_BLOCK_DAYS}d: "
                f"PF={perf['profit_factor']} WR={perf['win_rate']}% trades={perf['trades']}"
            )
            set_symbol_block(symbol, AUTO_BLOCK_DAYS, reason, perf)
            blocked.append({"symbol": symbol, "reason": reason})
    return blocked


def unblock_symbol(symbol: str) -> None:
    """Manually remove a symbol from the block list."""
    with _conn() as c:
        c.execute("DELETE FROM symbol_blocks WHERE symbol = ?", (symbol,))


# ── User tracking ────────────────────────────────────────────────────────────

def upsert_user(user_id: int, username: str = None,
                first_name: str = None, last_name: str = None) -> None:
    """Insert or update a user record on every bot interaction."""
    now = time_mod.time()
    with _conn() as c:
        c.execute("""
            INSERT INTO users (user_id, username, first_name, last_name,
                               first_seen, last_seen, message_count)
            VALUES (?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(user_id) DO UPDATE SET
                username      = COALESCE(excluded.username,    username),
                first_name    = COALESCE(excluded.first_name,  first_name),
                last_name     = COALESCE(excluded.last_name,   last_name),
                last_seen     = excluded.last_seen,
                message_count = message_count + 1
        """, (user_id, username, first_name, last_name, now, now))


def get_user_by_id(user_id: int) -> dict | None:
    """Return a single user record or None."""
    with _conn() as c:
        row = c.execute("SELECT * FROM users WHERE user_id = ?",
                        (user_id,)).fetchone()
        return dict(row) if row else None


def get_all_users(limit: int = 20, offset: int = 0, query: str = "") -> list:
    """Return users sorted by most recent interaction. Supports pagination + search."""
    with _conn() as c:
        if query:
            q = f"%{query.lower()}%"
            rows = c.execute(
                "SELECT * FROM users WHERE LOWER(username) LIKE ? OR CAST(user_id AS TEXT) LIKE ? "
                "ORDER BY last_seen DESC LIMIT ? OFFSET ?",
                (q, q, limit, offset),
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM users ORDER BY last_seen DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [dict(r) for r in rows]


def get_users_count(query: str = "") -> int:
    """Total user count (optionally filtered by search query)."""
    with _conn() as c:
        if query:
            q = f"%{query.lower()}%"
            row = c.execute(
                "SELECT COUNT(*) FROM users WHERE LOWER(username) LIKE ? OR CAST(user_id AS TEXT) LIKE ?",
                (q, q),
            ).fetchone()
        else:
            row = c.execute("SELECT COUNT(*) FROM users").fetchone()
        return row[0] if row else 0


# ── Dynamic admin management ──────────────────────────────────────────────────

def add_dynamic_admin(user_id: int, username: str = None,
                      first_name: str = None, added_by: int = None,
                      role: str = "admin") -> None:
    """Add (or update) a dynamic admin/moderator entry in DB.
    role: 'admin' (full panel) | 'moderator' (monitoring + autotrade allow-list only)."""
    now = time_mod.time()
    with _conn() as c:
        c.execute("""
            INSERT INTO admins (user_id, username, first_name, added_by, added_at, role)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                username   = COALESCE(excluded.username,   username),
                first_name = COALESCE(excluded.first_name, first_name),
                role       = excluded.role
        """, (user_id, username, first_name, added_by, now, role))


def remove_dynamic_admin(user_id: int) -> None:
    """Remove a dynamic admin/moderator from DB."""
    with _conn() as c:
        c.execute("DELETE FROM admins WHERE user_id = ?", (user_id,))


def get_dynamic_admins() -> list:
    """Return all dynamic admins/moderators ordered by when they were added."""
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM admins ORDER BY added_at ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def is_dynamic_admin(user_id: int) -> bool:
    """True when user_id has an entry in the admins table (admin OR moderator)."""
    with _conn() as c:
        return c.execute(
            "SELECT 1 FROM admins WHERE user_id = ?", (user_id,)
        ).fetchone() is not None


def get_dynamic_role(user_id: int) -> str | None:
    """'admin' | 'moderator' | None (not a dynamic admin/moderator)."""
    with _conn() as c:
        row = c.execute(
            "SELECT role FROM admins WHERE user_id = ?", (user_id,)
        ).fetchone()
        return row["role"] if row else None


# ── Claude budget tracking ────────────────────────────────────────────────────

# Pricing per 1M tokens (USD) — update if Anthropic changes rates.
_CLAUDE_PRICES = {
    # model_prefix: (input, cache_write, cache_read, output)
    "claude-haiku":  (1.00, 1.25, 0.10, 5.00),
    "claude-sonnet": (3.00, 3.75, 0.30, 15.00),
}

def _model_price(model: str) -> tuple:
    for prefix, prices in _CLAUDE_PRICES.items():
        if prefix in model.lower():
            return prices
    return _CLAUDE_PRICES["claude-haiku"]   # safe default


def log_claude_call(tier: str, model: str, usage, ok: bool = True) -> float:
    """
    Record one Claude API call and return its cost in USD.
    `usage` is the anthropic Usage object (input_tokens, output_tokens,
    cache_creation_input_tokens, cache_read_input_tokens).
    """
    inp  = getattr(usage, "input_tokens", 0) or 0
    out  = getattr(usage, "output_tokens", 0) or 0
    cw   = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cr   = getattr(usage, "cache_read_input_tokens", 0) or 0

    p_in, p_cw, p_cr, p_out = _model_price(model)
    cost = (inp * p_in + cw * p_cw + cr * p_cr + out * p_out) / 1_000_000

    with _conn() as c:
        c.execute("""
            INSERT INTO claude_usage (ts, tier, input_tok, output_tok,
                                      cache_write, cache_read, cost_usd, ok)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (time_mod.time(), tier, inp, out, cw, cr, round(cost, 6), int(ok)))
    return round(cost, 6)


def get_claude_spend_today() -> float:
    """Return total Claude USD spend since midnight UTC today."""
    import time as _t
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    with _conn() as c:
        row = c.execute(
            "SELECT COALESCE(SUM(cost_usd),0) FROM claude_usage WHERE ts >= ?",
            (midnight,)
        ).fetchone()
    return float(row[0])


def get_claude_spend_stats() -> dict:
    """Return spend summary: today, this week, total."""
    import time as _t
    from datetime import datetime, timezone
    now_ts = _t.time()
    now    = datetime.now(timezone.utc)
    today  = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    week   = now_ts - 7 * 86400
    with _conn() as c:
        def _sum(since):
            r = c.execute(
                "SELECT COALESCE(SUM(cost_usd),0), COUNT(*) FROM claude_usage WHERE ts >= ?",
                (since,)
            ).fetchone()
            return round(float(r[0]), 4), int(r[1])
        today_usd, today_calls = _sum(today)
        week_usd,  week_calls  = _sum(week)
        total_usd, total_calls = _sum(0)
    return {
        "today_usd": today_usd, "today_calls": today_calls,
        "week_usd":  week_usd,  "week_calls":  week_calls,
        "total_usd": total_usd, "total_calls": total_calls,
    }


def get_symbols_performance(days: int = 30, since_ts: float = None) -> list:
    """
    Per-symbol closed-signal performance over `days` days (or since_ts epoch).
    Returns list of dicts sorted by total_r descending.
    """
    cutoff = since_ts if since_ts is not None else (time_mod.time() - days * 86400)
    placeholders = ",".join("?" for _ in FINAL_STATUSES)
    with _conn() as c:
        rows = c.execute(
            f"SELECT symbol, status, realized_r, size_mult FROM signals "
            f"WHERE opened_at >= ? AND status IN ({placeholders})",
            [cutoff, *FINAL_STATUSES],
        ).fetchall()

    from collections import defaultdict
    by_sym: dict = defaultdict(list)
    for r in rows:
        by_sym[r["symbol"]].append(_row_r(r))

    results = []
    for sym, rs in by_sym.items():
        total   = len(rs)
        wins    = sum(1 for r in rs if r > 0)
        total_r = round(sum(rs), 2)
        results.append({
            "symbol":   sym,
            "trades":   total,
            "wins":     wins,
            "win_rate": round(wins / total * 100, 1) if total else 0.0,
            "total_r":  total_r,
        })

    results.sort(key=lambda x: x["total_r"], reverse=True)
    return results


# Banked at TP1 itself. Under the live exit profile (post_tp1_v2) TP1_CLOSE_FRAC
# is 0 — nothing is closed there, TP1 only arms the trail — so this is 0.0. It is
# derived rather than written down so it stays true if the profile ever changes.
_TP1_BANKED_R = float(TP1_CLOSE_FRAC) * float(TP1_R_MULT)
# The runner's outcome is genuinely variable, so no formula can produce it. This
# is the measured median of 1444 trailed exits on the 18k-candle backtest
# (2026-08-16); the mean is higher (+0.735) but a fallback should not flatter.
# Re-measured 2026-08-25 on the honest model at unit size: 673 trail exits,
# median +0.654, mean +0.705.
_TRAIL_FALLBACK_R = 0.65


def _status_r(status: str) -> float:
    """R of a closed outcome — FALLBACK ONLY, for rows with no realized_r.

    Every close path in the monitor writes realized_r from the trade's real
    prices, so this fires only on rows closed before that column existed, and
    those sit below LIVE_HIST_EPOCH_TS where the stats clamp excludes them.

    It was nevertheless wrong: the values encoded a 50%-at-TP1 model with
    TP1=1.0R (TP2_HIT=1.5, TP1_HIT=0.5), a geometry the bot stopped running
    when the exit profile moved to post_tp1_v2 and TP1 moved to 0.6R. A silent
    fallback that lies is worse than one that is obviously absent, hence the
    derivation below. Measured check on 1758 backtest trades: TP2 exits really
    average +1.962R against the 2.0 this returns.
    """
    # Full position rides to TP2 (nothing banked at TP1 while the frac is 0).
    if status == "TP2_HIT":
        return _TP1_BANKED_R + (1.0 - float(TP1_CLOSE_FRAC)) * float(TP2_R_MULT)
    if status == "TP1_TRAIL":
        return _TP1_BANKED_R + (1.0 - float(TP1_CLOSE_FRAC)) * _TRAIL_FALLBACK_R
    # Reached TP1, then gave the runner back at entry (or ran out of clock):
    # only the banked share counts, which is currently nothing.
    if status in ("TP1_HIT", "BREAKEVEN", "TP1_EXPIRED"):
        return _TP1_BANKED_R
    if status == "SL_HIT":
        return -1.00
    # Expired before any TP. Measured -0.187R (fees plus adverse drift), but a
    # fallback for an unresolved row should not invent a loss.
    return 0.0


def _size_of(row) -> float:
    """The size multiplier this signal traded at; 1.0 when unknown.

    NULL on every row written before the 2026-09-03 migration, and on any
    signal no autotrader ever opened. Both mean "one unit", which is what the
    number already meant before the column existed — so widening a query to
    include size_mult never restates history, it only starts weighting the
    rows that carry a real value.
    """
    try:
        m = row["size_mult"] if "size_mult" in row.keys() else None
    except (TypeError, AttributeError):
        m = None
    try:
        m = float(m)
    except (TypeError, ValueError):
        return 1.0
    return m if m > 0 else 1.0


def _row_r(row) -> float:
    """Realized R for a row, scaled by the size it actually traded at.

    realized_r is measured per UNIT of risk: the monitor derives it from the
    trade's own prices and knows nothing about position size. The account does
    not experience unit R — a half-size BTC trade that stops out costs half as
    much money, and a 1.5x counter-structure winner earns half again as much.
    backtest.py multiplies gross_r and net_r by exactly this factor, so leaving
    it out here made the report and the model answer different questions, with
    the report answering the one nobody asked.
    """
    rr = row["realized_r"] if "realized_r" in row.keys() else None
    if rr is not None:
        return float(rr) * _size_of(row)
    return _status_r(row["status"]) * _size_of(row)


def _row_unit_r(row) -> float:
    """Realized R before any legacy strategy size multiplier.

    Telegram users choose one margin percentage for every signal.  Their result
    must therefore use the signal outcome itself, rather than an old internal
    size rule that may have been stored on the row.
    """
    rr = row["realized_r"] if "realized_r" in row.keys() else None
    return float(rr) if rr is not None else _status_r(row["status"])


def _row_net_r(row):
    """Estimated net signal R; unknown execution geometry is not a winning trade."""
    try:
        entry, sl = float(row['entry_price']), float(row['sl'])
        risk = abs(entry-sl)
        if not math.isfinite(entry) or not math.isfinite(risk) or entry <= 0 or risk <= 0:
            return None
        cost = 2 * (float(BACKTEST_FEE_RATE)+float(BACKTEST_SLIPPAGE_RATE))*entry/risk
        return _row_r(row)-cost*_size_of(row)
    except (KeyError, TypeError, ValueError):
        return None


def _profit_first_evidence(context: str | None) -> dict:
    try:
        evidence = json.loads(context)["decision_evidence"]
    except (KeyError, TypeError, ValueError):
        return {}
    return evidence if isinstance(evidence, dict) else {}


def _profit_first_family(evidence: dict) -> str | None:
    family = evidence.get("family")
    return family if family in ("breakout", "trend_pullback", "range_reversion") else None


def get_profit_first_signal_family(signal_id: int) -> str | None:
    with _conn(timeout=2.0) as c:
        rows = c.execute("""
            SELECT decision_context_json FROM setup_log
            WHERE signal_id = ? AND source = 'venue_shadow_profit_first_2r'
        """, (signal_id,)).fetchall()
    families = {_profit_first_family(_profit_first_evidence(r[0])) for r in rows}
    return next(iter(families)) if len(families) == 1 else None


def get_profit_first_family_results(since_ts: float, *, now: float) -> dict:
    """One result per signal with family attribution from its decision snapshot."""
    placeholders = ",".join("?" for _ in FINAL_STATUSES)
    with _conn(timeout=2.0) as c:
        rows = c.execute(
            f"""
            SELECT s.id, s.status, s.realized_r, s.entry_price, s.sl, s.direction,
                   s.autotrade_eligible,
                   q.decision_context_json
            FROM signals s
            JOIN setup_log q ON q.signal_id = s.id
            WHERE s.opened_at >= ? AND s.closed_at <= ?
              AND s.status IN ({placeholders})
              AND q.source = 'venue_shadow_profit_first_2r'
            ORDER BY s.id
            """, (max(since_ts, LIVE_HIST_EPOCH_TS or 0.0), now, *FINAL_STATUSES),
        ).fetchall()
    strategy_families = ("breakout", "trend_pullback", "range_reversion")
    families = {key: [] for key in (
        *strategy_families, "unknown",
        *(f"{family}_{side}" for family in strategy_families for side in ("long", "short")),
        "btc_pullback_kept", "btc_pullback_skipped", "btc_pullback_unknown",
        "breakout_long_eligible", "breakout_long_paper",
        "breakout_short_btc_rebound", "breakout_short_other_regime", "breakout_short_unknown_regime",
        "breakout_short_btc_strong_rebound", "breakout_short_btc_small_rebound", "breakout_short_unknown_rebound_size",
    )}
    btc_keys = {frozenset({True}): "btc_pullback_skipped", frozenset({False}): "btc_pullback_kept"}
    breakout_keys = {frozenset({True}): "breakout_short_btc_rebound",
                     frozenset({False}): "breakout_short_other_regime"}
    rebound_size_keys = {frozenset({True}): "breakout_short_btc_strong_rebound",
                         frozenset({False}): "breakout_short_btc_small_rebound"}
    by_id = {}
    for row in rows:
        _, labels, btc_flags, breakout_flags, rebound_sizes = by_id.setdefault(
            row["id"], (row, set(), set(), set(), set()))
        evidence = _profit_first_evidence(row["decision_context_json"])
        family = _profit_first_family(evidence)
        if family is not None:
            labels.add(family)
        against_btc = long_pullback_against_btc(row["direction"], evidence)
        if against_btc is not None:
            btc_flags.add(against_btc)
        during_rebound = short_breakout_during_btc_rebound(row["direction"], evidence)
        if during_rebound is not None:
            breakout_flags.add(during_rebound)
        if during_rebound:
            change = evidence.get("btc_return20_atr")
            if type(change) in (int, float) and math.isfinite(change):
                rebound_sizes.add(change >= 1.)
    for signal, labels, btc_flags, breakout_flags, rebound_sizes in by_id.values():
        key = next(iter(labels)) if len(labels) == 1 else "unknown"
        outcome = None
        try:
            entry, stop, realized = (float(signal[field]) for field in ("entry_price", "sl", "realized_r"))
            correct_side = ((signal["direction"] == "LONG" and stop < entry)
                            or (signal["direction"] == "SHORT" and stop > entry))
            if correct_side and min(entry, stop) > 0 and math.isfinite(realized):
                net = _row_net_r(dict(signal, size_mult=1.0))
                if net is not None and math.isfinite(net):
                    outcome = net
        except (TypeError, ValueError):
            pass
        trade = (signal["status"], outcome)
        families[key].append(trade)
        if key in strategy_families and signal["direction"] in ("LONG", "SHORT"):
            families[f'{key}_{signal["direction"].lower()}'].append(trade)
        if key == "trend_pullback" and signal["direction"] == "LONG":
            families[btc_keys.get(frozenset(btc_flags), "btc_pullback_unknown")].append(trade)
        if key == "breakout" and signal["direction"] == "LONG":
            group = "breakout_long_eligible" if signal["autotrade_eligible"] == 1 else "breakout_long_paper"
            families[group].append(trade)
        if key == "breakout" and signal["direction"] == "SHORT":
            group = breakout_keys.get(frozenset(breakout_flags), "breakout_short_unknown_regime")
            families[group].append(trade)
            if group == "breakout_short_btc_rebound":
                size = rebound_size_keys.get(frozenset(rebound_sizes), "breakout_short_unknown_rebound_size")
                families[size].append(trade)
    return families


def _net_model(rows, margin, leverage, cost, now):
    """Size on settled equity at entry. Equal-time entries precede closes."""
    events = []
    for row in rows:
        try:
            entry, stop, realized = map(float, (row['entry_price'], row['sl'], row['realized_r']))
            opened, closed = float(row['opened_at']), float(row['closed_at'])
            if not (0 < opened <= closed <= now and entry > 0 and stop > 0 and cost >= 0):
                continue
            risk = abs(entry - stop) / entry
            if not math.isfinite(risk) or risk <= 0:
                continue
            net = realized - cost / risk
            change = margin / 100 * leverage * risk * net
            if not math.isfinite(net) or not math.isfinite(change):
                continue
        except (TypeError, ValueError, OverflowError):
            continue
        key = row['signal_key']
        events.extend([(opened, 0, key, change, net), (closed, 1, key, change, net)])
    equity = peak = 1.0
    drawdown = 0.0
    amounts, outcomes = {}, []
    streak = maximum = 0
    for _, closing, key, change, net in sorted(events):
        if not closing:
            amounts[key] = equity * change
            continue
        equity = max(0.0, equity + amounts.pop(key))
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
        outcomes.append(net)
        streak = streak + 1 if net < 0 else 0
        maximum = max(maximum, streak)
    count = len(outcomes)
    wins = sum(value > 0 for value in outcomes)
    total = math.fsum(outcomes)
    return dict(account_model_n=count, account_model_missing=len(rows)-count,
                wins=wins, losses=sum(value < 0 for value in outcomes), flat=outcomes.count(0),
                win_rate=100*wins/count if count else 0, max_loss_streak=maximum,
                unit_total_r=total, unit_r_per_trade=total/count if count else 0,
                account_return_pct=(equity-1)*100, account_max_drawdown_pct=drawdown*100)


def get_stats(days: int = 7, since_ts: float = None,
              margin_pct: float = 3.0, leverage: float = 10.0) -> dict:
    """Aggregate stats with R-value, direction breakdown and recent streak.

    `days`     — rolling window (last N×24h) when since_ts is None. CLAMPED to
                 LIVE_HIST_EPOCH_TS: "last 30 days" otherwise reaches into the
                 pre-parity-fix bot and averages two different systems into one
                 win rate. Every rolling caller (/stats, the admin panel, the
                 weekly digest, the evening ritual) gets the clamp for free.
    `since_ts` — explicit epoch cutoff, NOT clamped: the caller has chosen a
                 window deliberately (Riga midnight for 'today', a typed date,
                 or 0.0 for a genuine all-time view that spans both eras).
    The returned dict carries `since` so a display can say what it really shows.
    """
    if since_ts is not None:
        cutoff = since_ts
    else:
        cutoff = max(time_mod.time() - days * 86400, LIVE_HIST_EPOCH_TS or 0.0)
    with _conn() as c:
        rows = c.execute(
            "SELECT status, direction, opened_at, premium, realized_r, "
            "entry_price, sl, size_mult, closed_at, rowid AS signal_key FROM signals WHERE opened_at >= ? "
            "ORDER BY opened_at, rowid",
            (cutoff,)
        ).fetchall()
        # Last 7 closed signals for streak (independent of days filter)
        streak_rows = c.execute(
            f"SELECT status, realized_r FROM signals "
            f"WHERE status IN ({','.join('?'*len(FINAL_STATUSES))}) "
            f"ORDER BY COALESCE(closed_at, opened_at) DESC, rowid DESC LIMIT 7",
            FINAL_STATUSES,
        ).fetchall()

    rows = [dict(r) for r in rows]

    # ── Basic counts ──────────────────────────────────────────────────────────
    total       = len(rows)
    active_open = sum(1 for r in rows if r["status"] == "OPEN")
    active_tp1  = sum(1 for r in rows if r["status"] == "TP1_PARTIAL")
    closed      = sum(1 for r in rows if r["status"] in FINAL_STATUSES)
    tp1_hit     = sum(1 for r in rows if r["status"] in TP1_STATUSES)
    tp2_hit     = sum(1 for r in rows if r["status"] == "TP2_HIT")
    breakeven   = sum(1 for r in rows if r["status"] == "BREAKEVEN")
    sl_hit      = sum(1 for r in rows if r["status"] == "SL_HIT")
    expired     = sum(1 for r in rows if r["status"] == "EXPIRED")
    tp1_expired = sum(1 for r in rows if r["status"] == "TP1_EXPIRED")
    closed_rows = [r for r in rows if r["status"] in FINAL_STATUSES]
    profitable  = sum(1 for r in closed_rows if _row_unit_r(r) > 0)
    losing      = sum(1 for r in closed_rows if _row_unit_r(r) < 0)
    flat        = closed - profitable - losing

    win_rate = (profitable / closed * 100) if closed else 0.0
    tp1_rate = (tp1_hit    / total  * 100) if total  else 0.0

    # ── Total R ───────────────────────────────────────────────────────────────
    total_r = sum(_row_r(r) for r in rows if r["status"] in FINAL_STATUSES)
    r_per_trade = (total_r / closed) if closed else 0.0
    unit_total_r = sum(_row_unit_r(r) for r in closed_rows)
    unit_r_per_trade = (unit_total_r / closed) if closed else 0.0

    # User-facing deposit model.  A signal's price return is unit-R multiplied
    # by its own stop distance.  Apply the same client-selected margin share and
    # leverage to every closed signal, compounding in signal order.  This is a
    # transparent paper-account estimate; open signals are deliberately absent.
    try:
        model_margin_pct = max(0.0, float(margin_pct))
        model_leverage = max(0.0, float(leverage))
    except (TypeError, ValueError):
        model_margin_pct, model_leverage = 3.0, 10.0
    equity = peak = 1.0
    account_max_dd = 0.0
    account_model_n = 0
    account_model_missing = 0
    loss_run = max_loss_run = 0
    for row in closed_rows:
        unit_r = _row_unit_r(row)
        if unit_r < 0:
            loss_run += 1
            max_loss_run = max(max_loss_run, loss_run)
        else:
            loss_run = 0
        try:
            entry = float(row.get("entry_price") or 0.0)
            stop = float(row.get("sl") or 0.0)
            risk_fraction = abs(entry - stop) / entry
        except (TypeError, ValueError, ZeroDivisionError):
            risk_fraction = 0.0
        if not math.isfinite(risk_fraction) or risk_fraction <= 0:
            account_model_missing += 1
            continue
        trade_return = (model_margin_pct / 100.0) * model_leverage * unit_r * risk_fraction
        equity *= max(0.0, 1.0 + trade_return)
        peak = max(peak, equity)
        if peak > 0:
            account_max_dd = max(account_max_dd, (peak - equity) / peak)
        account_model_n += 1

    # realized_r is GROSS: the monitor derives it from entry/TP/SL prices alone,
    # so it carries no fees and no funding. The backtest reports NET. Comparing
    # the two, or reading "total" as profit, silently overstates the book -- at
    # the old (wrong) rates the whole live edge was inside the cost line.
    #
    # Cost in R is round-trip cost over the stop distance in price, which is why
    # it is computed per trade rather than as one average: a trade with a 1%
    # stop pays twice the R of one with a 2% stop.
    _rt = 2.0 * (float(BACKTEST_FEE_RATE) + float(BACKTEST_SLIPPAGE_RATE))
    _cost_r = 0.0
    _cost_n = 0
    for r in rows:
        if r["status"] not in FINAL_STATUSES:
            continue
        try:
            e = float(r.get("entry_price") or 0.0)
            sl_ = float(r.get("sl") or 0.0)
        except (TypeError, ValueError):
            continue
        if e <= 0 or sl_ <= 0:
            continue
        risk_pct = abs(e - sl_) / e
        if risk_pct <= 0:
            continue
        # Costs scale with size for the same reason the returns do — half a
        # position pays half the round trip. backtest.py multiplies cost_r by
        # the same factor.
        _cost_r += (_rt / risk_pct) * _size_of(r)
        _cost_n += 1
    net_r = total_r - _cost_r
    net_per_trade = (net_r / closed) if closed else 0.0

    # ── Direction breakdown ───────────────────────────────────────────────────
    dir_stats = {}
    for direction in ("LONG", "SHORT"):
        dr = [r for r in rows if r.get("direction") == direction]
        dr_closed = [r for r in dr if r["status"] in FINAL_STATUSES]
        dr_wins   = sum(1 for r in dr_closed if _row_unit_r(r) > 0)
        dr_r      = sum(_row_unit_r(r) for r in dr_closed)
        dir_stats[direction] = {
            "total":    len(dr),
            "closed":   len(dr_closed),
            "wins":     dr_wins,
            "win_rate": round(dr_wins / len(dr_closed) * 100, 1) if dr_closed else 0.0,
            "total_r":  round(dr_r, 2),
        }

    # ── Premium breakdown (💎 OB+FVG overlap + sweep setups) ──────────────────
    prem_rows   = [r for r in rows if r.get("premium")]
    prem_closed = [r for r in prem_rows if r["status"] in FINAL_STATUSES]
    prem_wins   = sum(1 for r in prem_closed if _row_unit_r(r) > 0)
    prem_r      = sum(_row_unit_r(r) for r in prem_closed)
    premium = {
        "total":    len(prem_rows),
        "closed":   len(prem_closed),
        "wins":     prem_wins,
        "win_rate": round(prem_wins / len(prem_closed) * 100, 1) if prem_closed else 0.0,
        "total_r":  round(prem_r, 2),
    }

    # ── Recent streak (last 7 closed, newest first) ───────────────────────────
    streak = []
    for r in streak_rows:
        st = r["status"]
        result = _row_unit_r(r)
        if result > 0:
            streak.append("🏆" if st == "TP2_HIT" else "✅")
        elif result < 0:
            streak.append("❌")
        else:
            streak.append("➖")
    # Count current run (consecutive same OUTCOME GROUP from newest).
    # ✅ and 🏆 are both "win" — mix of them still counts as a streak.
    def _grp(icon): return "win" if icon in ("✅", "🏆") else ("loss" if icon == "❌" else "neutral")
    current_run = 1
    if len(streak) >= 2:
        g0 = _grp(streak[0])
        for i in range(1, len(streak)):
            if _grp(streak[i]) == g0:
                current_run += 1
            else:
                break

    return {
        "days":             days,
        # Effective start actually used, and whether the requested rolling
        # window was cut short by the epoch clamp — so a caller can label
        # "30 дней" honestly when it really holds a week.
        "since":            cutoff,
        "clamped":          (since_ts is None
                             and bool(LIVE_HIST_EPOCH_TS)
                             and cutoff > time_mod.time() - days * 86400 + 1),
        "total":            total,
        "closed":           closed,
        "open":             active_open,
        "tp1_partial_open": active_tp1,
        "tp1_hit":          tp1_hit,
        "tp1_rate":         round(tp1_rate, 1),
        "tp2_hit":          tp2_hit,
        "breakeven":        breakeven,
        "tp1_expired":      tp1_expired,
        "sl_hit":           sl_hit,
        "expired":          expired,
        "win_rate":         round(win_rate, 1),
        "wins":             profitable,
        "losses":           losing,
        "flat":             flat,
        "max_loss_streak":  max_loss_run,
        "total_r":          round(total_r, 2),
        "r_per_trade":      round(r_per_trade, 3),
        "unit_total_r":     round(unit_total_r, 3),
        "unit_r_per_trade": round(unit_r_per_trade, 3),
        "account_return_pct": round((equity - 1.0) * 100.0, 3),
        "account_max_drawdown_pct": round(account_max_dd * 100.0, 3),
        "net_model": _net_model(closed_rows, model_margin_pct, model_leverage, _rt, time_mod.time()),
        "account_model_n":  account_model_n,
        "account_model_missing": account_model_missing,
        "account_margin_pct": model_margin_pct,
        "account_leverage": model_leverage,
        "cost_r":           round(_cost_r, 2),
        "cost_n":           _cost_n,
        "net_r":            round(net_r, 2),
        "net_per_trade":    round(net_per_trade, 3),
        "long":             dir_stats.get("LONG",  {}),
        "short":            dir_stats.get("SHORT", {}),
        "premium":          premium,
        "streak":           streak,
        "current_run":      current_run,
    }


def get_tp1_volume_forward_stats(days: int = 30, *, margin_pct: float = 3.0,
                                 leverage: float = 10.0, since: float = 0.0) -> dict:
    """Compare baseline and volume-bank R on the same new shadow closures."""
    from src.tp1_volume_bank import CONTINUATION_R_THRESHOLD

    cutoff = max(time_mod.time() - days * 86400, LIVE_HIST_EPOCH_TS or 0.0, since)
    with _conn() as c:
        rows = c.execute("""
            SELECT opened_at, entry_price, sl, realized_r,
                   tp1_volume_candidate_r, tp1_extra_close_frac, tp1_extra_exit_price
            FROM signals
            WHERE opened_at >= ?
              AND strategy_tp1_volume_threshold IS NOT NULL
              AND tp1_volume_candidate_r IS NOT NULL
            ORDER BY opened_at, rowid
        """, (cutoff,)).fetchall()
    records = [dict(row) for row in rows]

    continuation_banks = 0
    for row in records:
        row["continuation_r"] = row["realized_r"]
        price = row["tp1_extra_exit_price"]
        risk = abs(float(row["entry_price"]) - float(row["sl"]))
        if (float(row["tp1_extra_close_frac"] or 0) > 0
                and price is not None and risk > 0):
            progress_r = abs(float(price) - float(row["entry_price"])) / risk
            if progress_r < CONTINUATION_R_THRESHOLD:
                row["continuation_r"] = row["tp1_volume_candidate_r"]
                continuation_banks += 1

    def account(field: str) -> tuple[float, float]:
        equity = peak = 1.0
        drawdown = 0.0
        for row in records:
            entry = float(row["entry_price"])
            risk_fraction = abs(entry - float(row["sl"])) / entry
            change = (float(margin_pct) / 100.0) * float(leverage) \
                * float(row[field]) * risk_fraction
            equity *= max(0.0, 1.0 + change)
            peak = max(peak, equity)
            drawdown = max(drawdown, (peak - equity) / peak if peak else 0.0)
        return (round((equity - 1.0) * 100.0, 3),
                round(drawdown * 100.0, 3))

    base_return, base_dd = account("realized_r")
    candidate_return, candidate_dd = account("tp1_volume_candidate_r")
    continuation_return, continuation_dd = account("continuation_r")
    total = len(records)
    return {
        "since": cutoff,
        "n": total,
        "weak_volume_banks": sum(
            1 for row in records if float(row["tp1_extra_close_frac"] or 0) > 0),
        "baseline_win_rate": round(100 * sum(
            float(row["realized_r"]) > 0 for row in records) / total, 1)
            if total else 0.0,
        "candidate_win_rate": round(100 * sum(
            float(row["tp1_volume_candidate_r"]) > 0 for row in records) / total, 1)
            if total else 0.0,
        "baseline_return_pct": base_return,
        "candidate_return_pct": candidate_return,
        "continuation_banks": continuation_banks,
        "continuation_return_pct": continuation_return,
        "continuation_dd_pct": continuation_dd,
        "baseline_dd_pct": base_dd,
        "candidate_dd_pct": candidate_dd,
    }



# ── Setup log ─────────────────────────────────────────────────────────────────

def _prepared_setup_candidate(analysis: dict) -> tuple:
    """Build the immutable setup row before acquiring the SQLite write lock."""
    price = analysis.get("current_price") or 0.0
    tp1 = analysis.get("tp1_level")
    tp2 = analysis.get("tp2_level")
    sl  = None
    try:
        from src.telegram_notifier import bracket_for_analysis  # local: avoid circular import
        tp1, tp2, sl = bracket_for_analysis(analysis, float(price))
    except Exception as e:
        # sl stays None → the row can never be shadow-resolved (the tracker
        # requires a bracket) and sits at resolved=0 forever. Harmless to every
        # consumer, since they all filter resolved=1, but it means this setup's
        # outcome is lost from the learning signal — so it must be visible.
        _log.warning(f"log_setup: bracket calc failed for "
                     f"{analysis.get('symbol','?')} — outcome will not be tracked: {e}")
    return (
            time_mod.time(),
            analysis.get("symbol", ""),
            analysis.get("direction", ""),
            price,
            tp1,
            tp2,
            sl,
            analysis.get("mtf_score"),
            analysis.get("decision", "NO TRADE"),
            analysis.get("confidence", ""),
            analysis.get("risk_score"),
            analysis.get("reason", ""),
            analysis.get("session", ""),
            analysis.get("entry_source", ""),
            analysis.get("atr"),
            analysis.get("swing_trend", ""),
            analysis.get("oi_delta_pct"),
            analysis.get("oi_regime"),
            analysis.get("oi_confirms"),
            analysis.get("counter", ""),
            analysis.get("variants", ""),
            # Shadow setups (filter-variant experiment) are logged as source
            # 'shadow' so every pre-existing analytic — AI accuracy, the mirror
            # experiment, Claude's per-coin memory — keeps filtering on
            # source='live' and stays measured on real signals only. The shadow
            # tracker (get_unresolved_setups) has no source filter, so their
            # outcomes still get resolved for the variant arms.
            analysis.get("source") or "live",
            analysis.get("open_same_dir"),
            # Shadow features — recorded only, never read by the filter or the
            # prompt. See the column comments in init_db().
            analysis.get("book_spread_bps"),
            analysis.get("book_depth_usd"),
            analysis.get("book_imbalance"),
            analysis.get("hours_to_event"),
            analysis.get("next_event"),
            1 if analysis.get("sniper") else 0,
            analysis.get("funding_rate"),
            analysis.get("signal_bar_ts"),
            analysis.get("strategy_tp1_close_frac"),
            analysis.get("strategy_runner_mode"),
            analysis.get("fixed_runner_target_r"),
            analysis.get("strategy_bar_seconds"),
            analysis.get("strategy_entry_bar_ts"),
            analysis.get("strategy_stop_on_close"),
            analysis.get("strategy_max_bars"),
            analysis.get("strategy_expire_at"),
            context_json(analysis.get('_decision_context')),
        )


def _insert_setup_candidate(c, values: tuple) -> int:
    cur = c.execute("""
        INSERT INTO setup_log
            (ts, symbol, direction, entry_price, tp1, tp2, sl,
             mtf_score, decision, confidence, risk_score, reason, sent,
             session, entry_source, atr, trend,
             oi_delta_pct, oi_regime, oi_confirms, counter, variants, source,
             open_same_dir,
             book_spread_bps, book_depth_usd, book_imbalance,
             hours_to_event, next_event, sniper, funding_rate, signal_bar_ts,
             strategy_tp1_close_frac, strategy_runner_mode,
             strategy_runner_target_r, strategy_bar_seconds,
             strategy_entry_bar_ts, strategy_stop_on_close,
             strategy_max_bars, strategy_expire_at, decision_context_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, values)
    return cur.lastrowid


def log_setup_candidate(analysis: dict) -> int:
    """Log a setup that reached Claude (before/after verdict). Returns row id.

    Stores the SAME final TP1/TP2/SL bracket a live trade would use (not the raw
    zone levels) so the shadow tracker can resolve every setup — sent or rejected
    — on one consistent basis. Errors in bracket calc fall back to zone levels.
    """
    values = _prepared_setup_candidate(analysis)
    with _conn() as c:
        return _insert_setup_candidate(c, values)


LOSS_PAUSE_RESEARCH_SOURCE = "venue_shadow_loss_pause_v1"


def log_setup_candidate_once(analysis: dict, *, block_reason: str | None = None) -> int | None:
    """Atomically claim one regime setup per closed bar, including on restart.

    The old SELECT-then-INSERT used two connections.  A startup scan landing on
    a scheduler tick could let both SELECTs see no row and publish the same
    market entry twice.  BEGIN IMMEDIATE serialises that claim and insert.
    """
    signal_bar_ts = analysis.get("signal_bar_ts")
    if signal_bar_ts is None:
        if block_reason is not None:
            raise ValueError("blocked setup requires a signal bar")
        return log_setup_candidate(analysis)
    values = _prepared_setup_candidate(analysis)
    with _conn() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute(
            "SELECT id FROM setup_log WHERE source=? AND symbol=? AND direction=? "
            "AND signal_bar_ts=? LIMIT 1",
            (analysis.get("source") or "live", analysis.get("symbol", ""),
             analysis.get("direction", ""), float(signal_bar_ts)),
        ).fetchone()
        if row:
            return None
        setup_id = _insert_setup_candidate(c, values)
        if block_reason is not None:
            c.execute("UPDATE setup_log SET block_reason=? WHERE id=?", (block_reason, setup_id))
        return setup_id


def mark_setup_blocked(setup_log_id: int, reason: str) -> None:
    """Record that a Claude-APPROVED setup was withheld by a cap, not rejected."""
    if not setup_log_id:
        return
    with _conn() as c:
        c.execute("UPDATE setup_log SET block_reason=? WHERE id=?", (reason, setup_log_id))


def get_cap_impact_stats(since_ts: float) -> dict:
    """Outcomes of valid venue setups blocked before publication.

    This is the direct answer to "did withholding this setup save money or
    cost it": the shadow tracker resolves these rows regardless of whether a
    trade was ever opened, so their realised outcomes are known. A blocked
    setup that would have hit TP1 is opportunity cost; one that would have hit
    SL is a save. Reported per reason so each can be judged on its own — the
    two caps are deliberate risk controls, 'send_failed' is a delivery bug
    (Telegram API failure) and should ideally always read near-zero n.
    """
    out = {}
    with _conn() as c:
        for reason in ("dir_cap", "scan_cap", "hour_cap", "cooldown",
                       "send_failed", "stale_entry"):
            rows = c.execute(
                """SELECT outcome, reached_tp1, net_r FROM setup_log
                   WHERE resolved=1 AND COALESCE(outcome,'') != 'NO_FILL' AND ts >= ? AND block_reason=?
                     AND COALESCE(source,'live')!='backtest'""",
                (since_ts, reason),
            ).fetchall()
            n = len(rows)
            tp1 = sum(1 for r in rows if r["reached_tp1"])
            sl = sum(1 for r in rows if r["outcome"] == "SL")
            # A blocked trade saves the opposite of the R it would have made.
            # Keep the old estimate only for legacy rows without exact net_r.
            saved_r = sum(
                -float(r["net_r"])
                if r["net_r"] is not None else
                (_SHADOW_R_STOP if r["outcome"] == "SL" else
                 -_SHADOW_R_TP1 if r["reached_tp1"] else 0.0)
                for r in rows
            )
            out[reason] = {
                "n": n, "reached_tp1": tp1, "sl": sl,
                "tp1_pct": (tp1 / n * 100) if n else 0.0,
                "sl_pct": (sl / n * 100) if n else 0.0,
                "saved_r": saved_r,
            }
    return out


def get_skew_response_stats(since_ts: float) -> list:
    """Claude's own approval rate bucketed by how skewed the book already was.

    Answers whether the prompt's portfolio block changes Claude's behaviour at
    all, separately from the hard cap (which is code and always binds).
    """
    with _conn() as c:
        rows = c.execute(
            """SELECT decision, open_same_dir, reached_tp1, outcome, resolved
               FROM setup_log
               WHERE ts >= ? AND open_same_dir IS NOT NULL
                 AND COALESCE(source,'live')='live'""",
            (since_ts,),
        ).fetchall()
    buckets = [("0-1", 0, 1), ("2-3", 2, 3), ("4+", 4, 10**6)]
    out = []
    for name, lo, hi in buckets:
        sub = [r for r in rows if lo <= int(r["open_same_dir"] or 0) <= hi]
        if not sub:
            continue
        ok = [r for r in sub if (r["decision"] or "") in ("LONG", "SHORT")]
        res = [r for r in sub if r["resolved"]]
        tp1 = sum(1 for r in res if r["reached_tp1"])
        out.append({
            "bucket": name,
            "n": len(sub),
            "approved": len(ok),
            "approve_pct": len(ok) / len(sub) * 100,
            "resolved": len(res),
            "tp1_pct": (tp1 / len(res) * 100) if res else 0.0,
        })
    return out


def mark_setup_sent(setup_log_id: int) -> None:
    """Mark a setup as actually sent to the channel."""
    if not setup_log_id:
        return
    with _conn() as c:
        c.execute("UPDATE setup_log SET sent=1 WHERE id=?", (setup_log_id,))


def get_unresolved_setups(max_age_sec: float, limit: int = 80) -> list:
    """Setups whose shadow outcome is not yet known.

    resolved=0 with a usable bracket (sl present), old enough to have at least
    one forward candle, and not older than max_age_sec (past that the window has
    expired and a final pass will mark them EXPIRED). Oldest first.

    Excludes signal_id IS NOT NULL: those are backed by a real position and are
    resolved from its actual result by resolve_sent_setups_from_signals()
    instead — running the shadow simulation on them too would give a sent
    setup two independent, sometimes-contradicting outcomes (found 2026-07-31).

    Excludes sent=1 as well (2026-08-03): linking a setup to its signal is
    best-effort, so a send whose link failed sits at sent=1 with signal_id
    NULL and slipped straight back into the shadow path — the same double
    resolution, just through a narrower hole. A real position's outcome comes
    from the position or not at all; backfill_setup_signal_links() repairs the
    link later and resolve_sent_setups_from_signals() then resolves it.
    """
    now = time_mod.time()
    with _conn() as c:
        rows = c.execute(
            """SELECT * FROM setup_log
               WHERE resolved=0 AND sl IS NOT NULL AND signal_id IS NULL
                 AND COALESCE(sent,0)=0
                 AND ts <= ? AND ts >= ?
               ORDER BY ts ASC LIMIT ?""",
            (now - 900, now - max_age_sec, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def get_unresolved_venue_setups(limit: int = 200) -> list:
    """Blocked venue candidates whose exact paper outcome is still unknown.

    Only rows written after the execution-contract migration qualify. Older
    capped rows lack enough information for an honest replay and are left
    unresolved instead of being guessed with today's strategy settings.
    """
    with _conn() as c:
        rows = c.execute(
            """SELECT * FROM setup_log
               WHERE resolved=0 AND sl IS NOT NULL AND signal_id IS NULL
                 AND COALESCE(sent,0)=0
                 AND block_reason IS NOT NULL
                 AND strategy_bar_seconds IS NOT NULL
                 AND strategy_entry_bar_ts IS NOT NULL
                 AND strategy_max_bars IS NOT NULL
               ORDER BY ts ASC LIMIT ?""",
            (int(limit),),
        ).fetchall()
        return [dict(row) for row in rows]


def mark_setup_resolved(setup_id: int, outcome: str,
                        reached_tp1: int, reached_tp2: int,
                        net_r: float = None) -> None:
    """Record the outcome of a tracked setup (shadow-simulated, or copied from
    a real signal — see resolve_sent_setups_from_signals). net_r is optional:
    the shadow tracker's simplified model doesn't compute one, real signals do.
    """
    with _conn() as c:
        c.execute(
            """UPDATE setup_log
               SET outcome=?, reached_tp1=?, reached_tp2=?, resolved=1, resolved_ts=?,
                   net_r=COALESCE(?, net_r)
               WHERE id=?""",
            (outcome, int(reached_tp1), int(reached_tp2), time_mod.time(), net_r, setup_id),
        )


def link_setup_to_signal(setup_log_id: int, signal_id: int) -> None:
    """Mark a setup_log row as backed by a real position (signals.id).

    From here its outcome comes from the real position via
    resolve_sent_setups_from_signals() — get_unresolved_setups() excludes
    linked rows so the shadow tracker's independent simulation never runs on
    (and never contradicts) a setup that has a real, authoritative result.

    Deliberately does NOT touch `resolved`: resolve_sent_setups_from_signals()
    re-checks every linked row against its signal and corrects any that
    disagree, so a stale row never has to be un-resolved first. Un-resolving
    would make it vanish from get_setup_accuracy until the next tick succeeds —
    and if that tick ever failed, permanently (hit in production 2026-07-31,
    the sent bucket read 0).
    """
    if not setup_log_id or not signal_id:
        return
    with _conn() as c:
        c.execute("UPDATE setup_log SET signal_id=? WHERE id=?", (signal_id, setup_log_id))


def _book_observation_time(observed_at):
    """Keep the local receipt time, even when persistence happens after a fill."""
    now = time_mod.time()
    if observed_at is None:
        return now
    if isinstance(observed_at, bool):
        return None
    try:
        stamp = float(observed_at)
    except (TypeError, ValueError, OverflowError):
        return None
    return stamp if math.isfinite(stamp) and 0 < stamp <= now + 1 else None


def record_signal_execution_book(signal_id: int, *, spread_bps: float,
                                 depth_usd: float, imbalance: float,
                                 observed_at: float | None = None) -> bool:
    """Attach the first real pre-entry X-Perp book to its published setup.

    The setup is linked before autotrading starts. Replace a background
    decision snapshot, then keep the first real execution snapshot when several
    users mirror the same signal.
    """
    captured = _book_observation_time(observed_at)
    values = (float(spread_bps), float(depth_usd), float(imbalance))
    if (captured is None or not signal_id or any(not math.isfinite(value) for value in values)
            or values[0] < 0 or values[1] <= 0
            or not -1.0 <= values[2] <= 1.0):
        return False
    with _conn() as c:
        cur = c.execute("""
            UPDATE setup_log
               SET book_spread_bps=?, book_depth_usd=?, book_imbalance=?,
                   book_sample_kind='live_execution', book_observed_ts=?
             WHERE signal_id=?
               AND COALESCE(book_sample_kind, '') != 'live_execution'
        """, (*values, captured, int(signal_id)))
        return bool(cur.rowcount)


def record_setup_decision_book(setup_id: int, *, spread_bps: float,
                               depth_usd: float, imbalance: float,
                               observed_at: float | None = None) -> bool:
    """Attach a public decision-time book unless a live fill already won.

    A live execution snapshot has priority regardless of thread timing. Keeping
    the sample kind makes the two observation contracts explicit in research.
    """
    captured = _book_observation_time(observed_at)
    values = (float(spread_bps), float(depth_usd), float(imbalance))
    if (captured is None or not setup_id or any(not math.isfinite(value) for value in values)
            or values[0] < 0 or values[1] <= 0
            or not -1.0 <= values[2] <= 1.0):
        return False
    with _conn() as c:
        cur = c.execute("""
            UPDATE setup_log
               SET book_spread_bps=?, book_depth_usd=?, book_imbalance=?,
                   book_sample_kind='decision_snapshot', book_observed_ts=?
             WHERE id=?
               AND COALESCE(book_sample_kind, '') != 'live_execution'
               AND book_spread_bps IS NULL
               AND book_depth_usd IS NULL
               AND book_imbalance IS NULL
        """, (*values, captured, int(setup_id)))
        return bool(cur.rowcount)


def record_breakout_publication_quote(setup_id: int, *, bid: float, ask: float,
                                     observed_at: float) -> None:
    """Keep the original publication quote separate from later fill snapshots."""
    at = _book_observation_time(observed_at)
    if at is None or not all(math.isfinite(p) for p in (bid, ask)) or not 0 < bid < ask:
        return
    with _conn() as c:
        c.execute("""
            UPDATE setup_log SET decision_context_json = json_set(
                decision_context_json,
                '$.decision_evidence.breakout_quote_bid', ?,
                '$.decision_evidence.breakout_quote_ask', ?,
                '$.decision_evidence.breakout_quote_at', ?)
             WHERE id = ? AND source = 'venue_shadow_profit_first_2r'
               AND CASE WHEN json_valid(decision_context_json) THEN
                   json_extract(decision_context_json, '$.decision_evidence.family') = 'breakout'
                   AND json_type(decision_context_json, '$.decision_evidence.breakout_quote_at') IS NULL
                   ELSE 0 END
        """, (bid, ask, at, setup_id))


def breakout_publication_outcomes(since_ts: float) -> dict:
    """Compare realized signal-model outcomes at the unchanged breakout boundary."""
    with _conn() as c:
        rows = c.execute("""
            SELECT s.id AS signal_id, s.direction, s.status, s.closed_at, s.realized_r,
                   q.decision_context_json
              FROM signals AS s JOIN setup_log AS q ON q.signal_id = s.id
             WHERE q.source = 'venue_shadow_profit_first_2r' AND s.opened_at >= ?
               AND q.decision_context_json IS NOT NULL
             ORDER BY s.id, q.id
        """, (since_ts,)).fetchall()
    groups = {name: dict(observed=0, closed=0, stops=0, gross_r=0.)
              for name in ("outside", "across_boundary", "back_inside")}
    seen = set()
    for row in rows:
        if row["signal_id"] in seen:
            continue
        try:
            context = json.loads(row["decision_context_json"])["decision_evidence"]
            side = row["direction"]
            if context["family"] != "breakout" or side not in ("LONG", "SHORT"):
                continue
            edge, bid, ask = (float(context[k]) for k in (
                "breakout_level", "breakout_quote_bid", "breakout_quote_ask"))
            if not all(math.isfinite(p) for p in (edge, bid, ask)) or edge <= 0 or not 0 < bid < ask:
                continue
        except (ValueError, KeyError, TypeError, OverflowError):
            continue
        seen.add(row["signal_id"])
        if side == "LONG":
            inside, outside = ask <= edge, bid > edge
        else:
            inside, outside = bid >= edge, ask < edge
        group = "back_inside" if inside else "outside" if outside else "across_boundary"
        g = groups[group]
        g["observed"] += 1
        net = row["realized_r"]
        if row["closed_at"] is not None and isinstance(net, (int, float)) and math.isfinite(net):
            g["closed"] += 1
            g["stops"] += row["status"] == "SL_HIT"
            g["gross_r"] += net
    return groups


def get_book_factor_stats(since_ts: float = 0.0) -> dict:
    """Summarize causal order-book coverage and resolved outcome buckets."""
    with _conn() as c:
        total = c.execute("""
            SELECT COUNT(*) FROM setup_log
             WHERE ts >= ? AND COALESCE(source, '') != 'backtest'
        """, (float(since_ts),)).fetchone()[0]
        rows = [dict(row) for row in c.execute("""
            SELECT direction, resolved, net_r, book_spread_bps,
                   book_depth_usd, book_imbalance, book_sample_kind
              FROM setup_log
             WHERE ts >= ? AND COALESCE(source, '') != 'backtest'
               AND book_spread_bps IS NOT NULL
               AND book_depth_usd IS NOT NULL
               AND book_imbalance IS NOT NULL
        """, (float(since_ts),)).fetchall()]

    def median(values: list[float]) -> float | None:
        values = sorted(values)
        if not values:
            return None
        middle = len(values) // 2
        return (values[middle] if len(values) % 2
                else (values[middle - 1] + values[middle]) / 2)

    def summarize(group: list[dict]) -> dict:
        directional = [
            float(row["book_imbalance"])
            * (1.0 if str(row.get("direction")) == "LONG" else -1.0)
            for row in group
        ]
        returns = [float(row["net_r"]) for row in group
                   if row.get("net_r") is not None]
        return {
            "n": len(group),
            "median_spread_bps": median([
                float(row["book_spread_bps"]) for row in group]),
            "median_depth_usd": median([
                float(row["book_depth_usd"]) for row in group]),
            "median_directional_imbalance": median(directional),
            "mean_net_r": (sum(returns) / len(returns) if returns else None),
        }

    resolved = [row for row in rows
                if int(row.get("resolved") or 0) == 1
                and row.get("net_r") is not None]
    kinds = {}
    for row in rows:
        kind = str(row.get("book_sample_kind") or "unlabeled")
        kinds[kind] = int(kinds.get(kind, 0)) + 1
    return {
        "total": int(total), "sampled": len(rows), "kinds": kinds,
        "resolved": summarize(resolved),
        "positive": summarize([row for row in resolved
                               if float(row["net_r"]) > 0]),
        "negative": summarize([row for row in resolved
                               if float(row["net_r"]) < 0]),
        "flat": summarize([row for row in resolved
                           if float(row["net_r"]) == 0]),
    }


# Real signal status -> (outcome, reached_tp1, reached_tp2). Mirrors the
# shadow tracker's own SL/TP1/TP2/EXPIRED vocabulary (see
# _simulate_setup_outcome in main.py) so get_setup_accuracy's counting logic
# doesn't need to know the difference between a real and a shadow-derived row.
_SIGNAL_STATUS_TO_OUTCOME = {
    "SL_HIT":      ("SL", 0, 0),
    "TP2_HIT":     ("TP2", 1, 1),
    "TP1_TRAIL":   ("TP1", 1, 0),   # ran past TP1, trailed exit short of TP2
    "BREAKEVEN":   ("TP1", 1, 0),   # reached TP1, runner gave back to flat
    "TP1_EXPIRED": ("TP1", 1, 0),   # reached TP1, window expired before TP2
    "TP1_STOP":    ("TP1", 1, 0),   # banked TP1, remainder hit original stop
    "EXPIRED":     ("EXPIRED", 0, 0),
}


def backfill_setup_signal_links(window_sec: float = 300) -> int:
    """One-shot, idempotent: link any already-sent setup_log row that predates
    signal_id (2026-07-31 fix) to its real signals row, matched by symbol +
    direction + opened_at within window_sec of the setup's ts.

    Self-limiting by construction (only rows with sent=1 AND signal_id IS NULL
    ever match — every setup sent after this fix gets linked at publish time),
    so it's cheap to run on every boot with no version-flag gating needed.
    Only sets signal_id; correcting a stale outcome is
    resolve_sent_setups_from_signals()'s job and needs no un-resolving.
    """
    n = 0
    with _conn() as c:
        rows = c.execute(
            "SELECT id, symbol, direction, ts FROM setup_log "
            "WHERE sent=1 AND signal_id IS NULL"
        ).fetchall()
        for r in rows:
            sig = c.execute(
                """SELECT id FROM signals
                   WHERE symbol=? AND direction=?
                     AND opened_at BETWEEN ? AND ?
                   ORDER BY ABS(opened_at - ?) ASC LIMIT 1""",
                (r["symbol"], r["direction"],
                 r["ts"] - window_sec, r["ts"] + window_sec, r["ts"]),
            ).fetchone()
            if sig:
                c.execute("UPDATE setup_log SET signal_id=? WHERE id=?", (sig["id"], r["id"]))
                n += 1
    return n


def resolve_sent_setups_from_signals(limit: int = 80) -> int:
    """Copy the REAL outcome onto setup_log rows linked to a closed signal.

    This is the authoritative counterpart to the shadow tracker: any setup_log
    row with signal_id set has a real position, so its outcome must come from
    that position's actual close, not an independent re-simulation. Returns
    the number of rows resolved.
    """
    n = 0
    with _conn() as c:
        # Every linked row whose signal is FINAL — not just resolved=0 ones.
        # A row already resolved with a wrong (shadow-simulated) outcome must
        # be corrected too, and doing it this way means nothing ever has to be
        # un-resolved first: rows are never made invisible to
        # get_setup_accuracy while waiting to be fixed.
        rows = c.execute(
            """SELECT sl.id AS setup_id, sl.resolved, sl.outcome AS cur_outcome,
                      s.status, s.realized_r
               FROM setup_log sl JOIN signals s ON s.id = sl.signal_id
               WHERE sl.signal_id IS NOT NULL
               ORDER BY sl.ts DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        # Write on THIS connection, not via mark_setup_resolved(): that opens a
        # SECOND connection to the same SQLite file while this one still holds
        # the read transaction from the SELECT above, which can raise "database
        # is locked". The caller swallows exceptions, so the failure would be
        # silent. Found 2026-07-31 in production.
        now = time_mod.time()
        for r in rows:
            mapped = _SIGNAL_STATUS_TO_OUTCOME.get(r["status"])
            if mapped is None:
                continue  # still OPEN/TP1_PARTIAL — not final yet
            outcome, r1, r2 = mapped
            if r["resolved"] and r["cur_outcome"] == outcome:
                continue  # already correct, nothing to do
            c.execute(
                """UPDATE setup_log
                   SET outcome=?, reached_tp1=?, reached_tp2=?, resolved=1,
                       resolved_ts=?, net_r=COALESCE(?, net_r)
                   WHERE id=?""",
                (outcome, int(r1), int(r2), now, r["realized_r"], r["setup_id"]),
            )
            n += 1
    return n


def get_setup_accuracy(since_ts: float) -> dict:
    """Aggregate resolved-setup outcomes since since_ts, split by sent vs rejected.

    Returns counts and rates so the admin can see whether Claude's gate (the
    rejected bucket) actually has a worse outcome than what it let through.

    For the REJECTED bucket also computes a MIRROR estimate (shadow experiment,
    2026-07-22): what if we'd taken the OPPOSITE direction on each rejected setup
    with the levels swapped (original SL becomes the mirror's TP1, original TP1
    becomes the mirror's stop)? This is a near-clean inverse computable from the
    already-resolved outcome, no new simulation needed:
      - original hit SL (price ran 1R against it) → mirror reaches its TP1 (+1R)
      - original reached TP1 (price ran +0.7R for it) → mirror hits its stop (-0.7R)
      - original EXPIRED (no decisive move) → mirror also flat (~0)
    Mirror is +EV only when the rejected SL-rate clears ~41% (0.7/1.7); watch it
    populate on live data before trusting it (small samples, first-order R est,
    ignores mirror trailing upside + live fees/slippage on a tight 0.7R stop).
    """
    out = {"sent": {}, "rejected": {}}
    with _conn() as c:
        for sent_val, key in ((1, "sent"), (0, "rejected")):
            rows = c.execute(
                # block_reason filter: a setup Claude APPROVED but a cap
                # withheld also sits at sent=0. Counting it as a rejection
                # understates Claude's accuracy and, worse, feeds the mirror
                # experiment setups Claude actually liked. Judged separately
                # by get_cap_impact_stats().
                # Split on the VERDICT, not on sent/block_reason. The old query
                # took sent=0 + empty block_reason as "Claude rejected it", but a
                # setup he APPROVED is re-logged on every scan while it waits for
                # price to come back to the zone, and only one of those copies is
                # ever sent. The rest sit at sent=0 with nothing to tag them, so
                # they landed in the rejected bucket: measured 2026-09-01 on live
                # data, 5 such rows at 80% TP1 dragged the rejected bucket from
                # 53.8% to 61.1% and turned Claude's gap from positive to -2pp.
                # That number decides whether the gate stays on, so it has to
                # mean what its label says.
                """SELECT outcome, reached_tp1, reached_tp2 FROM setup_log
                   WHERE resolved=1 AND COALESCE(outcome,'') != 'NO_FILL' AND ts >= ?
                     AND COALESCE(source,'live')='live'
                     AND (CASE WHEN UPPER(COALESCE(decision,'')) IN ('LONG','SHORT')
                               THEN 1 ELSE 0 END) = ?
                     AND (? = 0 OR sent = 1)""",
                (since_ts, sent_val, sent_val),
            ).fetchall()
            n = len(rows)
            tp1 = sum(1 for r in rows if r["reached_tp1"])
            tp2 = sum(1 for r in rows if r["reached_tp2"])
            sl  = sum(1 for r in rows if r["outcome"] == "SL")
            exp = sum(1 for r in rows if r["outcome"] == "EXPIRED")
            out[key] = {
                "n": n, "reached_tp1": tp1, "reached_tp2": tp2, "sl": sl, "expired": exp,
                "tp1_pct": (tp1 / n * 100) if n else 0.0,
                "sl_pct":  (sl / n * 100) if n else 0.0,
            }
            if key == "rejected":
                # Mirror: original SL → win, original reached-TP1 → loss, each
                # valued at what that event is really worth on this exit profile
                # (see _SHADOW_R_* above) rather than at the old 1R / 0.6R pair.
                m_win, m_loss = sl, tp1
                m_dec = m_win + m_loss
                m_r = m_win * _SHADOW_R_STOP - m_loss * _SHADOW_R_TP1
                out[key].update({
                    "mirror_wins":   m_win,
                    "mirror_losses": m_loss,
                    "mirror_wr":     (m_win / m_dec * 100) if m_dec else 0.0,
                    "mirror_r":      round(m_r, 2),
                    "mirror_r_avg":  round(m_r / m_dec, 3) if m_dec else 0.0,
                })
    return out


# NO_FILL (2026-08-25) means the shadow tracker never saw price reach the entry
# — the setup was never a trade, so it is neither a win nor a loss and every
# reader below excludes it. Counting it as "did not reach TP1" would swap one
# bias for another. See _simulate_setup_outcome in main.py for why the fill
# requirement exists at all.
def get_variant_rows(since_ts: float) -> list:
    """Resolved setups carrying variant tags, for the filter A/B report.

    Unlike every other analytic here this reads BOTH source='live' and
    source='shadow': the shadow rows are the whole point of the looser arms
    (D/F/I), and compute_variants() already keeps them out of the arms that
    don't relax the gate they soft-failed.
    """
    with _conn() as c:
        rows = c.execute(
            """SELECT ts, symbol, direction, mtf_score, decision, confidence,
                      risk_score, sent, outcome, reached_tp1, reached_tp2,
                      trend, session, entry_source, variants, source
               FROM setup_log
               WHERE resolved=1 AND COALESCE(outcome,'') != 'NO_FILL' AND ts >= ?
                 AND COALESCE(source,'live') IN ('live','shadow')
                 AND variants IS NOT NULL AND variants != ''
               ORDER BY ts ASC""",
            (since_ts,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_similar_resolved_setups(symbol: str, direction: str, mtf_score,
                                session: str = "", lookback_days: int = 30,
                                limit: int = 40, bt_limit: int = 60) -> list:
    """Resolved past setups similar to the one being judged, for AI self-feedback.

    Two tiers:
      live     — Claude-judged production setups from the last lookback_days
                 (recency matters: they reflect the current market regime);
      backtest — seeded historical outcomes (2024+) with NO time window: they
                 are priors ("how did entries like this behave historically"),
                 age is the point, not a defect.

    Coarse similarity (kept deliberately broad to avoid overfitting to noise):
    same direction, and either the same symbol OR a nearby mtf_score band.
    Newest first within each tier; каждый row carries `source` so the prompt
    builder can label live vs backtest separately.

    block_reason is excluded (fix 2026-07-31): _self_feedback splits these rows
    into "sent" vs "rejected" by the `sent` flag, but a setup Claude APPROVED
    and a cap/send-failure withheld also sits at sent=0 — so Claude was being
    shown his own approvals as if he had rejected them, and learning from a
    distorted record of his own judgement. Same filter get_setup_accuracy got
    earlier the same day; this call site was missed, and it is the one that
    actually feeds the prompt.

    The live tier is additionally floored at LIVE_HIST_EPOCH_TS (2026-07-31):
    rows older than that were produced by a materially different bot and their
    outcomes are not evidence about the current one. See config.py for the
    measurement that forced this.
    """
    since = max(time_mod.time() - lookback_days * 86400, LIVE_HIST_EPOCH_TS or 0.0)
    try:
        score = int(mtf_score or 0)
    except (TypeError, ValueError):
        score = 0
    with _conn() as c:
        live = c.execute(
            """SELECT symbol, direction, mtf_score, session, entry_source,
                      decision, sent, outcome, reached_tp1, reached_tp2, ts, trend,
                      entry_price, tp1, tp2, sl, net_r,
                      COALESCE(source,'live') AS source
               FROM setup_log
               WHERE resolved=1 AND COALESCE(outcome,'') != 'NO_FILL' AND ts >= ? AND direction=?
                 AND COALESCE(source,'live')='live'
                 AND COALESCE(block_reason,'')=''
                 AND (symbol=? OR ABS(COALESCE(mtf_score,0) - ?) <= 2)
               ORDER BY ts DESC LIMIT ?""",
            (since, direction, symbol, score, limit),
        ).fetchall()
        bt = c.execute(
            """SELECT symbol, direction, mtf_score, session, entry_source,
                      decision, sent, outcome, reached_tp1, reached_tp2, ts, trend,
                      entry_price, tp1, tp2, sl, net_r,
                      source
               FROM setup_log
               WHERE resolved=1 AND COALESCE(outcome,'') != 'NO_FILL' AND direction=? AND source='backtest'
                 AND (symbol=? OR ABS(COALESCE(mtf_score,0) - ?) <= 1)
               ORDER BY ts DESC LIMIT ?""",
            (direction, symbol, score, bt_limit),
        ).fetchall()
        return [dict(r) for r in live] + [dict(r) for r in bt]


def delete_backtest_seed_rows() -> int:
    """Wipe all source='backtest' setup_log rows so a corrected batch can be
    re-seeded without stale priors sitting alongside it. Returns rows deleted.

    Needed 2026-07-31: the original 31,829 priors were generated under the
    BACKTEST_TP_WINDOW bug (12h instead of 48h), on Bybit data, with
    btc_change_pct=0.0 and the pre-0.7 TP geometry. Their fingerprint is
    unmistakable — 6,591 rows (21%) marked EXPIRED, an artifact of the
    too-short clock — and they showed a 60.0% win rate against the corrected
    backtest's 82.5%. Because they outnumber live history by ~1000:1 they
    dominated everything Claude read about its own edge.
    """
    with _conn() as c:
        cur = c.execute("DELETE FROM setup_log WHERE source='backtest'")
        return cur.rowcount


def seed_backtest_outcomes(rows: list) -> int:
    """Bulk-insert historical backtest trades as resolved setup_log rows
    (source='backtest'). These are Claude memory PRIORS — every stats consumer
    filters them out; only get_similar_resolved_setups reads them back.
    Returns inserted count. Caller gates one-shot execution via bot_state.
    """
    ins = 0
    with _conn() as c:
        for r in rows:
            try:
                outcome = str(r.get("outcome") or "")
                # TRAIL = post-TP1 trailed runner exit → TP1-class win for memory
                out_norm = "TP1" if outcome == "TRAIL" else outcome
                reached_tp1 = 1 if outcome in ("TP1", "TP2", "TRAIL") else 0
                reached_tp2 = 1 if outcome == "TP2" else 0
                ts = float(r.get("entry_time") or 0)
                if ts <= 0 or not r.get("symbol") or not r.get("direction"):
                    continue
                # Real realised R (net of costs, incl. trailed runner). Prefer
                # net_r; fall back to gross_r if a batch lacks the net column.
                try:
                    net_r = float(r.get("net_r"))
                except (TypeError, ValueError):
                    try:
                        net_r = float(r.get("gross_r"))
                    except (TypeError, ValueError):
                        net_r = None
                c.execute("""
                    INSERT INTO setup_log
                        (ts, symbol, direction, entry_price, tp1, tp2, sl,
                         mtf_score, decision, confidence, risk_score, reason, sent,
                         session, entry_source, trend,
                         outcome, reached_tp1, reached_tp2, resolved, resolved_ts,
                         source, net_r)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'BACKTEST', NULL, '', 1,
                            ?, ?, ?, ?, ?, ?, 1, ?, 'backtest', ?)
                """, (
                    ts,
                    str(r["symbol"]),
                    str(r["direction"]),
                    float(r.get("entry") or 0) or None,
                    float(r.get("tp1") or 0) or None,
                    float(r.get("tp2") or 0) or None,
                    float(r.get("sl") or 0) or None,
                    int(float(r.get("mtf_score") or 0)) or None,
                    str(r["direction"]),          # decision = filter's side
                    str(r.get("session") or ""),
                    str(r.get("entry_source") or ""),
                    str(r.get("swing_trend") or ""),
                    out_norm,
                    reached_tp1,
                    reached_tp2,
                    float(r.get("exit_time") or 0) or None,
                    net_r,
                ))
                ins += 1
            except Exception:
                continue
    return ins


def get_today_sl_streak(day_start_ts: float, *, live_only: bool = False) -> int:
    """Consecutive SL_HIT streak among signals closed since day_start_ts,
    counted from the most recent close backwards. Any non-SL close breaks it.
    Powers the daily kill-switch."""
    with _conn() as c:
        rows = c.execute(
            "SELECT status FROM signals WHERE closed_at IS NOT NULL AND closed_at >= ? "
            "AND (? = 0 OR autotrade_eligible = 1) ORDER BY closed_at DESC, id DESC",
            (day_start_ts, live_only),
        ).fetchall()
    n = 0
    for r in rows:
        if r["status"] == "SL_HIT":
            n += 1
        else:
            break
    return n


def get_calibration_rows(since_ts: float, limit: int = 800) -> list:
    """Resolved live Claude-evaluated setups for the SCORECARD block: does his
    risk_score / confidence scale actually separate outcomes. Backtest priors
    excluded (they carry no Claude verdict).

    Floored at LIVE_HIST_EPOCH_TS like the other live-history reads: the 60-day
    window otherwise reaches into the pre-parity-fix bot, mixing outcomes
    produced by software that no longer exists into the calibration of scales
    he is being asked to apply today."""
    since_ts = max(float(since_ts), LIVE_HIST_EPOCH_TS or 0.0)
    with _conn() as c:
        rows = c.execute(
            """SELECT decision, confidence, risk_score, outcome, reached_tp1,
                      entry_price, tp1, tp2, sl, net_r
               FROM setup_log
               WHERE resolved=1 AND COALESCE(outcome,'') != 'NO_FILL' AND ts >= ? AND COALESCE(source,'live')='live'
                 AND risk_score IS NOT NULL
               ORDER BY ts DESC LIMIT ?""",
            (since_ts, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def backfill_backtest_net_r(rows: list) -> int:
    """One-shot: fill net_r on already-seeded backtest rows (seeded before the
    net_r column existed). Matches on (symbol, direction, ts=entry_time).
    Returns updated count. Caller gates via bot_state so it runs once."""
    upd = 0
    with _conn() as c:
        for r in rows:
            try:
                ts = float(r.get("entry_time") or 0)
                if ts <= 0 or not r.get("symbol") or not r.get("direction"):
                    continue
                try:
                    net_r = float(r.get("net_r"))
                except (TypeError, ValueError):
                    try:
                        net_r = float(r.get("gross_r"))
                    except (TypeError, ValueError):
                        continue
                cur = c.execute(
                    """UPDATE setup_log SET net_r = ?
                       WHERE source='backtest' AND net_r IS NULL
                         AND symbol=? AND direction=? AND ts=?""",
                    (net_r, str(r["symbol"]), str(r["direction"]), ts),
                )
                upd += cur.rowcount
            except Exception:
                continue
    return upd


def get_weekly_stats() -> dict:
    """Aggregate trade + AI accuracy stats for the past 7 days.

    Clamped at LIVE_HIST_EPOCH_TS like every other rolling window: the digest
    is a verdict on the CURRENT bot, and a week that reaches across 31.07 is a
    weighted average of two different ones."""
    from collections import defaultdict
    since = max(time_mod.time() - 7 * 86400, LIVE_HIST_EPOCH_TS or 0.0)
    with _conn() as c:
        sig_rows = c.execute(
            # trend has never been a column on signals — it is migrated onto
        # setup_log. This query therefore raised "no such column" on every
        # call, and run_weekly_digest swallows the exception, so the weekly
        # digest simply never arrived. trend_1h is the HTF trend that IS
        # recorded here; alias it so the breakdown below reads unchanged.
        "SELECT symbol, direction, status, realized_r, size_mult, "
            "trend_1h AS trend FROM signals "
            "WHERE opened_at >= ? AND status IN ({})".format(
                ",".join("?" * len(FINAL_STATUSES))
            ),
            [since, *FINAL_STATUSES],
        ).fetchall()
        # block_reason excluded for the same reason as get_setup_accuracy and
        # get_similar_resolved_setups: a setup Claude APPROVED but a cap or a
        # send failure withheld also sits at sent=0, so counting it as a
        # rejection distorts the weekly AI-accuracy split.
        setup_rows = c.execute(
            "SELECT sent, resolved, reached_tp1, trend FROM setup_log "
            "WHERE ts >= ? AND resolved = 1 AND COALESCE(source,'live')='live' "
            "AND COALESCE(block_reason,'')=''",
            (since,),
        ).fetchall()

    trades = [dict(r) for r in sig_rows]
    n_total = len(trades)
    n_tp2   = sum(1 for t in trades if t["status"] == "TP2_HIT")
    n_sl    = sum(1 for t in trades if t["status"] == "SL_HIT")
    n_exp   = sum(1 for t in trades if t["status"] in ("EXPIRED", "TP1_EXPIRED"))
    n_win   = sum(1 for t in trades if _row_unit_r(t) > 0)
    n_loss  = sum(1 for t in trades if _row_unit_r(t) < 0)
    wr      = round(n_win / n_total * 100, 1) if n_total else 0.0
    # Was a hand-rolled copy of "stored R, else fall back to the status" — the
    # same selection _row_r makes, written out again. It drifted the moment
    # _row_r started scaling by the size the trade actually ran at, leaving the
    # weekly digest reporting unit R while every other view reported the
    # account's R. Delegate instead of re-deriving.
    total_r = round(sum(_row_r(t) for t in trades), 2)

    sym_w: dict = defaultdict(int)
    sym_sl: dict = defaultdict(int)
    for t in trades:
        s = t["symbol"]
        if _row_unit_r(t) > 0: sym_w[s] += 1
        elif _row_unit_r(t) < 0: sym_sl[s] += 1
    all_syms = set(sym_w) | set(sym_sl)
    top3 = sorted(all_syms, key=lambda s: sym_w.get(s, 0) - sym_sl.get(s, 0), reverse=True)[:3]
    top3_data = [(s, sym_w.get(s, 0), sym_sl.get(s, 0)) for s in top3]

    # Best/worst by what the trade did to the ACCOUNT, not per unit of risk —
    # a full-size 0.6R winner moved more money than a quarter-size 1.2R one.
    best  = max(trades, key=_row_r, default=None)
    worst = min(trades, key=_row_r, default=None)

    trend_w: dict = defaultdict(int)
    trend_sl: dict = defaultdict(int)
    trend_n: dict = defaultdict(int)
    for t in trades:
        tr = (t.get("trend") or "").strip()
        if not tr:
            continue
        trend_n[tr] += 1
        if _row_unit_r(t) > 0: trend_w[tr] += 1
        elif _row_unit_r(t) < 0: trend_sl[tr] += 1
    trend_wr = {
        tr: round(trend_w[tr] / trend_n[tr] * 100, 0)
        for tr in trend_n if trend_n[tr] >= 3
    }

    setups = [dict(r) for r in setup_rows]
    sent_s = [s for s in setups if s["sent"] == 1]
    rej_s  = [s for s in setups if s["sent"] == 0]
    sent_tp1 = sum(1 for s in sent_s if s["reached_tp1"])
    rej_tp1  = sum(1 for s in rej_s  if s["reached_tp1"])

    return {
        "n_total":        n_total,
        "n_win":          n_win,
        "n_loss":         n_loss,
        "n_flat":         n_total - n_win - n_loss,
        "n_tp2":          n_tp2,
        "n_sl":           n_sl,
        "n_exp":          n_exp,
        "wr":             wr,
        "total_r":        total_r,
        "top3":           top3_data,
        # Reported at the same weight they were SELECTED at. This was a
        # third hand-written copy of "stored R else fall back", and its
        # `or` also swallowed a legitimate realized_r of exactly 0.0.
        "best_trade":     {"symbol": best["symbol"],  "r": _row_r(best)}  if best  else None,
        "worst_trade":    {"symbol": worst["symbol"], "r": _row_r(worst)} if worst else None,
        "n_sent":         len(sent_s),
        "n_rejected":     len(rej_s),
        "sent_tp1_rate":  round(sent_tp1 / len(sent_s) * 100, 1) if sent_s else 0.0,
        "rej_tp1_rate":   round(rej_tp1  / len(rej_s)  * 100, 1) if rej_s  else 0.0,
        "trend_wr":       trend_wr,
    }


def get_all_setups_since(since_ts: float) -> list:
    """Every logged setup since a cutoff, raw — for the full-report CSV dump."""
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM setup_log WHERE ts >= ? ORDER BY ts ASC", (since_ts,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_signals_since(since_ts: float) -> list:
    """Every published signal since a cutoff, raw — for the full-report CSV dump."""
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM signals WHERE opened_at >= ? ORDER BY opened_at ASC",
            (since_ts,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_setups_by_date(date_str: str) -> list:
    """Return all setups for a given date. Accepts DD.MM, DD.MM.YYYY, YYYY-MM-DD.
    Timestamps stored as UTC, displayed in caller's chosen tz."""
    from datetime import datetime, timezone as _tz
    date_str = date_str.strip()
    dt = None
    for fmt in ("%d.%m.%Y", "%d.%m", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(date_str, fmt)
            if fmt == "%d.%m":
                parsed = parsed.replace(year=datetime.now().year)
            dt = parsed.replace(tzinfo=_tz.utc)
            break
        except ValueError:
            continue
    if dt is None:
        return []
    start_ts = dt.timestamp()
    end_ts   = start_ts + 86400
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM setup_log WHERE ts >= ? AND ts < ? "
            "AND COALESCE(source,'live')='live' ORDER BY ts ASC",
            (start_ts, end_ts),
        ).fetchall()
    return [dict(r) for r in rows]


# ── Autotrading ────────────────────────────────────────────────────────────────

def at_add_allowed(user_id: int, added_by: int) -> None:
    """Admin puts a user on the autotrade allow-list (idempotent)."""
    with _conn() as c:
        c.execute("""
            INSERT INTO autotrade_users (user_id, allowed, added_by, added_at)
            VALUES (?, 1, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET allowed = 1
        """, (user_id, added_by, time_mod.time()))


def at_remove(user_id: int) -> bool:
    """Remove access and keys only when no tracked position needs them."""
    with _conn() as c:
        c.execute("BEGIN IMMEDIATE")
        pending = c.execute(
            "SELECT 1 FROM autotrade_positions WHERE user_id = ? "
            "AND status IN ('OPEN', 'ENTRY_PENDING') LIMIT 1", (user_id,)
        ).fetchone()
        if pending:
            return False
        c.execute("""
            UPDATE autotrade_users
            SET allowed = 0, active = 0,
                api_key_enc = NULL, api_secret_enc = NULL, passphrase_enc = NULL
            WHERE user_id = ?
        """, (user_id,))
    return True


def at_get(user_id: int) -> dict | None:
    with _conn() as c:
        row = c.execute(
            "SELECT * FROM autotrade_users WHERE user_id = ?", (user_id,)
        ).fetchone()
        return dict(row) if row else None


def at_entry_order_identities(user_id: int, *, include_tp1: bool = False, include_model: bool = False,
                              include_tp1_execution: bool = False) -> dict:
    """Return submitted client IDs and verified local family labels for this user."""
    with _conn() as c:
        rows = c.execute("""
            SELECT p.client_order_id, p.inst_id, p.direction, q.decision_context_json,
                   s.status, s.realized_r, s.entry_price, s.sl, s.closed_at,
                   p.tp1_sz, p.tp1_algo_id, p.exit_receipt_json,
                   CASE WHEN p.tp1_skipped_minimum = 1 AND COALESCE(p.tp1_algo_id, '') = ''
                         AND COALESCE(p.tp1_sz, 0) = 0 THEN s.tp1_hit_at END AS tp1_without_order_at
            FROM autotrade_positions p
            LEFT JOIN signals s ON s.id = p.signal_id AND s.direction = p.direction
            LEFT JOIN setup_log q ON q.signal_id = p.signal_id
                                 AND q.source = 'venue_shadow_profit_first_2r'
                                 AND q.direction = p.direction
            WHERE p.user_id = ? AND p.client_order_id IS NOT NULL AND p.client_order_id != ''
              AND p.entry_submit_started_at > 0
        """, (user_id,)).fetchall()
    orders = {}
    tp1_marks = {}
    model_outcomes = {}
    execution = {}
    now = time_mod.time()
    for row in rows:
        key = row["client_order_id"]
        _, _, families = orders.setdefault(key, (row["inst_id"], row["direction"], set()))
        family = _profit_first_family(_profit_first_evidence(row["decision_context_json"]))
        if family is not None:
            families.add(family)
        if include_tp1 or include_model or include_tp1_execution:
            tp1_marks.setdefault(key, set()).add(row["tp1_without_order_at"])
        if include_model or include_tp1_execution:
            net_r = _at_closed_signal_net_r(row, now)
            model_outcomes.setdefault(key, set()).add(net_r)
        if include_tp1_execution:
            execution.setdefault(key, set()).add((bool(row['tp1_algo_id']), row['tp1_sz'], row['exit_receipt_json']))
    result = {key: (inst, direction, next(iter(families)) if len(families) == 1 else None)
              for key, (inst, direction, families) in orders.items()}
    if include_tp1 or include_model or include_tp1_execution:
        result = {key: (*identity, next(iter(tp1_marks[key])) if len(tp1_marks[key]) == 1 else None)
                  for key, identity in result.items()}
    if include_model or include_tp1_execution:
        result = {key: (*identity, next(iter(model_outcomes[key])) if len(model_outcomes[key]) == 1 else None)
                  for key, identity in result.items()}
    if include_tp1_execution:
        result = {key: (*identity, next(iter(execution[key])) if len(execution[key]) == 1 else None)
                  for key, identity in result.items()}
    return result


def _at_closed_signal_net_r(row, now: float) -> float | None:
    """Use only measured model outcomes with a valid original bracket."""
    if row['status'] not in FINAL_STATUSES or row['realized_r'] is None:
        return None
    try:
        entry, stop, closed = float(row['entry_price']), float(row['sl']), float(row['closed_at'])
    except (TypeError, ValueError):
        return None
    direction = row['direction']
    if not (0 < closed <= now and (direction == 'LONG' and 0 < stop < entry
                                   or direction == 'SHORT' and 0 < entry < stop)):
        return None
    net_r = _row_net_r(row)
    return net_r if net_r is not None and math.isfinite(net_r) else None


def at_all_allowed() -> list:
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM autotrade_users WHERE allowed = 1 ORDER BY added_at"
        ).fetchall()
        return [dict(r) for r in rows]


def at_get_active_traders() -> list:
    """Users with finished onboarding — the ones real orders are opened for."""
    with _conn() as c:
        rows = c.execute("""
            SELECT * FROM autotrade_users
            WHERE allowed = 1 AND active = 1
              AND api_key_enc IS NOT NULL
        """).fetchall()
        return [dict(r) for r in rows]


def at_set_keys(user_id: int, api_key_enc: str, api_secret_enc: str,
                passphrase_enc: str, *, account_key: str | None = None) -> bool:
    with _conn() as c:
        c.execute("BEGIN IMMEDIATE")
        conflict = c.execute("""
            SELECT 1 FROM autotrade_positions
            WHERE user_id = ? AND status IN ('OPEN', 'ENTRY_PENDING')
              AND (account_key IS NULL OR ? IS NULL OR account_key <> ?)
            LIMIT 1
        """, (user_id, account_key, account_key)).fetchone()
        if conflict:
            return False
        c.execute("""
            UPDATE autotrade_users
            SET api_key_enc = ?, api_secret_enc = ?, passphrase_enc = ?
            WHERE user_id = ?
        """, (api_key_enc, api_secret_enc, passphrase_enc, user_id))
    return True


def at_set_mode(user_id: int, size_mode: str, size_value: float) -> None:
    if size_mode != "percent" or not 1 <= float(size_value) <= 10:
        raise ValueError("trade size must be a percentage from 1 to 10")
    with _conn() as c:
        c.execute("""
            UPDATE autotrade_users
            SET size_mode = ?, size_value = ?, mode_prompt_pending = 0
            WHERE user_id = ?
        """, (size_mode, size_value, user_id))


def at_set_active(user_id: int, active: bool) -> None:
    with _conn() as c:
        c.execute("""
            UPDATE autotrade_users
            SET active = ?, activated_at = COALESCE(activated_at, ?)
            WHERE user_id = ?
        """, (1 if active else 0, time_mod.time(), user_id))


def at_set_balance(user_id: int, balance: float) -> None:
    with _conn() as c:
        c.execute("UPDATE autotrade_users SET last_balance = ? WHERE user_id = ?",
                  (balance, user_id))


def at_set_tp1_close_pct(user_id: int, pct: float, *, minimum_close: bool = False) -> None:
    """% of the position to market-close when TP1 first hits (0-100).
    0 = keep the full position on trailing (current default strategy)."""
    with _conn() as c:
        c.execute("UPDATE autotrade_users SET tp1_close_pct = ?, tp1_minimum_close = ? WHERE user_id = ?",
                  (pct, int(minimum_close and pct > 0), user_id))


def at_log_position(signal_id: int, user_id: int, inst_id: str, direction: str,
                    sz: float, entry_px: float, margin_usd: float,
                    sl_algo_id: str, sl_px: float,
                    tp1_algo_id: str = None, tp1_sz: float = None) -> int:
    with _conn() as c:
        cur = c.execute("""
            INSERT INTO autotrade_positions
                (signal_id, user_id, inst_id, direction, sz, entry_px, margin_usd,
                 sl_algo_id, sl_px, tp1_algo_id, tp1_sz, status, opened_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
        """, (signal_id, user_id, inst_id, direction, sz, entry_px, margin_usd,
              sl_algo_id, sl_px, tp1_algo_id, tp1_sz, time_mod.time()))
        return cur.lastrowid


def at_create_entry_intent(signal_id: int, user_id: int, inst_id: str,
                           direction: str, sz: float, entry_px: float,
                           margin_usd: float, sl_px: float,
                           client_order_id: str, *, account_key: str | None = None,
                           slot_limit: int | None = None,
                           expected_api_key_enc: str | None = None) -> int:
    """Persist an idempotent intent before any real order reaches OKX."""
    with _conn() as c:
        if slot_limit is not None:
            c.execute("BEGIN IMMEDIATE")
            if expected_api_key_enc is not None:
                saved = c.execute(
                    "SELECT api_key_enc FROM autotrade_users "
                    "WHERE user_id = ? AND allowed = 1 AND active = 1",
                    (user_id,)).fetchone()
                if not saved or saved[0] != expected_api_key_enc:
                    return 0
            occupied, same_instrument = c.execute("""
                SELECT COUNT(*), MAX(inst_id = ?)
                FROM autotrade_positions
                WHERE status IN ('OPEN', 'ENTRY_PENDING')
                  AND (user_id = ? OR account_key = ?)
            """, (inst_id, user_id, account_key)).fetchone()
            if occupied >= slot_limit or same_instrument:
                return 0
        cur = c.execute("""
            INSERT OR IGNORE INTO autotrade_positions
                (signal_id, user_id, inst_id, direction, sz, entry_px,
                 margin_usd, sl_algo_id, sl_px, status, opened_at,
                 client_order_id, account_key, entry_submit_started_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, '', ?, 'ENTRY_PENDING', ?, ?, ?, 0)
        """, (signal_id, user_id, inst_id, direction, sz, entry_px,
              margin_usd, sl_px, time_mod.time(), client_order_id, account_key))
        return int(cur.lastrowid) if cur.rowcount == 1 else 0


def at_resize_unsent_entry(pos_id: int, sz: float, entry_px: float, margin_usd: float) -> bool:
    """Keep local intent sizing in sync with the last balance, before sharing it."""
    with _conn() as c:
        return c.execute(
            "UPDATE autotrade_positions SET sz = ?, entry_px = ?, margin_usd = ? "
            "WHERE id = ? AND status = 'ENTRY_PENDING' AND entry_submit_started_at = 0 "
            "AND shared_claim_id IS NULL",
            (sz, entry_px, margin_usd, pos_id),
        ).rowcount == 1


def at_mark_entry_submitting(
    pos_id: int, *, account_short_count: int | None = None,
    account_unknown_side_count: int | None = None,
    expected_signal_id: int | None = None,
    refreshed_entry: tuple[float, float] | None = None,
) -> bool:
    """Claim the reserved row before any request to place the order."""
    size, price = refreshed_entry if refreshed_entry is not None else (None, None)
    if refreshed_entry is not None and not all(math.isfinite(x) and x > 0 for x in (size, price)):
        return False
    with _conn() as c:
        return c.execute(
            "UPDATE autotrade_positions SET entry_submit_started_at = ?, "
            "entry_account_short_count = ?, entry_account_unknown_side_count = ?, "
            "sz = COALESCE(?, sz), entry_px = COALESCE(?, entry_px) "
            "WHERE id = ? AND status = 'ENTRY_PENDING' AND entry_submit_started_at = 0 "
            "AND (? IS NULL OR ? <= sz) "
            "AND (? IS NULL OR EXISTS (SELECT 1 FROM signals s "
            "WHERE s.id = autotrade_positions.signal_id AND s.id = ? "
            "AND s.status = 'OPEN' AND s.autotrade_eligible = 1))",
            (time_mod.time(), account_short_count, account_unknown_side_count, size, price, pos_id,
             size, size, expected_signal_id, expected_signal_id),
        ).rowcount == 1


def at_entry_fill_checks(now: float) -> list:
    """Return protected positions still missing their verified entry receipt."""
    with _conn() as c:
        rows = c.execute("""
            SELECT p.id, p.user_id, p.signal_id, p.inst_id, p.direction, p.client_order_id,
                   p.entry_submit_started_at, p.entry_last_fill_ms, s.opened_at AS published_at,
                   s.tp1_hit_at, s.closed_at AS signal_closed_at,
                   s.strategy_entry_bar_ts AS signal_entry_bar_s, s.entry_price AS plan_entry,
                   s.sl AS plan_sl, s.tp1 AS plan_tp1, s.tp2 AS plan_tp2
            FROM autotrade_positions p
            JOIN signals s ON s.id = p.signal_id
            JOIN autotrade_users u ON u.user_id = p.user_id AND u.allowed = 1
            WHERE p.status IN ('OPEN', 'CLOSED')
              AND (p.entry_last_fill_ms IS NULL OR p.entry_order_avg_px IS NULL)
              AND p.entry_submit_started_at >= ? AND p.client_order_id != ''
              AND p.sl_algo_id != '' AND (p.entry_fill_checked_at IS NULL OR p.entry_fill_checked_at <= ?)
            ORDER BY p.entry_last_fill_ms IS NOT NULL, p.entry_fill_checked_at ASC,
                     p.entry_submit_started_at DESC LIMIT 4
        """, (now - 3*86400, now - 120)).fetchall()
        return [dict(row) for row in rows]



def at_record_market_close_attempt(pos_id: int, entry_client_id: str) -> str | None:
    """Reserve a distinct receipt ID without delaying a risk-critical close."""
    client_id = 'x' + uuid.uuid4().hex[:31]
    try:
        with _conn(timeout=.15) as c:
            saved = c.execute("""
                INSERT INTO autotrade_market_closes (client_order_id, position_id, requested_at)
                SELECT ?, id, ? FROM autotrade_positions
                WHERE id = ? AND client_order_id = ? AND status = 'OPEN' AND sl_algo_id != ''
            """, (client_id, time_mod.time(), pos_id, entry_client_id)).rowcount
    except sqlite3.Error:
        return None
    return client_id if saved else None


def at_exit_fill_checks(now: float) -> list:
    """Read a bounded batch of recent closures for exchange reconciliation."""
    with _conn() as c:
        rows = c.execute("""
            SELECT p.id, p.user_id, p.signal_id, p.inst_id, p.direction, p.client_order_id,
                   p.entry_submit_started_at, p.entry_last_fill_ms, p.entry_filled_sz,
                   p.closed_at, p.sl_algo_id, p.tp1_algo_id, p.tp1_sz, s.status AS signal_status,
                   p.exit_receipt_json IS NULL AS pending_receipt,
                   CASE WHEN json_extract(p.exit_receipt_json, '$.pnl_after_fees_usdc') IS NOT NULL
                        THEN p.exit_receipt_json END AS receipt_for_tp1_backfill
            FROM autotrade_positions p
            JOIN autotrade_users u ON u.user_id = p.user_id AND u.allowed = 1
            LEFT JOIN signals s ON s.id = p.signal_id
            WHERE p.status = 'CLOSED' AND p.entry_last_fill_ms IS NOT NULL
              AND p.client_order_id != '' AND p.sl_algo_id != ''
              AND (
                (p.closed_at >= ? AND json_extract(p.exit_receipt_json, '$.pnl_after_fees_usdc') IS NULL
                 AND (p.exit_receipt_checked_at IS NULL OR p.exit_receipt_checked_at <= ?))
                OR
                (p.closed_at >= ? AND p.tp1_algo_id != ''
                 AND json_extract(p.exit_receipt_json, '$.pnl_after_fees_usdc') IS NOT NULL
                 AND json_extract(p.exit_receipt_json, '$.tp1_contracts') > 0
                 AND json_extract(p.exit_receipt_json, '$.tp1_net_usdc') IS NULL
                 AND (p.exit_receipt_checked_at IS NULL OR p.exit_receipt_checked_at <= ?))
              )
            ORDER BY receipt_for_tp1_backfill IS NOT NULL, pending_receipt DESC,
                     p.exit_receipt_checked_at ASC, p.closed_at DESC LIMIT 2
        """, (now - 3 * 86400, now - 180, now - 30 * 86400, now - 86400)).fetchall()
        result = []
        for row in rows:
            ids = c.execute("""
                SELECT client_order_id FROM autotrade_market_closes
                WHERE position_id = ? ORDER BY requested_at DESC, rowid DESC LIMIT 4
            """, (row['id'],)).fetchall()
            result.append(dict(row, market_close_client_ids=tuple(item[0] for item in ids)))
        return result


def at_record_exit_fill_check(pos_id: int, client_order_id: str, now: float, receipt: dict | None) -> bool:
    payload = json.dumps(receipt, allow_nan=False) if receipt is not None else None
    complete = receipt is not None and 'pnl_after_fees_usdc' in receipt
    with _conn() as c:
        return c.execute("""
            UPDATE autotrade_positions
            SET exit_receipt_json = CASE WHEN exit_receipt_json IS NULL OR ? THEN ? ELSE exit_receipt_json END,
                exit_receipt_checked_at = ?
            WHERE id = ? AND client_order_id = ? AND status = 'CLOSED'
              AND (exit_receipt_json IS NULL OR json_extract(exit_receipt_json, '$.pnl_after_fees_usdc') IS NULL)
        """, (complete, payload, now, pos_id, client_order_id)).rowcount == 1


def at_backfill_tp1_net(pos_id: int, client_order_id: str, now: float,
                       original_receipt: str, tp1_net: float | None) -> bool:
    with _conn() as c:
        return c.execute("""
            UPDATE autotrade_positions
            SET exit_receipt_json = CASE WHEN ? IS NULL THEN exit_receipt_json
                ELSE json_set(exit_receipt_json, '$.tp1_net_usdc', ?) END,
                exit_receipt_checked_at = ?
            WHERE id = ? AND client_order_id = ? AND status = 'CLOSED' AND exit_receipt_json = ?
        """, (tp1_net, tp1_net, now, pos_id, client_order_id, original_receipt)).rowcount == 1


def at_exit_receipts_for_user(user_id: int, since_ts: float) -> list:
    """Include protected closures even before their entry fill is verified."""
    with _conn() as c:
        return [dict(row) for row in c.execute("""
            SELECT inst_id, entry_last_fill_ms, exit_receipt_json FROM autotrade_positions
            WHERE user_id = ? AND status = 'CLOSED' AND closed_at >= ?
              AND client_order_id != '' AND sl_algo_id != ''
        """, (user_id, since_ts)).fetchall()]


def at_record_entry_fill_check(
    pos_id: int, client_order_id: str, now: float, fill_ms: int | None,
    *, average_px: float | None = None,
) -> bool:
    if average_px is not None and (fill_ms is None or not math.isfinite(average_px) or average_px <= 0):
        raise ValueError("invalid verified order average")
    with _conn() as c:
        return c.execute("""
            UPDATE autotrade_positions
            SET entry_last_fill_ms = COALESCE(entry_last_fill_ms, ?),
                entry_order_avg_px = COALESCE(entry_order_avg_px, ?),
                entry_fill_checked_at = ?
            WHERE id = ? AND client_order_id = ? AND status IN ('OPEN', 'CLOSED')
              AND (entry_last_fill_ms IS NULL OR entry_order_avg_px IS NULL)
              AND (? IS NULL OR entry_last_fill_ms IS NULL OR entry_last_fill_ms = ?)
        """, (fill_ms, average_px, now, pos_id, client_order_id, fill_ms, fill_ms)).rowcount == 1


def weak_long_impulse_outcomes(since_ts: float) -> dict:
    """Outcomes of published signals the experimental filter would skip."""
    with _conn() as c:
        row = c.execute("""
            SELECT COUNT(*) AS marked, COUNT(realized_r) AS resolved,
                   COALESCE(SUM(realized_r), 0) AS total_r
            FROM signals
            WHERE weak_long_impulse_candidate = 1 AND opened_at >= ?
        """, (since_ts,)).fetchone()
        return dict(row)


def countertrend_wick_shadow_outcomes(since_ts: float) -> dict:
    """Use the recorded decision snapshot and the linked paper signal outcome."""
    with _conn() as c:
        rows = c.execute("""
            SELECT s.id AS signal_id, q.decision_context_json, s.realized_r, s.autotrade_eligible
              FROM signals AS s
              JOIN setup_log AS q ON q.signal_id = s.id
             WHERE q.source = 'venue_shadow_profit_first_2r' AND s.opened_at >= ?
               AND q.decision_context_json IS NOT NULL
             ORDER BY s.id, q.id
        """, (since_ts,)).fetchall()
    groups = {name: {"observed": 0, "resolved": 0, "total_r": 0.}
              for name in ("kept", "would_skip")}
    flagged_by_eligibility = {name: {"observed": 0, "resolved": 0, "total_r": 0.}
                              for name in ("eligible", "paper")}
    seen = set()
    for row in rows:
        if row["signal_id"] in seen:
            continue
        seen.add(row["signal_id"])
        try:
            evidence = json.loads(row["decision_context_json"])["decision_evidence"]
            flag = evidence.get("wick_would_skip")
            if evidence.get("wick_shadow_profile") != "countertrend_wick_v1" or flag not in (0, 1):
                continue
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        targets = [groups["would_skip" if flag else "kept"]]
        if flag:
            mode = "eligible" if row["autotrade_eligible"] == 1 else "paper"
            targets.append(flagged_by_eligibility[mode])
        r = row["realized_r"]
        for group in targets:
            group["observed"] += 1
            if isinstance(r, (int, float)) and math.isfinite(r):
                group["resolved"] += 1
                group["total_r"] += r
    return dict(groups, flagged_by_eligibility=flagged_by_eligibility)


def loss_pause_research_summary(since_ts: float) -> dict:
    with _conn() as c:
        row = c.execute("""
            SELECT COUNT(*) AS observed,
                   COUNT(CASE WHEN book_sample_kind='decision_snapshot' THEN book_spread_bps END) AS with_book,
                   COUNT(net_r) AS priced, COUNT(CASE WHEN resolved=1 AND net_r IS NULL THEN 1 END) AS unpriced,
                   COALESCE(SUM(net_r), 0) AS total_r
              FROM setup_log
             WHERE source=? AND block_reason='daily_loss_pause'
               AND COALESCE(sent,0)=0 AND signal_id IS NULL AND ts>=?
        """, (LOSS_PAUSE_RESEARCH_SOURCE, since_ts)).fetchone()
    return dict(row)


def model_quality_shadow_outcomes(since_ts: float) -> list[dict]:
    """Compare scored signals against the frozen July cutoff."""
    with _conn() as c:
        rows = c.execute("""
            SELECT direction, strategy_model_quality < ? AS below,
                   COUNT(*) AS signals, COUNT(realized_r) AS resolved,
                   COALESCE(SUM(realized_r), 0) AS total_r,
                   COUNT(CASE WHEN entry_price > 0 AND sl > 0 AND sl != entry_price
                              THEN realized_r END) AS priced,
                   SUM(CASE WHEN entry_price > 0 AND sl > 0 AND sl != entry_price
                            THEN realized_r * ABS(entry_price - sl) / entry_price
                       END) AS total_price_return
            FROM signals
            WHERE strategy_model_quality IS NOT NULL AND opened_at >= ?
            GROUP BY direction, below ORDER BY direction, below
        """, (.3356824161327173, since_ts)).fetchall()
    return [dict(row) for row in rows]


def at_short_exposure_audit(since_ts: float) -> dict:
    """Summarize short submission claims without exposing account identifiers."""
    with _conn() as c:
        row = c.execute("""
            SELECT COUNT(*) AS attempts,
                   COUNT(entry_account_short_count) AS observed,
                   COUNT(CASE WHEN entry_account_short_count >= 2 THEN 1 END)
                       AS at_or_above_two,
                   COUNT(CASE WHEN entry_account_unknown_side_count > 0 THEN 1 END)
                       AS with_unknown_side
            FROM autotrade_positions
            WHERE direction = 'SHORT' AND entry_submit_started_at > 0
              AND entry_submit_started_at >= ?
        """, (since_ts,)).fetchone()
        pending = c.execute("""
            SELECT COUNT(*) AS unresolved_attempts,
                   MIN(entry_submit_started_at) AS oldest_unresolved_at
            FROM autotrade_positions
            WHERE status = 'ENTRY_PENDING' AND entry_submit_started_at > 0
        """).fetchone()
        return dict(row) | dict(pending)


def at_abort_entry_before_request(pos_id: int) -> bool:
    """Close a dispatch claimed by this caller before it made any OKX request."""
    with _conn() as c:
        return c.execute(
            "UPDATE autotrade_positions SET status = 'CLOSED', closed_at = ?, "
            "close_reason = 'ENTRY_DISPATCH_EXPIRED', entry_submit_started_at = 0 "
            "WHERE id = ? AND status = 'ENTRY_PENDING' AND entry_submit_started_at > 0 "
            "AND sl_algo_id = ''",
            (time_mod.time(), pos_id),
        ).rowcount == 1


def at_release_unsent_entry(pos_id: int) -> bool:
    """Release a reservation only if no worker claimed it for submission."""
    with _conn() as c:
        return c.execute(
            "UPDATE autotrade_positions SET status = 'CLOSED', closed_at = ?, "
            "close_reason = 'ENTRY_UNSENT' WHERE id = ? "
            "AND status = 'ENTRY_PENDING' AND entry_submit_started_at = 0",
            (time_mod.time(), pos_id),
        ).rowcount == 1


def at_update_entry_intent_protection(pos_id: int, sl_algo_id: str,
                                      sl_px: float,
                                      tp1_algo_id: str = None,
                                      tp1_sz: float = None) -> None:
    with _conn() as c:
        c.execute("""
            UPDATE autotrade_positions
            SET sl_algo_id = ?, sl_px = ?, tp1_algo_id = ?, tp1_sz = ?
            WHERE id = ? AND status = 'ENTRY_PENDING'
        """, (sl_algo_id, sl_px, tp1_algo_id, tp1_sz, pos_id))


def at_activate_entry_intent(pos_id: int, sz: float, entry_px: float,
                             margin_usd: float, sl_algo_id: str, sl_px: float,
                             tp1_algo_id: str = None,
                             tp1_sz: float = None, *,
                             entry_filled_sz: float | None = None,
                             tp1_skipped_minimum: bool = False) -> bool:
    """Commit a pending entry only after exchange protection is installed."""
    with _conn() as c:
        cur = c.execute("""
            UPDATE autotrade_positions
            SET sz = ?, entry_px = ?, margin_usd = ?, sl_algo_id = ?,
                sl_px = ?, tp1_algo_id = ?, tp1_sz = ?, status = 'OPEN',
                entry_filled_sz = ?, tp1_skipped_minimum = ?, error = NULL
            WHERE id = ? AND status = 'ENTRY_PENDING'
        """, (sz, entry_px, margin_usd, sl_algo_id, sl_px,
              tp1_algo_id, tp1_sz, entry_filled_sz, int(tp1_skipped_minimum), pos_id))
        return cur.rowcount == 1


def at_open_positions_for_signal(signal_id: int) -> list:
    with _conn() as c:
        rows = c.execute("""
            SELECT * FROM autotrade_positions
            WHERE signal_id = ? AND status = 'OPEN'
        """, (signal_id,)).fetchall()
        return [dict(r) for r in rows]


def sweep_state(user_id: int) -> dict:
    """Profit-sweep watermark for one user.

    `watermark_ts` is the point up to which realised PnL has already been
    offered for sweeping. Without it the same profit is counted on every check
    and the bot keeps proposing to invest money it already proposed.
    `total_swept` is cumulative, for the report only.
    """
    with _conn() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS profit_sweeps (
                user_id      INTEGER PRIMARY KEY,
                watermark_ts REAL NOT NULL,
                total_swept  REAL NOT NULL DEFAULT 0,
                last_offer_ts REAL NOT NULL DEFAULT 0,
                updated_at   REAL NOT NULL
            )
        """)
        row = c.execute("SELECT * FROM profit_sweeps WHERE user_id = ?",
                        (user_id,)).fetchone()
        if row:
            return dict(row)
        now = time_mod.time()
        c.execute("""INSERT INTO profit_sweeps
                     (user_id, watermark_ts, total_swept, last_offer_ts, updated_at)
                     VALUES (?, ?, 0, 0, ?)""", (user_id, now, now))
        return {"user_id": user_id, "watermark_ts": now, "total_swept": 0.0,
                "last_offer_ts": 0.0, "updated_at": now}


def sweep_mark_offered(user_id: int) -> None:
    """Remember that an offer was just sent, so the job does not repeat it."""
    sweep_state(user_id)
    with _conn() as c:
        c.execute("UPDATE profit_sweeps SET last_offer_ts = ?, updated_at = ? "
                  "WHERE user_id = ?", (time_mod.time(), time_mod.time(), user_id))


def sweep_commit(user_id: int, amount: float) -> None:
    """Move the watermark to now and add to the swept total.

    Called only after the user acted on an offer — including 'skip', because
    declining means this profit has been considered and should not be offered
    again as if it were new.
    """
    sweep_state(user_id)
    now = time_mod.time()
    with _conn() as c:
        c.execute("""UPDATE profit_sweeps
                     SET watermark_ts = ?, total_swept = total_swept + ?,
                         updated_at = ?
                     WHERE user_id = ?""", (now, float(amount or 0.0), now, user_id))


def at_has_open_position(user_id: int, inst_id: str) -> bool:
    """True if this user already holds an OPEN position on this instrument.

    OKX allows exactly ONE closeFraction=1 TP/SL algo per position, so a second
    entry on the same instId cannot be protected — the OCO call fails with
    "You can only place 1 TP/SL order to close an entire position" and the
    caller then flattens the position, killing the FIRST (legitimate) trade
    along with it. Guard the entry instead of discovering this after filling.
    """
    with _conn() as c:
        row = c.execute("""
            SELECT 1 FROM autotrade_positions
            WHERE user_id = ? AND inst_id = ? AND status != 'CLOSED'
            LIMIT 1
        """, (user_id, inst_id)).fetchone()
        return row is not None


def at_all_open_positions() -> list:
    """Every live or incomplete entry requiring exchange reconciliation."""
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM autotrade_positions "
            "WHERE status IN ('OPEN', 'ENTRY_PENDING')"
        ).fetchall()
        return [dict(r) for r in rows]


def at_shared_positions() -> list:
    """Keep closed, not-yet-released claims available for safe reconciliation."""
    with _conn() as c:
        rows=c.execute("SELECT * FROM autotrade_positions WHERE status IN ('OPEN','ENTRY_PENDING') "
            "OR (shared_claim_id IS NOT NULL AND COALESCE(shared_released_at,0)=0) ORDER BY id").fetchall()
        return [dict(r) for r in rows]


def at_set_shared_claim(pos_id: int,claim_id: str,epoch: str,account_key: str) -> bool:
    with _conn() as c:
        return c.execute("UPDATE autotrade_positions SET shared_claim_id=?,shared_epoch=?, "
            "account_key=COALESCE(account_key,?) WHERE id=? AND COALESCE(shared_released_at,0)=0 "
            "AND (account_key IS NULL OR account_key=?)",(claim_id,epoch,account_key,pos_id,account_key)).rowcount==1


def at_mark_shared_released(pos_id: int,claim_id: str,epoch: str) -> bool:
    released_at = time_mod.time()
    with _conn() as c:
        recorded = c.execute(
            "UPDATE autotrade_positions SET shared_released_at=? WHERE id=? "
            "AND status='CLOSED' AND shared_claim_id=? AND shared_epoch=? "
            "AND COALESCE(shared_released_at,0)=0",
            (released_at, pos_id, claim_id, epoch)).rowcount == 1
    if recorded:
        _log.info("Shared claim release committed position=%s released_ms=%s", pos_id, round(released_at * 1000))
    return recorded


def at_shared_instance_id() -> str:
    import uuid
    with _conn() as c:
        c.execute('BEGIN IMMEDIATE')
        c.execute("INSERT OR IGNORE INTO bot_state(key,value) VALUES('shared_capacity_instance',?)",(uuid.uuid4().hex,))
        return c.execute("SELECT value FROM bot_state WHERE key='shared_capacity_instance'").fetchone()[0]


def at_update_position_sl(pos_id: int, sl_px: float) -> None:
    with _conn() as c:
        c.execute("UPDATE autotrade_positions SET sl_px = ? WHERE id = ?",
                  (sl_px, pos_id))


def at_reduce_position_sz(pos_id: int, new_sz: float, *, expected_sz: float) -> bool:
    """Record a verified partial close once while the position is still open."""
    with _conn() as c:
        return c.execute("""
            UPDATE autotrade_positions SET sz = ?
            WHERE id = ? AND status = 'OPEN' AND sz = ? AND ? > 0 AND ? < sz
        """, (new_sz, pos_id, expected_sz, new_sz, new_sz)).rowcount == 1


def at_close_position(pos_id: int, close_reason: str, error: str = None) -> None:
    with _conn() as c:
        c.execute("""
            UPDATE autotrade_positions
            SET status = 'CLOSED', closed_at = ?, close_reason = ?, error = ?
            WHERE id = ?
        """, (time_mod.time(), close_reason, error, pos_id))


def get_latest_open_signal(symbol: str) -> dict | None:
    """The signal row just written by log_signal (autotrade open hook)."""
    with _conn() as c:
        row = c.execute("""
            SELECT * FROM signals
            WHERE symbol = ? AND status = 'OPEN'
            ORDER BY id DESC LIMIT 1
        """, (symbol,)).fetchone()
        return dict(row) if row else None


# ── Zone watch ────────────────────────────────────────────────────────────────

def watch_add(analysis: dict, zone_low: float, zone_high: float,
              ttl_sec: float) -> int:
    """Park an approved setup until price returns to its zone. Returns row id."""
    now = time_mod.time()
    with _conn() as c:
        cur = c.execute(
            """INSERT INTO signal_watch
               (symbol, direction, zone_low, zone_high, payload,
                created_at, expires_at, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'watching')""",
            (analysis.get("symbol", ""), analysis.get("direction", ""),
             float(zone_low), float(zone_high), json.dumps(analysis, default=str),
             now, now + float(ttl_sec)),
        )
        return cur.lastrowid


def watch_active() -> list:
    """Setups still waiting for their zone, oldest first."""
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM signal_watch WHERE status='watching' ORDER BY created_at ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def watch_resolve(watch_id: int, status: str, fill_price: float = None) -> None:
    """Close a watch row: 'published', 'expired' or 'cancelled'.

    Expired rows are kept, not deleted — the share of setups that never come
    back to their zone IS the fill rate, and it is the number that decides
    whether waiting beats publishing immediately.
    """
    with _conn() as c:
        c.execute(
            "UPDATE signal_watch SET status=?, resolved_at=?, fill_price=? WHERE id=?",
            (status, time_mod.time(), fill_price, int(watch_id)),
        )


def watch_stats(since_ts: float) -> dict:
    """Fill-rate summary for the admin report."""
    with _conn() as c:
        rows = c.execute(
            "SELECT status, created_at, resolved_at FROM signal_watch WHERE created_at >= ?",
            (since_ts,),
        ).fetchall()
    pub = [r for r in rows if r["status"] == "published"]
    exp = [r for r in rows if r["status"] == "expired"]
    waits = [r["resolved_at"] - r["created_at"] for r in pub
             if r["resolved_at"] and r["created_at"]]
    done = len(pub) + len(exp)
    return {
        "watching":  sum(1 for r in rows if r["status"] == "watching"),
        "published": len(pub),
        "expired":   len(exp),
        "fill_pct":  (len(pub) / done * 100) if done else 0.0,
        "avg_wait_min": (sum(waits) / len(waits) / 60) if waits else 0.0,
    }
