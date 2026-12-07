"""Compare public RPI depth for declined entries without sending orders."""

from dataclasses import dataclass, replace
import json
import logging
import math
from queue import Full, Queue
import threading
import time

from src import db, okx_trader as okx
from src.execution_guard import DepthSlippageLimitError, SpreadLimitError, execution_quote, validate_book_freshness


LOG = logging.getLogger(__name__)
REFERENCE_MARGIN = 3.90
LEVERAGE = 10
MAX_OBSERVATION_MS = 2000
LIQUIDITY_REFUSALS = frozenset({'spread exceeds limit', 'depth slippage exceeds limit',
                                'insufficient displayed depth'})
_QUEUE = Queue(maxsize=12)
_LOCK = threading.Lock()
_worker = None


@dataclass(frozen=True)
class Observation:
    stage: str
    candidate_id: int
    instrument: str
    side: str
    stop: float
    tp1: float
    tp2: float
    rejected_ms: int
    deadline_ms: int
    reason: str
    client_margin: float | None = None


def _levels(book):
    ordinary = {'ts': book['ts']}
    combined = ordinary.copy()
    extra = 0
    for side in ('bids', 'asks'):
        visible, all_levels = [], []
        for price_value, total_value, ordinary_value, *_ in book[side]:
            price, total, organic = map(float, (price_value, total_value, ordinary_value))
            if (not all(math.isfinite(x) for x in (price, total, organic))
                    or price <= 0 or total <= 0 or not 0 <= organic <= total):
                raise ValueError('malformed combined order book')
            all_levels.append((price, total))
            if organic:
                visible.append((price, organic))
            extra += int(organic < total)
        if not visible or not all_levels:
            raise ValueError('ordinary depth missing from combined order book')
        ordinary[side], combined[side] = visible, all_levels
    return ordinary, combined, extra


def _quote(book, stamp, item, spec, margin):
    try:
        q = execution_quote(book, item.side, None, stamp,
                            size_for_price=lambda px: okx.calc_contracts(margin, LEVERAGE, px, spec))
        q.validate_bracket(item.stop, item.tp1)
    except SpreadLimitError as exc:
        return {'status': str(exc), 'spread_bps': exc.measured * 10_000}
    except DepthSlippageLimitError as exc:
        return {'status': str(exc), 'worst_slippage_bps': exc.worst * 10_000}
    except ValueError as exc:
        return {'status': str(exc)}
    return {'status': 'eligible', 'average': q.average, 'contracts': q.contracts,
            'spread_bps': q.spread_fraction * 10_000, 'worst_slippage_bps': q.slippage_fraction * 10_000}


def compare(item, book, spec, stamp):
    validate_book_freshness(book, stamp)
    if not item.rejected_ms <= stamp < item.deadline_ms or int(book['ts']) < item.rejected_ms - 500:
        raise ValueError('combined quote not contemporaneous with refusal')
    levels = (item.stop, item.tp1, item.tp2)
    if (item.side not in ('LONG', 'SHORT') or not all(math.isfinite(p) and p > 0 for p in levels)
            or not (item.stop < item.tp1 < item.tp2 if item.side == 'LONG' else item.stop > item.tp1 > item.tp2)):
        raise ValueError('invalid RPI test bracket')
    ordinary, combined, extra = _levels(book)
    base = _quote(ordinary, stamp, item, spec, REFERENCE_MARGIN)
    alternative = _quote(combined, stamp, item, spec, REFERENCE_MARGIN)
    evidence = dict(instrument=item.instrument, side=item.side, rejected_ms=item.rejected_ms,
                    observed_ms=stamp, book_ms=int(book['ts']), reason=item.reason,
                    stop=item.stop, tp1=item.tp1, tp2=item.tp2, extra_levels=extra,
                    ordinary=base, combined=alternative,
                    rescued=base['status'] in LIQUIDITY_REFUSALS and alternative['status'] == 'eligible')
    if item.client_margin is not None:
        old = _quote(ordinary, stamp, item, spec, item.client_margin)['status']
        new = _quote(combined, stamp, item, spec, item.client_margin)['status']
        evidence['same_client_size_rescued'] = old in LIQUIDITY_REFUSALS and new == 'eligible'
    return evidence


def observe(item, *, clock=time.time):
    if clock() * 1000 >= item.deadline_ms:
        return False
    spec = okx.get_xperp_spec(item.instrument)
    if not spec or clock() * 1000 >= item.deadline_ms:
        return False
    book = okx.get_rpi_order_book(item.instrument)
    stamp = round(clock() * 1000)
    if book is None:
        return False
    evidence = compare(item, book, spec, stamp)
    if db.record_rpi_entry_observation(item.stage, item.candidate_id, stamp / 1000, evidence):
        LOG.info('RPI entry shadow stage=%s id=%s %s', item.stage, item.candidate_id,
                 json.dumps(evidence, separators=(',', ':')))
        return True
    return False


def _work():
    while True:
        item = _QUEUE.get()
        try:
            observe(item)
        except Exception as exc:
            LOG.debug('RPI entry observation unavailable (%s)', type(exc).__name__)
        finally:
            _QUEUE.task_done()


def record(stage, candidate_id, instrument, side, *, stop, tp1, tp2, reason, deadline_ms, client_margin=None):
    """Queue at most one short-lived sample per rejected live decision call."""
    if reason not in LIQUIDITY_REFUSALS or not candidate_id or not instrument:
        return
    now = round(time.time() * 1000)
    end = min(deadline_ms or now + MAX_OBSERVATION_MS, now + MAX_OBSERVATION_MS)
    if end <= now:
        return
    item = Observation(stage, candidate_id, instrument, side, stop, tp1, tp2, now, end, reason, client_margin)
    global _worker
    with _LOCK:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, name='rpi-entry-shadow', daemon=True)
            _worker.start()
    try:
        _QUEUE.put_nowait(item)
    except Full:
        LOG.debug('RPI entry observation queue is full')
    # Keep the separate swap observation independent of existing RPI sampling.
    try:
        from src import swap_entry_observer
        swap_entry_observer.enqueue(replace(item, client_margin=None))
    except Exception as exc:
        LOG.debug('SWAP observation enqueue unavailable (%s)', type(exc).__name__)
