"""Capture public USDT swap alternatives to refused X-Perp entries."""

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
from queue import Full, Queue
from statistics import median
import threading
import time

import requests

from src import db, okx_trader as okx
from src.execution_guard import DepthSlippageLimitError, SpreadLimitError, execution_quote, validate_book_freshness
from src.tp1_plan import plan_tp1_close


LOG = logging.getLogger(__name__)
SYMBOLS = frozenset({'AVAX', 'AAVE', 'HYPE'})
LIQUIDITY_REFUSALS = frozenset({'spread exceeds limit', 'depth slippage exceeds limit',
                                'insufficient displayed depth'})
MARGIN, LEVERAGE = 3.90, 10
MAX_BOOK_SKEW_MS = 500
MAX_RESIDUAL_BASIS = .0005
BAR_MS = 900_000
BARS = 8
_QUEUE = Queue(maxsize=8)
_LOCK = threading.Lock()
_pending = set()
_worker = None


def alternate_instrument(instrument):
    symbol, marker, suffix = instrument.partition('-USD_UM_XPERP-')
    if marker and suffix.isascii() and suffix.isdecimal() and symbol in SYMBOLS:
        return f'{symbol}-USDT-SWAP'
    return None


def _public(path, params):
    response = requests.get(okx._base_url() + path, params=params, timeout=1., allow_redirects=False)
    response.raise_for_status()
    payload = response.json()
    if response.status_code != 200 or payload.get('code') != '0' or not isinstance(payload.get('data'), list):
        raise ValueError('public swap observation unavailable')
    return payload['data']


def _spec(instrument):
    row, = _public('/api/v5/public/instruments', {'instType': 'SWAP', 'instId': instrument})
    if (row.get('instId') != instrument or row.get('state') != 'live'
            or row.get('settleCcy') != 'USDT' or row.get('ctType') != 'linear'):
        raise ValueError('unexpected public swap contract specification')
    spec = {k: float(row[k]) for k in ('ctVal', 'lotSz', 'minSz', 'tickSz')}
    if not all(math.isfinite(x) and x > 0 for x in spec.values()):
        raise ValueError('invalid public swap contract specification')
    return spec


def _candles(instrument):
    return _public('/api/v5/market/candles', {'instId': instrument, 'bar': '15m', 'limit': '12'})


def _completed(rows, at):
    expected = set(range(at - BARS * BAR_MS, at, BAR_MS))
    result = {}
    for row in rows:
        stamp = int(row[0])
        if stamp not in expected or len(row) < 9 or row[8] != '1':
            continue
        values = float(row[4]), float(row[5])
        if (not all(math.isfinite(x) for x in values) or values[0] <= 0 or values[1] < 0
                or result.setdefault(stamp, values) != values):
            raise ValueError('invalid completed candle for basis reference')
    if set(result) != expected:
        return None
    return result


def prior_basis(native, swap, at):
    """Use exactly eight earlier completed candles and require recent prints."""
    a, b = _completed(native, at), _completed(swap, at)
    if a is None or b is None or min(a[at - BAR_MS][1], b[at - BAR_MS][1]) <= 0:
        return None
    ratios = [b[t][0] / a[t][0] for t in a if min(a[t][1], b[t][1]) > 0]
    if len(ratios) < 6:
        return None
    center = median(ratios)
    if abs(center - 1) > .003 or max(abs(x / center - 1) for x in ratios) > .0015:
        return None
    return center


def _midpoint(book, stamp):
    validate_book_freshness(book, stamp)
    bid, ask = float(book['bids'][0][0]), float(book['asks'][0][0])
    if not (math.isfinite(bid) and math.isfinite(ask) and 0 < bid < ask):
        raise ValueError('invalid public book midpoint')
    return (bid + ask) / 2


def _quote(book, stamp, item, spec, stop, tp1):
    try:
        q = execution_quote(book, item.side, None, stamp,
                            size_for_price=lambda px: okx.calc_contracts(MARGIN, LEVERAGE, px, spec))
        q.validate_bracket(stop, tp1)
    except SpreadLimitError as exc:
        return dict(status=str(exc), spread_bps=exc.measured * 10_000)
    except DepthSlippageLimitError as exc:
        return dict(status=str(exc), worst_slippage_bps=exc.worst * 10_000)
    except ValueError as exc:
        return dict(status=str(exc))
    plan = plan_tp1_close(q.contracts, 5., spec)
    return dict(status='eligible', entry=q.average, contracts=q.contracts, min_tp1_pct=plan['minimum_pct'],
                tp1_actual_pct=plan['actual_pct'], spread_bps=q.spread_fraction * 10_000,
                worst_slippage_bps=q.slippage_fraction * 10_000)


def _quote_ratio(item, native, swap, observed_ms):
    first, second = int(native['ts']), int(swap['ts'])
    if (not item.rejected_ms <= observed_ms < item.deadline_ms or abs(first - second) > MAX_BOOK_SKEW_MS
            or min(first, second) < item.rejected_ms - MAX_BOOK_SKEW_MS):
        raise ValueError('cross-contract books not contemporaneous with refusal')
    return _midpoint(swap, observed_ms) / _midpoint(native, observed_ms)


def compare(item, native, swap, native_spec, swap_spec, observed_ms, prior):
    ratio = _quote_ratio(item, native, swap, observed_ms)
    sign = 1 if item.side == 'LONG' else -1
    if item.side not in ('LONG', 'SHORT') or not sign * item.stop < sign * item.tp1 < sign * item.tp2:
        raise ValueError('invalid native trade bracket for swap observation')
    primary = _quote(native, observed_ms, item, native_spec, item.stop, item.tp1)
    result = dict(xperp=item.instrument, swap=alternate_instrument(item.instrument), side=item.side,
                  reason=item.reason, before_ms=item.rejected_ms, observed_ms=observed_ms,
                  xperp_book_ms=int(native['ts']), swap_book_ms=int(swap['ts']), basis_bps=(ratio - 1) * 10_000,
                  native_levels=dict(stop=item.stop, tp1=item.tp1, tp2=item.tp2), primary=primary, rescued=False)
    if prior is None:
        return dict(result, alternative=dict(status='basis_reference_unavailable'))
    residual = ratio / prior - 1
    result.update(prior_basis_bps=(prior - 1) * 10_000, basis_residual_bps=residual * 10_000)
    if abs(residual) > MAX_RESIDUAL_BASIS:
        return dict(result, alternative=dict(status='basis_changed'))
    stop, tp1, tp2 = [okx.round_to_tick(level * prior, swap_spec['tickSz']) for level in
                     (item.stop, item.tp1, item.tp2)]
    if not sign * stop < sign * tp1 < sign * tp2:
        return dict(result, alternative=dict(status='swap_tick_invalidated_bracket'))
    alternative = _quote(swap, observed_ms, item, swap_spec, stop, tp1)
    return dict(result, swap_levels=dict(stop=stop, tp1=tp1, tp2=tp2), alternative=alternative,
                rescued=primary['status'] in LIQUIDITY_REFUSALS and alternative['status'] == 'eligible')


def observe(item, *, clock=time.time):
    swap_instrument = alternate_instrument(item.instrument)
    if not swap_instrument or clock() * 1000 >= item.deadline_ms:
        return False
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix='swap-markets') as pool:
        alternative = pool.submit(okx.get_order_book, swap_instrument, timeout=1.)
        native = okx.get_order_book(item.instrument, timeout=1.)
        swap = alternative.result()
        stamp = round(clock() * 1000)
        if not native or not swap:
            return False
        _quote_ratio(item, native, swap, stamp)
        entry_bar = item.rejected_ms // BAR_MS * BAR_MS
        candles_native = pool.submit(_candles, item.instrument)
        candles_swap = pool.submit(_candles, swap_instrument)
        spec = pool.submit(_spec, swap_instrument)
        native_spec = okx.get_xperp_spec(item.instrument)
        if not native_spec:
            return False
        factor = prior_basis(candles_native.result(), candles_swap.result(), entry_bar)
        evidence = compare(item, native, swap, native_spec, spec.result(), stamp, factor)
    if db.record_swap_entry_observation(item.stage, item.candidate_id, stamp / 1000, evidence):
        LOG.info('SWAP entry shadow stage=%s id=%s %s', item.stage, item.candidate_id,
                 json.dumps(evidence, separators=(',', ':')))
        return True
    return False


def _work():
    while True:
        key, item = _QUEUE.get()
        try:
            observe(item)
        except Exception as exc:
            LOG.debug('SWAP observation unavailable (%s)', type(exc).__name__)
        finally:
            with _LOCK:
                _pending.discard(key)
            _QUEUE.task_done()


def enqueue(item):
    """Queue only public evidence. The active order request never waits for it."""
    if not alternate_instrument(item.instrument):
        return
    key = item.stage, item.candidate_id
    global _worker
    with _LOCK:
        if key in _pending:
            return
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, name='swap-entry-shadow', daemon=True)
            _worker.start()
        try:
            _QUEUE.put_nowait((key, item))
        except Full:
            return
        _pending.add(key)
