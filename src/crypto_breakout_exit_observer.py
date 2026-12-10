"""Record public depth for a possible early exit without changing any orders."""

from functools import partial
import json
import logging
import math
import time

from src import db, okx_trader
from src.binance_client import get_xperp_entry_minutes, get_xperp_instruments
from src.entry_window import checked_window
from src.execution_guard import execution_quote


LOG = logging.getLogger(__name__)
BAR = 900
MAX_OBSERVATION_DELAY = 30


def assess(position, boundary, load_minutes):
    entry,stop,near = (float(position[k]) for k in ('entry_price','sl','tp1'))
    direction = position['direction']
    sign = 1 if direction=='LONG' else -1
    risk = sign*(entry-stop)
    if (direction not in ('LONG','SHORT') or not all(math.isfinite(x) and x>0 for x in (entry,stop,near))
            or risk<=0 or sign*(near-entry)<=0):
        return dict(status='invalid_bracket')
    first = position['entry_last_fill_ms']//60_000*60
    frame = checked_window(load_minutes(first,boundary),first,boundary,60)
    traded = [r for r in frame if r[5]>0]
    if not traded or boundary-traded[-1][0]>60:
        return dict(status='no_recent_trade')
    # Including the whole fill minute is conservative for an early exit.
    # A level touched before the actual fill can only suppress an observation.
    progress = max(sign*(r[2 if sign==1 else 3]-entry)/risk for r in traded)
    adverse = min(sign*(r[3 if sign==1 else 2]-entry)/risk for r in traded)
    last = sign*(traded[-1][4]-entry)/risk
    details = dict(last_r=last,progress_r=progress,bars=(boundary-int(position['strategy_entry_bar_ts']))//BAR)
    if adverse<=-1 or progress>=sign*(near-entry)/risk:
        return dict(details,status='original_bracket_touched')
    if last>-.5 or progress>=.25:
        return dict(details,status='hold')
    return dict(details,status='candidate')


def book_exit(position, book, now):
    closing = 'SHORT' if position['direction']=='LONG' else 'LONG'
    quote = execution_quote(book,closing,float(position['entry_filled_sz']),now*1000,max_spread=1.,max_slippage=1.)
    quote.validate_bracket(float(position['tp1']),float(position['sl']))
    return dict(status='quoted', book_ms=int(book['ts']), exit_average=quote.average,
                exit_worst=quote.worst, spread_bps=quote.spread_fraction*10_000)


def observe_breakout_exits(clock=time.time):
    started = clock()
    boundary = int(started)//BAR*BAR
    if not 0<=started-boundary<=MAX_OBSERVATION_DELAY:
        return
    positions = db.breakout_exit_positions(boundary)
    instruments = None
    for position in positions:
        if clock()-boundary>MAX_OBSERVATION_DELAY:
            break
        try:
            if db.get_profit_first_signal_family(position['signal_id'])!='breakout':
                continue
            if instruments is None:
                instruments = get_xperp_instruments()
            if instruments.get(position['symbol'].removesuffix('USDT'))!=position['inst_id']:
                continue
            evidence = assess(position,boundary,partial(get_xperp_entry_minutes,position['symbol']))
            if evidence['status']=='candidate':
                book = okx_trader.get_order_book(position['inst_id'],timeout=1.)
                if book is None:
                    evidence['status']='book_unavailable'
                else:
                    try:
                        observation = clock()
                        if int(book['ts'])<boundary*1000:
                            raise ValueError('book predates decision')
                        evidence.update(book_exit(position,book,observation))
                    except (ValueError,TypeError,KeyError,IndexError):
                        evidence['status']='book_unusable'
        except (ValueError,TypeError,KeyError,IndexError):
            evidence = dict(status='market_unavailable')
        observed = clock()
        if observed-boundary>MAX_OBSERVATION_DELAY:
            break
        saved = db.record_breakout_exit_observation(position['id'],boundary,observed,evidence)
        if saved:
            LOG.info('breakout exit shadow signal=%s instrument=%s boundary=%s evidence=%s',
                     position['signal_id'],position['inst_id'],boundary,json.dumps(evidence,separators=(',',':')))
