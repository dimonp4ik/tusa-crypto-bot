"""Observe repeated resistance or support before a breakout's proposed target."""

import math


BAR_SECONDS = 900
LOOKBACK = 96
EXCLUDED_RECENT = 20
SWING_SIDE = 2
PROFILE = 'prior_resistance_pair_v1'


def breakout_target_observation(candles, setup):
    """Use confirmed candles supplied by the trading scan before publication."""
    if setup.get('family') != 'breakout' or setup.get('direction') not in ('LONG', 'SHORT'):
        return {}
    sign = 1 if setup['direction'] == 'LONG' else -1
    try:
        at = float(setup['entry_time'])
        entry = float(setup['entry'])
        risk = sign*(entry-float(setup['sl']))
        far = float(setup['runner_target_r'])
        times = candles['time'][-LOOKBACK:]
        extremes = candles['high' if sign == 1 else 'low'][-LOOKBACK:]
        volumes = candles.get('volume_contracts', candles.get('volume'))[-LOOKBACK:]
        confirmed = candles.get('confirmed')
        if confirmed is not None and (len(confirmed) != len(candles['time']) or
                                      any(v not in (True, '1') for v in confirmed[-LOOKBACK:])):
            return {}
        if not (math.isfinite(at) and at>0 and at % BAR_SECONDS == 0
                and all(math.isfinite(x) and x>0 for x in (entry,risk,far))
                and len(times)==len(extremes)==len(volumes)==LOOKBACK
                and entry + sign*risk*far > 0):
            return {}
        if any(stamp != at-(LOOKBACK-index)*BAR_SECONDS for index,stamp in enumerate(times)):
            return {}
        stop = LOOKBACK-EXCLUDED_RECENT
        if any(not math.isfinite(h) or h<=0 for h in extremes[:stop]) or any(
                not math.isfinite(v) or v<0 for v in volumes[:stop]):
            return {}
        if sum(v>0 for v in volumes[:stop]) < stop//2:
            return {}
        levels = []
        for index in range(SWING_SIDE,stop-SWING_SIDE):
            level = extremes[index]
            distance = sign*(level-entry)/risk
            if not (volumes[index]>0 and .1<=distance<=far):
                continue
            if any(sign*(level-extremes[neighbor]) <= 0 for neighbor in range(index-SWING_SIDE,index+SWING_SIDE+1)
                   if neighbor != index):
                continue
            levels.append((index,distance))
        repeated = min((min(a,b) for i,(first,a) in enumerate(levels) for second,b in levels[i+1:]
                        if second-first>=4 and abs(a-b)<=.15),default=None)
        profile = PROFILE if sign == 1 else 'prior_support_pair_v1'
        result = dict(target_structure_profile=profile, target_structure_repeated=int(repeated is not None))
        if repeated is not None:
            result.update(target_structure_level=entry+sign*risk*repeated,target_structure_distance_r=repeated)
        return result
    except (TypeError,KeyError,IndexError,ValueError,OverflowError):
        return {}
