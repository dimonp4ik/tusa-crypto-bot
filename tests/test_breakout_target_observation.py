import json

import pytest

from src.breakout_target_observation import breakout_target_observation
from src.decision_context import context_json


@pytest.fixture
def inputs():
    at = 1_796_648_400
    candles = dict(time=list(range(at-96*900,at,900)), high=[99.]*96, volume=[1.]*96, confirmed=[True]*96)
    setup = dict(family='breakout',direction='LONG',entry_time=at,entry=100.,sl=98.,runner_target_r=2.)
    return candles,setup


def test_uses_repeated_confirmed_level_and_persists_evidence(inputs):
    candles,setup = inputs
    candles['high'][7],candles['high'][14] = 100.8,100.9
    candles['high'][24],candles['high'][30] = 102.,102.1
    evidence = breakout_target_observation(candles,setup)
    assert evidence['target_structure_level'] == pytest.approx(100.8)
    assert evidence['target_structure_distance_r'] == pytest.approx(.4)
    assert json.loads(context_json(evidence))['decision_evidence'] == evidence


def test_short_observes_prior_support_only_with_valid_geometry(inputs):
    candles, setup = inputs
    setup.update(direction='SHORT', sl=102.)
    candles['low'] = [100.] * 96
    candles['low'][7], candles['low'][14] = 99.2, 99.1
    evidence = breakout_target_observation(candles, setup)
    assert evidence['target_structure_profile'] == 'prior_support_pair_v1'
    assert evidence['target_structure_level'] == pytest.approx(99.2)
    assert evidence['target_structure_distance_r'] == pytest.approx(.4)
    setup['sl'] = 99.
    assert breakout_target_observation(candles, setup) == {}


def test_recent_or_overlapping_touch_does_not_count(inputs):
    candles,setup = inputs
    candles['high'][10],candles['high'][13] = 100.8,100.9
    candles['high'][78],candles['high'][84] = 100.8,100.9
    evidence = breakout_target_observation(candles,setup)
    assert evidence['target_structure_repeated'] == 0
    assert 'target_structure_level' not in evidence


@pytest.mark.parametrize('bad', ['future','unfinished','volume_hole','nan_price','other_route','missing_size'])
def test_invalid_or_unrelated_input_does_not_observe(inputs,bad):
    candles,setup = inputs
    if bad == 'future':
        candles['time'][-1] += 900
    elif bad == 'unfinished':
        candles['confirmed'][-1] = False
    elif bad == 'volume_hole':
        candles['volume'][:50] = [0.]*50
    elif bad == 'nan_price':
        candles['high'][10] = float('nan')
    elif bad == 'other_route':
        setup['family'] = 'trend_pullback'
    else:
        del candles['volume']
    assert breakout_target_observation(candles,setup) == {}
