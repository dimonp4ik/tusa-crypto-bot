from dataclasses import replace
from unittest.mock import patch

import pytest

from src import db, rpi_entry_observer as rpi


SPEC = {'ctVal': .1, 'lotSz': .01, 'minSz': .01}
OBS = rpi.Observation('execution', 12, 'AAVE-X', 'LONG', 99., 100.5, 102.,
                      100_000, 102_000, 'spread exceeds limit', 3.75)


def book(stamp=100_050):
    return {'ts': stamp, 'bids': [['99.99', '20', '0', '1'], ['99.92', '20', '20', '2']],
            'asks': [['100.01', '20', '0', '1'], ['100.08', '20', '20', '2']]}


def test_combined_depth_only_counts_when_original_size_and_bracket_pass():
    result = rpi.compare(OBS, book(), SPEC, 100_100)
    assert result['ordinary']['status'] == 'spread exceeds limit'
    assert result['combined']['status'] == 'eligible'
    assert result['combined']['average'] == pytest.approx(100.01)
    assert result['rescued'] and result['same_client_size_rescued']
    assert 'client_margin' not in result

    too_late_for_tp1 = rpi.compare(replace(OBS, tp1=100.005), book(), SPEC, 100_100)
    assert too_late_for_tp1['combined']['status'] == 'executable price outside signal bracket'
    assert not too_late_for_tp1['rescued']
    assert not too_late_for_tp1['same_client_size_rescued']


def test_consumes_the_request_window_and_rejects_malformed_depth():
    with pytest.raises(ValueError, match='not contemporaneous'):
        rpi.compare(OBS, book(99_400), SPEC, 100_100)
    with pytest.raises(ValueError, match='not contemporaneous'):
        rpi.compare(OBS, book(101_990), SPEC, 102_000)
    invalid = book()
    invalid['asks'][0][2] = '21'
    with pytest.raises(ValueError, match='malformed combined order book'):
        rpi.compare(OBS, invalid, SPEC, 100_100)


def test_observation_persists_first_result_per_stage_and_expires_old_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(db, 'DB_PATH', str(tmp_path / 'rpi.db'))
    db.init_db()
    old = -40 * 86400
    assert db.record_rpi_entry_observation('execution', 11, old, {'rescued': False})
    with patch.object(rpi.okx, 'get_xperp_spec', return_value=SPEC), \
         patch.object(rpi.okx, 'get_rpi_order_book', return_value=book()):
        assert rpi.observe(OBS, clock=lambda: 100.1)
        assert not rpi.observe(OBS, clock=lambda: 100.2)
        assert rpi.observe(replace(OBS, stage='publication', client_margin=None), clock=lambda: 100.1)
    assert db.get_rpi_entry_counts(0) == {'execution': (1, 1), 'publication': (1, 1)}
    with db._conn() as connection:
        rows = connection.execute('SELECT candidate_id, observed_at FROM rpi_entry_observations').fetchall()
    assert [(r['candidate_id'], r['observed_at']) for r in rows] == [(12, 100.1), (12, 100.1)]


def test_stale_job_does_not_read_okx():
    with patch.object(rpi.okx, 'get_xperp_spec') as spec, patch.object(rpi.okx, 'get_rpi_order_book') as fetch:
        assert not rpi.observe(OBS, clock=lambda: 102.)
    spec.assert_not_called()
    fetch.assert_not_called()
