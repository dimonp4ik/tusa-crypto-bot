import unittest
from audit_shared_replay import audit


class SharedReplayTest(unittest.TestCase):
    def setUp(self):
        p = dict(s="A", bot="stocks", open=1, end=3, margin=5, fee=.01, net=1)
        self.run_data = dict(ledger=[p, dict(p, open=3, end=5, net=-1)], peak=1, pct=0,
                             contribution=dict(crypto=0, stocks=0))

    def test_release_before_reentry(self):
        self.assertEqual(audit(self.run_data)["wins"]["stocks"], 1)

    def test_invalid_sequences(self):
        for change in (dict(open=2), dict(open=2, s="B"), dict(open=0, bot="crypto", s="B"),
                       dict(net=float("nan")), dict(net=.1), dict(end=3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                first, second = self.run_data["ledger"]
                audit(dict(self.run_data, ledger=[first, dict(second, **change)]))

    def test_attribution(self):
        with self.assertRaises(ValueError):
            audit(dict(self.run_data, contribution=dict(crypto=1, stocks=-1)))

    def test_quarter_hour_marks_and_drawdown(self):
        first, second = self.run_data["ledger"]
        data = dict(self.run_data, ledger=[dict(first, end=900001), dict(second, open=900001, end=900002)],
                    trace=[[1, 130], [900000, 128], [900002, 130]], dd=200/130)
        audit(data)
        for changes in (dict(trace=[[1, 130], [900002, 130]], dd=0),
                        dict(dd=0), dict(trace=[[900000, 128], [1, 130]]),
                        dict(trace=[[900000, 128], [900002, 129]])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit(dict(data, **changes))
