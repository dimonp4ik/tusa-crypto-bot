import unittest

from audit_shared_replay import audit_single_exit


class SingleExitTests(unittest.TestCase):
    def test_long_and_short(self):
        for units, net in ((2, 1.979), (-2, -2.021)):
            trade = dict(entry=10, exit_price=11, units=units, fee=.01, net=net, margin=2)
            audit_single_exit(trade, fee_rate=.0005, leverage=10)
            for change in (dict(net=net+.011), dict(fee=0), dict(margin=1.99),
                           dict(exit_price=float("nan")), dict(units=0)):
                with self.subTest(units=units, change=change), self.assertRaises(ValueError):
                    audit_single_exit({**trade, **change}, fee_rate=.0005, leverage=10)
