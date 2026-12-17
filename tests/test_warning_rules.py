"""Checks on the warning rules, using made-up power values."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warning_rules import assess

RULES = {"limits": [0.10, 0.10, 0.10, 0.10], "look_back": 12, "needed": 9}
START = 1_464_782_400      # 1 June 2016, 12:00 UTC


def run(share_of_expected, sunlight=700.0):
    actual = 0.6 * np.asarray(share_of_expected, dtype=float)
    n = len(actual)
    return assess(START + np.arange(n) * 300, np.full(n, sunlight), np.full(n, 0.6), actual, RULES, 0)


class WarningRuleTests(unittest.TestCase):
    def test_normal_power_is_normal(self):
        self.assertTrue((run(np.ones(24))["state"] == 0).all())

    def test_one_bad_reading_is_only_monitored(self):
        power = np.ones(24)
        power[10] = 0.5
        r = run(power)
        self.assertEqual(r["state"].iloc[10], 1)
        self.assertFalse(r["alarm"].any())

    def test_small_lasting_loss_raises_potential_after_nine_readings(self):
        r = run([1.0] * 12 + [0.85] * 12)
        self.assertEqual(int(np.argmax(r["alarm"])), 12 + 9 - 1)
        self.assertEqual(r["state"].iloc[-1], 2)

    def test_total_outage_is_high_after_three_readings(self):
        r = run([1.0] * 12 + [0.0] * 6)
        self.assertEqual(int(np.argmax(r["alarm"])), 12 + 3 - 1)
        self.assertEqual(r["state"].iloc[-1], 3)

    def test_clouds_do_not_cause_an_alarm(self):
        # Sunlight falls, so expected and actual power fall together.
        n = 24
        power = np.where(np.arange(n) < 12, 0.6, 0.25)
        sun = np.where(np.arange(n) < 12, 700.0, 300.0)
        r = assess(START + np.arange(n) * 300, sun, power, power, RULES, 0)
        self.assertTrue((r["state"] == 0).all())

    def test_later_readings_never_change_earlier_warnings(self):
        power = np.r_[np.ones(12), np.full(12, 0.8)]
        np.testing.assert_array_equal(run(power[:18])["state"], run(power)["state"].iloc[:18])


if __name__ == "__main__":
    unittest.main()
