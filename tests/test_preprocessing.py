"""Small checks on made-up data. Run:   python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import NIST, REUNION
from preprocessing import add_features, fit_scaler, sun_height
from sequence_generator import all_healthy, forecast_windows, warning_windows


def counting_table(rows=60):
    """Every value equals its row number, so mistakes in timing are easy to see."""
    index = pd.date_range("2016-06-01 10:00", periods=rows, freq="5min", tz="Etc/GMT+5")
    n = np.arange(rows, dtype=float)
    return pd.DataFrame({"target": n, "irradiance": n + 100, "sun_height": 1.0}, index=index)


class SequenceTests(unittest.TestCase):
    def test_forecast_answers_come_after_inputs(self):
        df = counting_table()
        w = forecast_windows(df[["target"]].to_numpy("float32"), df, history=12, horizon=12)
        self.assertEqual(len(w["y"]), 60 - 12 - 12 + 1)
        np.testing.assert_array_equal(w["x"][:, -1, 0], w["row"])
        np.testing.assert_array_equal(w["y"][:, 0], w["row"] + 1)
        np.testing.assert_array_equal(w["y"][:, -1], w["row"] + 12)

    def test_warning_input_stops_at_the_answer_time(self):
        df = counting_table()
        w = warning_windows(df[["target"]].to_numpy("float32"), df, history=12)
        np.testing.assert_array_equal(w["x"][:, -1, 0], w["y"])
        np.testing.assert_array_equal(w["x"][:, 0, 0], w["y"] - 11)

    def test_one_unhealthy_row_rejects_every_window_touching_it(self):
        healthy = np.ones(30, bool)
        healthy[15] = False
        rows = np.arange(5, 25)
        ok = all_healthy(healthy, rows, before=2, after=3)
        np.testing.assert_array_equal(rows[~ok], np.arange(12, 18))


class PreprocessingTests(unittest.TestCase):
    def raw(self):
        index = pd.date_range("2016-06-01 10:00", periods=10, freq="5min", tz="Etc/GMT+5")
        n = np.arange(10, dtype=float)
        return pd.DataFrame({"irradiance": n * 10 + 500, "air_temp": n, "panel_temp": n,
                             "power_kw": n + 100}, index=index)

    def test_filling_uses_only_the_past_and_stops_after_ten_minutes(self):
        raw = self.raw()
        raw.iloc[3:7, raw.columns.get_loc("irradiance")] = np.nan
        out = add_features(raw, NIST)["irradiance"].to_numpy()
        np.testing.assert_array_equal(out[3:5], [520, 520])
        self.assertTrue(np.isnan(out[5:7]).all())

    def test_missing_answers_are_never_invented(self):
        raw = self.raw()
        raw.iloc[4, raw.columns.get_loc("power_kw")] = np.nan
        self.assertTrue(np.isnan(add_features(raw, NIST)["target"].iloc[4]))

    def test_scaler_ignores_unhealthy_rows(self):
        df = add_features(self.raw(), NIST)
        df["healthy"] = True
        df.iloc[9, df.columns.get_loc("healthy")] = False
        before = fit_scaler(df, ["irradiance"]).mean_
        df.iloc[9, df.columns.get_loc("irradiance")] = 99999
        np.testing.assert_array_equal(before, fit_scaler(df, ["irradiance"]).mean_)

    def test_sun_height_matches_known_angles(self):
        # At an equinox the midday sun stands at 90 degrees minus the latitude.
        for site, zone in [(NIST, "Etc/GMT+5"), (REUNION, "Etc/GMT-4")]:
            day = pd.date_range("2016-03-20", periods=288, freq="5min", tz=zone)
            highest = np.degrees(np.arcsin(sun_height(day, site["latitude"], site["longitude"]).max()))
            self.assertAlmostEqual(highest, 90 - abs(site["latitude"]), delta=0.6)


if __name__ == "__main__":
    unittest.main()
