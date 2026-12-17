"""Checks on uploaded files: good ones pass, bad ones get a clear message."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prediction import DataProblem, Site, read_table

SITE = Site("Test plant", 13.0, 80.2, 5.0, 5.5)


def good_file(rows=48, minutes=5):
    time = pd.date_range("2026-01-05 09:00", periods=rows, freq=f"{minutes}min").strftime("%Y-%m-%d %H:%M")
    return pd.DataFrame({"time": time, "irradiance": 700.0, "air_temp": 28.0, "panel_temp": 45.0, "power_kw": 3.0})


class UploadTests(unittest.TestCase):
    def rejected(self, frame, words):
        with self.assertRaises(DataProblem) as caught:
            read_table(frame, SITE)
        self.assertIn(words, " ".join(caught.exception.messages))

    def test_good_file_is_accepted_in_local_time(self):
        table, _ = read_table(good_file(), SITE)
        self.assertEqual(len(table), 48)
        self.assertEqual(table.index[0].hour, 9)
        self.assertEqual(table.index[0].utcoffset().total_seconds(), 5.5 * 3600)

    def test_utc_times_are_converted(self):
        frame = good_file()
        frame["time"] = pd.to_datetime(frame["time"]).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        table, _ = read_table(frame, SITE)
        self.assertEqual((table.index[0].hour, table.index[0].minute), (14, 30))

    def test_every_missing_column_is_named(self):
        self.rejected(good_file().drop(columns=["irradiance", "panel_temp"]), "irradiance")
        self.rejected(good_file().drop(columns=["irradiance", "panel_temp"]), "panel_temp")

    def test_watts_instead_of_kilowatts(self):
        frame = good_file()
        frame["power_kw"] = 3000.0
        self.rejected(frame, "not W")

    def test_sunlight_in_kilowatts(self):
        frame = good_file()
        frame["irradiance"] = 0.7
        self.rejected(frame, "W/m²")

    def test_text_in_a_number_column(self):
        frame = good_file().astype({"air_temp": object})
        frame.loc[3, "air_temp"] = "warm"
        self.rejected(frame, "warm")

    def test_unreadable_time(self):
        frame = good_file()
        frame.loc[2, "time"] = "yesterday"
        self.rejected(frame, "yesterday")

    def test_hourly_readings_are_too_far_apart(self):
        self.rejected(good_file(minutes=60), "60 minutes apart")

    def test_one_minute_readings_are_averaged(self):
        table, notes = read_table(good_file(rows=120, minutes=1), SITE)
        self.assertEqual(len(table), 24)
        self.assertTrue(any("averaged" in n for n in notes))

    def test_missing_readings_stay_missing(self):
        frame = good_file()
        frame.loc[10, "irradiance"] = np.nan
        table, _ = read_table(frame, SITE)
        self.assertTrue(np.isnan(table["irradiance"].iloc[10]))


if __name__ == "__main__":
    unittest.main()
