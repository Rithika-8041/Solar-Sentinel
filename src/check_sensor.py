"""Did the NIST array really weaken in late 2018, or did the sunlight sensor drift?

The NIST array has three separate sunlight sensors. If power falls against all of them,
the array made less. If it falls only against the sensor we used, that sensor changed.
This explains the 2018 result. It changes no model, rule or score.

Run from the project folder:   python src/check_sensor.py
"""
import pandas as pd

from data_loader import NIST_TZ, RAW_NIST

SENSORS = {"Pyra2_Wm2_Avg": "Pyranometer (the one we used)",
           "RefCell1_Wm2_Avg": "Reference cell",
           "SEWSPOAIrrad_Wm2_Avg": "Inverter maker's sensor"}
POWER = "PwrMtrP_kW_Avg"


def monthly(year):
    """Power per unit of sunlight for each sensor and month, in strong sun only."""
    columns = ["TIMESTAMP", POWER, *SENSORS]
    files = sorted((RAW_NIST / str(year)).rglob("onemin-Ground-*.csv"))
    df = pd.concat([pd.read_csv(f, usecols=columns, na_values=["NAN", "-999", "-7999"]) for f in files],
                   ignore_index=True)
    df["time"] = pd.to_datetime(df.pop("TIMESTAMP"), utc=True, format="ISO8601").dt.tz_convert(NIST_TZ)
    df = df.set_index("time").apply(pd.to_numeric, errors="coerce").dropna()
    df = df[(df[list(SENSORS)] > 400).all(axis=1) & (df[list(SENSORS)] < 1400).all(axis=1) & (df[POWER] > 30)]
    total = df.groupby(df.index.month).sum()
    return pd.DataFrame({name: total[POWER] / total[column] for column, name in SENSORS.items()})


def main():
    print("Reading the 2017 and 2018 files ...", flush=True)
    change = (monthly(2018) / monthly(2017) - 1) * 100
    change.index.name = "month"
    print("\nChange in power per unit of sunlight, 2018 against the same month of 2017 (%):")
    print(change.round(1).to_string())
    print("\nAverage for September to December (%):")
    print(change.loc[9:12].mean().round(1).to_string())
    print("\nSimilar falls in all three: the array made less power.")
    print("A fall against the pyranometer only: that sensor probably drifted.")


if __name__ == "__main__":
    main()
