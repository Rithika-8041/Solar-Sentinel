"""Summarise the La Reunion fault labels and compare the two inverters."""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "reunion"
DT2 = RAW / "dt2_electrical_production_inverter_1_with_faults.csv"
DT3 = RAW / "dt3_electrical_production_inverter_2.csv"


def load(path, columns):
    df = pd.read_csv(path, usecols=columns)
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601").dt.tz_convert("Etc/GMT-4")
    return df


def main():
    inv1 = load(DT2, ["time", "Fault", "Pg"])
    inv2 = load(DT3, ["time", "Pg"])

    for name, df in [("Inverter 1", inv1), ("Inverter 2", inv2)]:
        days = df.loc[df["Pg"] > 0, "time"].dt.date.nunique()
        print(f"\n{name}: {len(df):,} rows, {df['time'].min()} to {df['time'].max()}")
        print(f"  days with power: {days}, duplicate times: {df['time'].duplicated().sum():,}, "
              f"blank power: {df['Pg'].isna().sum():,}, in time order: {df['time'].is_monotonic_increasing}")

    # 5-minute averages; keep a label only when the whole block agrees on it.
    inv1["block"] = inv1["time"].dt.floor("5min")
    inv2["block"] = inv2["time"].dt.floor("5min")
    groups = inv1.groupby("block")
    a = pd.DataFrame({
        "inv1_W": groups["Pg"].mean(),
        "fault": groups["Fault"].first(),
        "codes": groups["Fault"].nunique(dropna=False),
    })
    both = a.join(inv2.groupby("block")["Pg"].mean().rename("inv2_W"), how="left")
    print(f"\nFive-minute blocks with mixed labels (ignored): {(both['codes'] > 1).sum():,}")
    both = both[both["codes"] == 1].copy()
    both["code"] = both["fault"].map(lambda v: "blank" if pd.isna(v) else f"{v:g}")
    both["date"] = both.index.date
    sunny = both[both["inv2_W"] > 200].copy()
    sunny["ratio"] = sunny["inv1_W"] / sunny["inv2_W"]

    print("\nDAYLIGHT BLOCKS BY FAULT CODE (inverter 2 above 200 W)")
    table = sunny.groupby("code").agg(
        blocks=("ratio", "size"), days=("date", "nunique"),
        first=("date", "min"), last=("date", "max"), median_ratio=("ratio", "median"),
    )
    table["hours"] = (table["blocks"] / 12).round(1)
    table["median_ratio"] = table["median_ratio"].round(3)
    print(table.to_string())

    print("\nDAYS WITH EACH CODE, BY MONTH")
    month = sunny.index.strftime("%Y-%m")
    print(sunny.groupby([month, "code"])["date"].nunique().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
