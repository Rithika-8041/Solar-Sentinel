"""Turn the raw NIST and La Reunion files into tidy 5-minute tables.

Run once from the project folder:   python src/data_loader.py
Writes:  data/processed/nist_5min.csv   and   data/processed/reunion_5min.csv

Only obvious sensor errors are removed here (error codes and impossible values).
Nothing is filled in or scaled; that belongs to the preprocessing step.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_NIST = ROOT / "data" / "raw" / "nist"
RAW_REUNION = ROOT / "data" / "raw" / "reunion"
PROCESSED = ROOT / "data" / "processed"
NIST_FILE = PROCESSED / "nist_5min.csv"
REUNION_FILE = PROCESSED / "reunion_5min.csv"

NIST_YEARS = (2015, 2016, 2017, 2018)
NIST_TZ = "Etc/GMT+5"      # UTC-5 all year (the sign is reversed in these names)
REUNION_TZ = "Etc/GMT-4"   # UTC+4

# NIST panel sensors 1-9. Sensor 10 reads about 8 C higher, so it is left out.
PANEL_SENSORS = [f"RTD_C_Avg_{i}" for i in range(1, 10)]
NIST_COLUMNS = {
    "Pyra2_Wm2_Avg": "irradiance",      # W/m2, in the plane of the panels
    "AmbTemp_C_Avg": "air_temp",        # C
    "PwrMtrP_kW_Avg": "power_kw",       # AC power from the independent meter
    "InvSystemFault_Max": "inverter_fault",
}

# Values outside these limits are physically impossible, so they become blank.
LIMITS = {
    "irradiance": (-25, 1600),
    "air_temp": (-40, 60),
    "panel_temp": (-40, 100),
    "power_kw": (-5, 300),
}


def blank_impossible(df):
    """Replace values outside LIMITS with blanks, then set small negatives to 0."""
    for column, (low, high) in LIMITS.items():
        if column in df:
            df[column] = df[column].where(df[column].between(low, high))
    for column in ("irradiance", "power_kw"):
        if column in df:
            df[column] = df[column].clip(lower=0)
    return df


def read_nist_day(path):
    wanted = ["TIMESTAMP", *NIST_COLUMNS, *PANEL_SENSORS]
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in wanted if c not in header]
    if missing:
        raise ValueError(f"{path.name} has no column(s): {', '.join(missing)}")
    return pd.read_csv(path, usecols=wanted, na_values=["NAN", "-999", "-7999"])


def build_nist():
    """Read every daily file and average 1-minute rows to 5 minutes."""
    years = []
    for year in NIST_YEARS:
        files = sorted((RAW_NIST / str(year)).rglob("onemin-Ground-*.csv"))
        if not files:
            raise FileNotFoundError(f"No NIST files found in {RAW_NIST / str(year)}")
        print(f"  NIST {year}: reading {len(files)} files ...", flush=True)
        raw = pd.concat([read_nist_day(f) for f in files], ignore_index=True)

        out = raw[list(NIST_COLUMNS)].rename(columns=NIST_COLUMNS)
        out = out.apply(pd.to_numeric, errors="coerce")
        # The median of nine sensors ignores one sensor that spikes.
        panel = raw[PANEL_SENSORS].apply(pd.to_numeric, errors="coerce")
        out["panel_temp"] = panel.median(axis=1)
        out["time"] = pd.to_datetime(raw["TIMESTAMP"], utc=True, format="ISO8601").dt.tz_convert(NIST_TZ)
        out = blank_impossible(out).drop_duplicates("time").set_index("time").sort_index()

        values = ["irradiance", "air_temp", "panel_temp", "power_kw"]
        grouped = out.resample("5min")
        # Trust an average only if at least 3 of its 5 minutes are present.
        five = grouped[values].mean().where(grouped[values].count() >= 3)
        five["inverter_fault"] = grouped["inverter_fault"].max()
        years.append(five)
    return pd.concat(years)


def build_reunion_weather(chunk_rows=4_000_000):
    """Average the 2.2 GB, 1-second weather file in pieces to save memory."""
    path = RAW_REUNION / "dt1_solar_and_meteorological_measurement.csv"
    names = {"GTI": "irradiance", "TA": "air_temp", "TPV": "panel_temp"}
    sums, counts = [], []
    reader = pd.read_csv(path, usecols=["time", *names], chunksize=chunk_rows)
    for number, chunk in enumerate(reader, start=1):
        print(f"  La Reunion weather: part {number} ...", flush=True)
        block = pd.to_datetime(chunk.pop("time"), utc=True, format="ISO8601").dt.floor("5min")
        chunk = chunk.rename(columns=names).apply(pd.to_numeric, errors="coerce")
        groups = blank_impossible(chunk).groupby(block)
        sums.append(groups.sum())
        counts.append(groups.count())
    # A 5-minute block can be split across two parts, so add the parts together.
    total = pd.concat(sums).groupby(level=0).sum()
    count = pd.concat(counts).groupby(level=0).sum()
    return (total / count).where(count >= 150)   # at least half of 300 seconds


def build_reunion_power(filename, prefix):
    """Average one inverter to 5 minutes. Pg is in watts."""
    df = pd.read_csv(RAW_REUNION / filename)
    block = pd.to_datetime(df["time"], utc=True, format="ISO8601").dt.floor("5min")
    power = pd.to_numeric(df["Pg"], errors="coerce") / 1000
    groups = power.where(power.between(-0.1, 10)).clip(lower=0).groupby(block)
    out = pd.DataFrame({f"{prefix}_kw": groups.mean().where(groups.count() >= 15)})
    if "Fault" in df:
        labels = df["Fault"].groupby(block)
        # Keep a label only when the whole block carries the same one.
        out["fault_code"] = labels.first().where(labels.nunique(dropna=False) == 1)
    return out


def build_reunion():
    weather = build_reunion_weather()
    print("  La Reunion power: both inverters ...", flush=True)
    inv1 = build_reunion_power("dt2_electrical_production_inverter_1_with_faults.csv", "inv1")
    inv2 = build_reunion_power("dt3_electrical_production_inverter_2.csv", "inv2")
    out = weather.join(inv1, how="outer").join(inv2, how="outer")
    out = out.asfreq("5min")
    out.index = out.index.tz_convert(REUNION_TZ)
    out.index.name = "time"
    return out


def read_processed(path, tz):
    """Load a processed table with a proper time index."""
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601").dt.tz_convert(tz)
    return df.set_index("time")


def load_nist():
    return read_processed(NIST_FILE, NIST_TZ)


def load_reunion():
    return read_processed(REUNION_FILE, REUNION_TZ)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    print("Building the NIST table")
    nist = build_nist()
    nist.round(4).to_csv(NIST_FILE)
    print(f"  saved {NIST_FILE.relative_to(ROOT)}: {len(nist):,} rows")

    print("Building the La Reunion table")
    reunion = build_reunion()
    reunion.round(4).to_csv(REUNION_FILE)
    print(f"  saved {REUNION_FILE.relative_to(ROOT)}: {len(reunion):,} rows")
    print("\nDone.")


if __name__ == "__main__":
    main()
