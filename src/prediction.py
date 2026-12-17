"""Everything the dashboard needs: check a CSV, run the saved models, explain the result.

Nothing is trained here. The saved models, scalers and warning rules are loaded as they are.
"""
import json
from dataclasses import dataclass
from datetime import timedelta, timezone

import joblib
import numpy as np
import pandas as pd

from config import (FORECAST_INPUTS, HISTORY, HORIZON, PREPROCESSING_DIR, ROOT,
                    STEP_MINUTES, WARNING_INPUTS, WARNING_MIN_WM2)
from light_networks import load_networks
from model_builder import sunlight_features
from preprocessing import add_features, apply_scaler
from sequence_generator import warning_windows
from warning_rules import STATES, assess

MODELS = ROOT / "models"
REQUIRED = ["time", "irradiance", "air_temp", "panel_temp", "power_kw"]
COLUMN_HELP = {"time": "date and time, such as 2016-04-21 13:05",
               "irradiance": "sunlight on the panels, W/m²", "air_temp": "air temperature, °C",
               "panel_temp": "panel temperature, °C", "power_kw": "AC power, kW"}
NETWORK, FORMULA = "Neural network", "Sunlight formula"
RULE_NAMES = {NETWORK: "Network", FORMULA: "Sunlight formula"}
MAX_ROWS = 600_000


@dataclass(frozen=True)
class Site:
    name: str
    latitude: float
    longitude: float
    capacity_kw: float
    utc_offset: float

    @property
    def zone(self):
        return timezone(timedelta(hours=self.utc_offset))


class DataProblem(ValueError):
    """A problem with the user's file, with one clear message per issue."""

    def __init__(self, messages):
        self.messages = messages
        super().__init__("; ".join(messages))


def load_models():
    """Load every saved object once. TensorFlow is not needed."""
    needed = [MODELS / "networks.npz", MODELS / "warning_baselines.joblib",
              MODELS / "warning_rules.json", PREPROCESSING_DIR / "preprocessing.joblib"]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing saved files: " + ", ".join(missing)
                                + ". If networks.npz is missing, run: python src/export_models.py")
    saved = joblib.load(PREPROCESSING_DIR / "preprocessing.joblib")
    if saved["warning_inputs"] != WARNING_INPUTS or saved["forecast_inputs"] != FORECAST_INPUTS:
        raise RuntimeError("The saved models do not match the preprocessing settings.")
    return {**load_networks(MODELS / "networks.npz"),
            "formula": joblib.load(MODELS / "warning_baselines.joblib")["sunlight_formula"],
            "scalers": saved["scalers"],
            "rules": json.loads((MODELS / "warning_rules.json").read_text())}


# ---------- Checking a file ----------
def read_table(raw, site):
    """Check a raw table and return a clean 5-minute one, plus notes about what was changed.

    Raises DataProblem listing everything that must be fixed.
    """
    raw = raw.rename(columns=lambda c: str(c).strip())
    missing = [c for c in REQUIRED if c not in raw]
    if missing:
        found = ", ".join(map(str, raw.columns[:12])) or "none"
        raise DataProblem([f"Missing column “{c}” ({COLUMN_HELP[c]})." for c in missing]
                          + [f"Columns found in your file: {found}."])
    if len(raw) > MAX_ROWS:
        raise DataProblem([f"The file has {len(raw):,} rows. The limit is {MAX_ROWS:,}."])
    if raw.empty:
        raise DataProblem(["The file has column names but no readings."])

    problems, notes = [], []
    text = raw["time"].astype(str).str.strip()
    has_offset = text.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True)
    if has_offset.any() and not has_offset.all():
        raise DataProblem(["Some times include a UTC offset and others do not. Use one style throughout."])
    if has_offset.all():
        time = pd.to_datetime(text, errors="coerce", utc=True, format="ISO8601").dt.tz_convert(site.zone)
    else:
        time = pd.to_datetime(text, errors="coerce", format="ISO8601").dt.tz_localize(site.zone)
        notes.append(f"Times had no UTC offset, so they were read as local time (UTC{site.utc_offset:+g}).")
    if time.isna().any():
        example = text[time.isna()].iloc[0]
        problems.append(f"{time.isna().sum():,} times could not be read, such as “{example}”. "
                        "Use the form 2016-04-21 13:05.")

    df = pd.DataFrame(index=raw.index)
    for column in REQUIRED[1:]:
        values = pd.to_numeric(raw[column], errors="coerce")
        bad = values.isna() & raw[column].notna() & (raw[column].astype(str).str.strip() != "")
        if bad.any():
            problems.append(f"“{column}” has {bad.sum():,} entries that are not numbers, "
                            f"such as “{raw[column][bad].iloc[0]}”.")
        elif values.notna().sum() == 0:
            problems.append(f"“{column}” is completely empty.")
        df[column] = values
    if problems:
        raise DataProblem(problems)

    if df["power_kw"].quantile(0.999) > site.capacity_kw * 1.5:
        problems.append(f"Power reaches {df['power_kw'].max():,.1f} kW, but the plant size is set to "
                        f"{site.capacity_kw:g} kW. Check the plant size, and that power is in kW, not W.")
    if df["irradiance"].max() < 20:
        problems.append("Sunlight never rises above 20. It must be in W/m², not kW/m².")
    if problems:
        raise DataProblem(problems)

    df["time"] = time
    repeated = int(df["time"].duplicated().sum())
    if repeated:
        notes.append(f"{repeated:,} repeated times were found. The first reading of each was kept.")
    df = df.drop_duplicates("time").set_index("time").sort_index()
    gap = df.index.to_series().diff().median()
    if len(df) < HISTORY or pd.isna(gap):
        raise DataProblem([f"At least {HISTORY} readings (one hour) are needed."])
    if gap > pd.Timedelta(minutes=STEP_MINUTES):
        raise DataProblem([f"Readings are about {gap.total_seconds() / 60:g} minutes apart. The models "
                           f"need one at least every {STEP_MINUTES} minutes."])
    if df.index[-1] - df.index[0] > pd.Timedelta(days=800):
        raise DataProblem(["The file covers more than 800 days. Please upload a shorter period."])

    limits = {"irradiance": (-25, 1600), "air_temp": (-40, 60), "panel_temp": (-40, 100),
              "power_kw": (-0.05 * site.capacity_kw, 1.5 * site.capacity_kw)}
    for column, (low, high) in limits.items():
        wrong = df[column].notna() & ~df[column].between(low, high)
        if wrong.any():
            notes.append(f"{wrong.sum():,} impossible “{column}” values were ignored.")
            df[column] = df[column].mask(wrong)
    df[["irradiance", "power_kw"]] = df[["irradiance", "power_kw"]].clip(lower=0)

    table = df.resample(f"{STEP_MINUTES}min").mean()
    if gap < pd.Timedelta(minutes=STEP_MINUTES):
        notes.append("Readings were averaged to 5 minutes.")
    blank = table[REQUIRED[1:]].isna().any(axis=1).mean()
    if blank > 0.01:
        notes.append(f"{blank * 100:.0f}% of 5-minute periods have a missing value and may not be assessed.")
    return table, notes


# ---------- Running the models ----------
def analyse(table, site, models, method, factor=1.0, start_up_days=0):
    """Expected power and a warning state for every usable reading.

    factor adjusts expected power to this plant. If start_up_days is above 0, the factor is
    learned from those first days instead, which must have been fault-free.
    """
    features = add_features(table, {"latitude": site.latitude, "longitude": site.longitude,
                                    "capacity_kw": site.capacity_kw})
    windows = warning_windows(apply_scaler(features, WARNING_INPUTS, models["scalers"]["warning"]), features)
    if not len(windows["y"]):
        raise DataProblem(["No complete daylight hour was found, so nothing could be assessed."])
    rows = windows["row"]
    sun = features["irradiance"].to_numpy()[rows]
    if method == NETWORK:
        expected = models["warning"].predict(windows["x"])[:, 0]
    else:
        expected = models["formula"].predict(sunlight_features(sun, features["panel_temp"].to_numpy()[rows]))
    expected = np.clip(expected, 0, None)
    when = features.index[rows]

    start_up_end = None
    if start_up_days:
        start_up_end = features.index[0].normalize() + pd.Timedelta(days=start_up_days)
        use = np.asarray(when < start_up_end) & (sun >= WARNING_MIN_WM2)
        if use.sum() < 100:
            raise DataProblem([f"The first {start_up_days} days hold only {use.sum()} sunny readings. "
                               "At least 100 are needed to adjust the model. Choose more days."])
        factor = float(windows["y"][use].sum() / expected[use].sum())
    expected = expected * factor

    stamp = when.tz_convert("UTC").tz_localize(None).to_numpy().astype("datetime64[s]").astype("int64")
    rules = models["rules"][RULE_NAMES[method]]
    states = assess(stamp, sun, expected, windows["y"], rules, site.utc_offset)
    out = features.copy()
    out["expected_kw"] = pd.Series(expected * site.capacity_kw, index=when).reindex(out.index)
    states = states.drop(columns=["irradiance", "expected", "actual"])
    out = out.join(states)
    return {"table": out, "factor": factor, "start_up_end": start_up_end, "rules": rules}


def forecast(result, site, models, now):
    """Power for the next hour, from readings up to `now` only. None if it cannot be made."""
    features = result["table"]
    past = features.loc[:now].iloc[-HISTORY:]
    if len(past) < HISTORY or past[FORECAST_INPUTS].isna().any().any() or past["sun_height"].iloc[-1] <= 0:
        return None
    x = apply_scaler(past, FORECAST_INPUTS, models["scalers"]["forecast"])[None]
    values = np.clip(models["forecast"].predict(x)[0], 0, None) * site.capacity_kw
    times = pd.date_range(past.index[-1], periods=HORIZON + 1, freq=f"{STEP_MINUTES}min")[1:]
    return pd.Series(values, index=times, name="forecast_kw")


def status(result, now):
    """A plain summary of the situation at `now`, using only readings up to then."""
    table, rules = result["table"].loc[:now], result["rules"]
    row = table.iloc[-1]
    if pd.isna(row["state"]):
        if pd.isna(row["irradiance"]) or pd.isna(row["target"]):
            reason = "A sunlight or power reading is missing at this time."
        elif row["irradiance"] < WARNING_MIN_WM2:
            reason = (f"Sunlight is {row['irradiance']:.0f} W/m². Below {WARNING_MIN_WM2} W/m², small "
                      "differences look large, so no warning is given. This is normal at night.")
        else:
            reason = "A full hour of readings is needed first."
        return {"state": None, "label": "Not assessed", "reason": reason, "minutes": 0}

    state = int(row["state"])
    today = table[(table.index.date == row.name.date()) & table["state"].notna()]
    above = today["above"].to_numpy() > 0
    run = 0
    if state:
        # Start of the current abnormal spell, allowing single better readings inside it.
        good = np.flatnonzero(~above)
        pairs = good[1:][np.diff(good) == 1]
        first = pairs[-1] + 1 if len(pairs) else 0
        first += int(np.argmax(above[first:])) if above[first:].any() else 0
        run = int((row.name - today.index[first]).total_seconds() / 60) + STEP_MINUTES
    recent = today[today.index > row.name - pd.Timedelta(minutes=rules["look_back"] * STEP_MINUTES)]
    count = int(recent["above"].sum())
    facts = (f"Power is {row['loss'] * 100:.0f}% below the expected level right now, and "
             f"{row['recent_loss'] * 100:.0f}% below it over the last {rules['look_back'] * STEP_MINUTES} "
             f"minutes. The usual limit in this sunlight is {row['limit'] * 100:.1f}%. "
             f"{count} of the last {len(recent)} readings passed their limit.")
    cloud = (" Clouds alone should not cause this, because the expected level is worked out from the "
             "sunlight measured at the panels.")
    reason = {
        0: "Power is within the usual range for the sunlight measured at the panels.",
        1: facts + f" An alarm needs {rules['needed']} of {rules['look_back']}, so this may still be brief.",
        2: facts + cloud, 3: facts + cloud}[state]
    return {"state": state, "label": STATES[state], "reason": reason, "minutes": run}


def daily_summary(result):
    """One row per day: energy, loss and the worst warning."""
    t = result["table"]
    used = t[t["state"].notna()]
    hours = STEP_MINUTES / 60
    rows = []
    for day, g in used.groupby(used.index.date):
        expected = g["expected_kw"].sum()
        alarms = g.index[g["alarm"].astype(bool)]
        rows.append({"Day": pd.Timestamp(day), "Loss (%)": (1 - g["power_kw"].sum() / expected) * 100,
                     "Energy below expected (kWh)": (expected - g["power_kw"].sum()) * hours,
                     "Worst state": STATES[int(g["state"].max())],
                     "First alarm": alarms[0].strftime("%H:%M") if len(alarms) else "None",
                     "Time in alarm (min)": len(alarms) * STEP_MINUTES})
    return pd.DataFrame(rows)
