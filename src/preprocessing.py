"""Reusable steps that turn 5-minute tables into clean model inputs."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import DAYLIGHT_WM2, HEALTHY_DAY_RATIO, MAX_FILL_STEPS


def sun_height(index, latitude, longitude):
    """Sine of the sun's angle above the horizon: 1 overhead, 0 at the horizon, negative at night.

    Uses the standard NOAA approximation. It needs only time and place, so it is
    known in advance and means the same thing at every site.
    """
    utc = index.tz_convert("UTC") + pd.Timedelta(minutes=2.5)   # middle of each 5-minute block
    hour = utc.hour + utc.minute / 60 + utc.second / 3600
    g = 2 * np.pi / 365 * (utc.dayofyear - 1 + (hour - 12) / 24)
    equation_of_time = 229.18 * (
        0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
        - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    declination = (
        0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
        + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    solar_minutes = hour * 60 + equation_of_time + 4 * longitude
    hour_angle = np.radians(solar_minutes / 4 - 180)
    lat = np.radians(latitude)
    return np.asarray(np.sin(lat) * np.sin(declination)
                      + np.cos(lat) * np.cos(declination) * np.cos(hour_angle))


def add_features(table, site, power_column="power_kw"):
    """Return the model columns, plus 'target' (measured power, never filled in)."""
    df = table.asfreq("5min").copy()
    df["sun_height"] = sun_height(df.index, site["latitude"], site["longitude"])

    # Power as a share of capacity lets a 271 kW and a 2 kW system be compared.
    power = df[power_column] / site["capacity_kw"]
    # Loggers may stop at night. No sun means no power, so those blanks are truly 0.
    power = power.mask(power.isna() & (df["sun_height"] < 0), 0.0)
    df["target"] = power
    df["power"] = power

    # Only carry PAST readings forward. Interpolating would use a future reading.
    inputs = ["power", "irradiance", "air_temp", "panel_temp"]
    df[inputs] = df[inputs].ffill(limit=MAX_FILL_STEPS)
    return df


def daily_performance(df):
    """Daily power made, relative to rated performance in the sunlight received."""
    use = df[(df["irradiance"] > DAYLIGHT_WM2) & df["target"].notna()]
    day = use.index.strftime("%Y-%m-%d")
    out = pd.DataFrame({
        "ratio": use["target"].groupby(day).sum() / (use["irradiance"].groupby(day).sum() / 1000),
        "hours": use.groupby(day).size() / 12,
    })
    return out[out["hours"] >= 1]


def mark_healthy(df):
    """True for rows that show normal operation. Used to choose LEARNING data only."""
    day = pd.Series(df.index.strftime("%Y-%m-%d"), index=df.index)
    ratio = daily_performance(df)["ratio"]
    good_days = set(ratio.index[ratio >= HEALTHY_DAY_RATIO])
    healthy = day.isin(good_days)
    if "inverter_fault" in df:
        fault_days = set(day[df["inverter_fault"] > 0])
        healthy &= ~day.isin(fault_days)
    switched_off = (df["irradiance"] > 200) & (df["target"] < 0.01)
    return healthy & ~switched_off


def fit_scaler(train, columns):
    """Learn each column's average and spread from healthy TRAINING daylight only."""
    rows = train[train["healthy"] & (train["irradiance"] > DAYLIGHT_WM2)]
    return StandardScaler().fit(rows[columns].dropna().to_numpy())


def apply_scaler(df, columns, scaler):
    return scaler.transform(df[columns].to_numpy()).astype("float32")
