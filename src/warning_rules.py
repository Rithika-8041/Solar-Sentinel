"""Turn 'expected power' and 'actual power' into one of four clear states."""
from datetime import timedelta, timezone

import numpy as np
import pandas as pd

from config import (FALSE_ALARM_WEIGHT, HIGH_LOSS, PRACTICE_LOSS, SEVERE_LOSS, STEP_MINUTES,
                    SUNLIGHT_LEVELS, WARNING_MIN_WM2)

STATES = ["Normal", "Monitor", "Potential underperformance", "High underperformance"]
QUANTILES = (0.95, 0.975, 0.99)
# (look back over this many readings, this many of them must be above the limit)
PERSISTENCE = ((3, 3), (6, 5), (6, 6), (12, 9), (12, 11))


def loss_share(expected, actual):
    """0.20 means 20% less power than expected. Negative means more than expected."""
    return 1 - actual / np.maximum(expected, 0.02)


def fit_limits(irradiance, expected, actual, quantile):
    """The largest loss that is still usual, for each sunlight level, from HEALTHY data."""
    loss = loss_share(expected, actual)
    use = irradiance >= WARNING_MIN_WM2
    overall = np.quantile(loss[use], quantile)
    limits = []
    for low, high in zip(SUNLIGHT_LEVELS, SUNLIGHT_LEVELS[1:]):
        level = (irradiance >= low) & (irradiance < high)
        limits.append(np.quantile(loss[level], quantile) if level.sum() >= 200 else overall)
    return [float(max(limit, 0.01)) for limit in limits]


def assess(time, irradiance, expected, actual, settings, utc_offset):
    """Return one row per usable reading, with its loss, limit and warning state.

    Only present and past readings are used, so this would work on live data.
    """
    index = pd.to_datetime(time, unit="s", utc=True).tz_convert(
        timezone(timedelta(hours=utc_offset)))
    df = pd.DataFrame({"irradiance": irradiance, "expected": expected, "actual": actual}, index=index)
    df = df[df["irradiance"] >= WARNING_MIN_WM2].sort_index()
    df["loss"] = loss_share(df["expected"], df["actual"])
    level = np.digitize(df["irradiance"], SUNLIGHT_LEVELS[1:-1])
    df["limit"] = np.asarray(settings["limits"])[level]
    df["above"] = (df["loss"] > df["limit"]).astype(float)

    # Look back over a fixed time, and start afresh every morning.
    window = f"{settings['look_back'] * STEP_MINUTES}min"
    recent = df.groupby(df.index.date)[["above", "expected", "actual"]].rolling(window).sum()
    recent.index = recent.index.get_level_values(-1)
    sustained = (recent["above"] >= settings["needed"]).to_numpy()
    df["recent_loss"] = loss_share(recent["expected"], recent["actual"]).to_numpy()

    # A very large loss should not have to wait for the full look-back time.
    short = df.groupby(df.index.date)[["above", "expected", "actual"]].rolling(f"{3 * STEP_MINUTES}min").sum()
    severe = ((short["above"] >= 3) & (loss_share(short["expected"], short["actual"]) >= SEVERE_LOSS)).to_numpy()

    df["state"] = 0
    df.loc[df["above"] > 0, "state"] = 1
    df.loc[sustained, "state"] = 2
    df.loc[sustained & (df["recent_loss"] >= HIGH_LOSS), "state"] = 3
    df.loc[severe, "state"] = 3
    df["alarm"] = df["state"] >= 2
    return df


def alarm_days(result):
    """Share of days with at least one alarm."""
    return float(result["alarm"].groupby(result.index.date).any().mean())


def tune_rules(time, irradiance, expected, actual, utc_offset):
    """Find the settings that notice most practice losses without crying wolf in 2017."""
    rows = []
    for quantile in QUANTILES:
        limits = fit_limits(irradiance, expected, actual, quantile)
        for look_back, needed in PERSISTENCE:
            settings = {"quantile": quantile, "limits": limits, "look_back": look_back, "needed": needed}
            healthy = assess(time, irradiance, expected, actual, settings, utc_offset)
            practice = assess(time, irradiance, expected, actual * (1 - PRACTICE_LOSS), settings, utc_offset)
            rows.append(settings | {"false_alarm_days": alarm_days(healthy),
                                    "practice_found": alarm_days(practice)})
    table = pd.DataFrame(rows)
    table["balance"] = table["practice_found"] - FALSE_ALARM_WEIGHT * table["false_alarm_days"]
    best = table.sort_values(["balance", "needed"], ascending=[False, True]).iloc[0]
    return rows[best.name], table.drop(columns="limits")
