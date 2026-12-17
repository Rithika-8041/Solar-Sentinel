"""Phase 5 follow-up: WHERE do the false alarms come from? This changes no model or rule."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import keras
import pandas as pd

from config import WARNING_MIN_WM2
from evaluate import FORMULA, MODELS, NETWORK, expected_power, load


def ratios(data, models, zone, by, healthy_only):
    """Actual power divided by expected power. 1.00 is perfect."""
    use = data["irradiance"] >= WARNING_MIN_WM2
    if healthy_only:
        use &= data["healthy"]
    time = pd.to_datetime(data["time"], unit="s", utc=True).tz_convert(zone)[use]
    df = pd.DataFrame({"actual": data["y"][use]}, index=time)
    for name, p in expected_power(data, models).items():
        df[name] = p[use]
    total = df.groupby(getattr(df.index, by)).sum()
    return pd.DataFrame({n: total["actual"] / total[n] for n in (NETWORK, FORMULA)}).round(3)


def main():
    models = {"warning": keras.saving.load_model(MODELS / "best_warning.keras"),
              "warning_simple": joblib.load(MODELS / "warning_baselines.joblib")}
    sets = [("NIST 2017, healthy days", load("nist_sequences.npz", "validation_warning"), "Etc/GMT+5", True),
            ("NIST 2018, healthy days", load("nist_sequences.npz", "test_warning"), "Etc/GMT+5", True),
            ("La Reunion, inverter 2", load("reunion_sequences.npz", "inv2_warning"), "Etc/GMT-4", False)]
    for title, data, zone, healthy in sets:
        for by in ("month", "hour"):
            print(f"\n{title}: actual / expected by {by}")
            print(ratios(data, models, zone, by, healthy).T.to_string())
    print("\nDone.")


if __name__ == "__main__":
    main()
