"""Phase 3: build and check the sequences the models learn from.

Run from the project folder:   python src/prepare_data.py
"""
import joblib
import numpy as np

from config import (CASE_STUDY, FORECAST_INPUTS, HISTORY, HORIZON, NIST, PREPROCESSING_DIR,
                    PROCESSED, REUNION, SPLITS, WARNING_INPUTS)
from data_loader import load_nist, load_reunion
from preprocessing import add_features, apply_scaler, daily_performance, fit_scaler, mark_healthy
from sequence_generator import all_healthy, forecast_windows, warning_windows


def heading(text):
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


def seconds(index):
    """Times as whole seconds since 1970, which save neatly in a .npz file."""
    return index.tz_convert("UTC").tz_localize(None).to_numpy().astype("datetime64[s]").astype("int64")


def build(df, warning_scaler, forecast_scaler):
    """Both window types for one continuous table."""
    w = warning_windows(apply_scaler(df, WARNING_INPUTS, warning_scaler), df)
    f = forecast_windows(apply_scaler(df, FORECAST_INPUTS, forecast_scaler), df)
    time = seconds(df.index)
    healthy = df["healthy"].to_numpy()
    w["healthy"] = all_healthy(healthy, w["row"], HISTORY - 1, 0)
    f["healthy"] = all_healthy(healthy, f["row"], HISTORY - 1, HORIZON)
    # Unscaled values kept for the baselines and for the warning rules.
    w["irradiance"] = df["irradiance"].to_numpy("float32")[w["row"]]
    w["panel_temp"] = df["panel_temp"].to_numpy("float32")[w["row"]]
    f["power_now"] = df["power"].to_numpy("float32")[f["row"]]
    for item in (w, f):
        item["time"] = time[item["row"]]
    return w, f


def flatten(name, windows):
    return {f"{name}_{key}": value for key, value in windows.items() if key != "row"}


def main():
    PREPROCESSING_DIR.mkdir(parents=True, exist_ok=True)
    nist = add_features(load_nist(), NIST)
    nist["healthy"] = mark_healthy(nist)
    nist.loc[CASE_STUDY[0]:CASE_STUDY[1], "healthy"] = False

    # Split by year FIRST. Each part is then processed on its own.
    parts = {name: nist[nist.index.year.isin(years)] for name, years in SPLITS.items()}

    heading("1. Healthy days used for learning")
    for name in ("train", "validation"):
        days = daily_performance(parts[name]).index
        good = parts[name][parts[name]["healthy"] & (parts[name]["irradiance"] > 50)]
        kept = good.index.strftime("%Y-%m-%d").nunique()
        print(f"{name:<11} {kept} of {len(days)} days kept")
    print(f"Also left out: {CASE_STUDY[0]} to {CASE_STUDY[1]}, saved as a case study")
    print("test        kept whole: bad days must stay in a fair final exam")

    heading("2. Scalers, learned from training years only")
    scalers = {"warning": fit_scaler(parts["train"], WARNING_INPUTS),
               "forecast": fit_scaler(parts["train"], FORECAST_INPUTS)}
    for column, mean, spread in zip(FORECAST_INPUTS, scalers["forecast"].mean_, scalers["forecast"].scale_):
        print(f"{column:<12} average {mean:8.3f}   spread {spread:8.3f}")
    joblib.dump({"scalers": scalers, "warning_inputs": WARNING_INPUTS,
                 "forecast_inputs": FORECAST_INPUTS, "history": HISTORY, "horizon": HORIZON},
                PREPROCESSING_DIR / "preprocessing.joblib")

    heading("3. NIST sequences")
    saved, ranges = {}, {}
    print(f"{'split':<12}{'warning':>10}{'healthy':>10}{'forecast':>10}{'healthy':>10}")
    for name, part in parts.items():
        w, f = build(part, scalers["warning"], scalers["forecast"])
        shown = [len(w["y"]), w["healthy"].sum(), len(f["y"]), f["healthy"].sum()]
        if name == "test":
            shown[1] = shown[3] = "hidden"
        print(f"{name:<12}" + "".join(f"{v:>10,}" if not isinstance(v, str) else f"{v:>10}" for v in shown))
        ranges[name] = (min(w["time"].min(), f["time"].min()) - (HISTORY - 1) * 300,
                        max(w["time"].max(), f["time"].max() + HORIZON * 300))
        saved |= flatten(f"{name}_warning", w) | flatten(f"{name}_forecast", f)
    np.savez_compressed(PROCESSED / "nist_sequences.npz", **saved)
    print(f"\nOne warning input:  {saved['train_warning_x'].shape[1:]} = (time steps, inputs)")
    print(f"One forecast input: {saved['train_forecast_x'].shape[1:]}, answer: {saved['train_forecast_y'].shape[1:]}")

    heading("4. La Reunion sequences (external test only)")
    raw = load_reunion()
    external = {}
    for inverter in ("inv1", "inv2"):
        table = add_features(raw, REUNION, f"{inverter}_kw")
        table["healthy"] = True          # no filtering of the external test
        w, f = build(table, scalers["warning"], scalers["forecast"])
        w["fault"] = raw["fault_code"].asfreq("5min").to_numpy("float32")[w["row"]]
        external |= flatten(f"{inverter}_warning", w) | flatten(f"{inverter}_forecast", f)
        print(f"{inverter}: {len(w['y']):,} warning and {len(f['y']):,} forecast sequences")
    np.savez_compressed(PROCESSED / "reunion_sequences.npz", **external)
    codes, counts = np.unique(external["inv1_warning_fault"], return_counts=True)
    print("Inverter 1 sequences by fault code:",
          ", ".join(f"{c:g}: {n:,}" for c, n in zip(codes, counts) if np.isfinite(c)))
    z = np.abs(external["inv1_warning_x"][:, -1, :])
    print("Share of sequences outside NIST's usual range (over 3 spreads):")
    for i, column in enumerate(WARNING_INPUTS):
        print(f"  {column:<12} {(z[:, i] > 3).mean() * 100:.2f}%")

    heading("5. Leakage checks")
    order = ["train", "validation", "test"]
    for early, late in zip(order, order[1:]):
        assert ranges[early][1] < ranges[late][0], f"{early} overlaps {late}"
        print(f"PASS  every {early} reading is earlier than every {late} reading")
    for key, value in (saved | external).items():
        if key.endswith(("_x", "_y")):
            assert np.isfinite(value).all(), f"blank value in {key}"
    print("PASS  no blank values in any sequence")
    again = fit_scaler(nist[nist.index.year <= 2016], FORECAST_INPUTS)
    assert np.allclose(again.mean_, scalers["forecast"].mean_)
    print("PASS  scalers depend only on 2015-2016")
    assert "power" not in WARNING_INPUTS
    print("PASS  the warning model never sees power")

    heading("6. A closer look: daily output ratio, 10 April to 10 May 2016")
    print(daily_performance(parts["train"]).loc["2016-04-10":"2016-05-10", "ratio"].round(2).to_string())
    print("\nDone.")


if __name__ == "__main__":
    main()
