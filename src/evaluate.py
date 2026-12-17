"""Phase 5: final exam on 2018, a real slow decline, and an independent plant.

Run from the project folder:   python src/evaluate.py

All warning rules are set on healthy 2017 data. Once you have seen these
results, do not change the models or rules and run again: that would turn the
final exam into practice.
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (CASE_STUDY, FORECAST_INPUTS, LABEL_MARGIN_MINUTES, NIST, PREPROCESSING_DIR,
                    PROCESSED, REUNION, REUNION_START_UP_END, ROOT, STEP_MINUTES, WARNING_INPUTS,
                    WARNING_MIN_WM2)
from model_builder import no_change, predict_linear, sun_adjusted, sunlight_features
from warning_rules import STATES, alarm_days, assess, fit_limits, tune_rules

MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
BLUE, ORANGE, GREY, INK, MUTED, GRID = "#257de0", "#f47230", "#b8b8b8", "#191919", "#666666", "#e3e3e3"
NIST_OFFSET, REUNION_OFFSET = -5, 4       # hours from UTC
NETWORK, FORMULA = "Network", "Sunlight formula"

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "lines.linewidth": 2, "legend.frameon": False,
})


def heading(text):
    print(f"\n{'=' * 74}\n{text}\n{'=' * 74}", flush=True)


def load(filename, prefix):
    with np.load(PROCESSED / filename) as data:
        return {k[len(prefix) + 1:]: data[k] for k in data.files if k.startswith(prefix + "_")}


def score(actual, predicted):
    actual, predicted = np.asarray(actual, "float64"), np.asarray(predicted, "float64")
    error = predicted - actual
    return {"MAE_%": np.abs(error).mean() * 100, "RMSE_%": np.sqrt((error ** 2).mean()) * 100,
            "R2": 1 - (error ** 2).sum() / ((actual - actual.mean()) ** 2).sum(),
            "bias_%": error.mean() * 100}


def show(rows, digits=3):
    print(pd.DataFrame(rows).T.round(digits).to_string())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    plt.close(fig)


# ---------- Predictions ----------
def expected_power(data, models):
    """What the network and the simple formula each think a healthy system should make."""
    network = models["warning"].predict(data["x"], batch_size=4096, verbose=0)[:, 0]
    formula = models["warning_simple"]["sunlight_formula"].predict(
        sunlight_features(data["irradiance"], data["panel_temp"]))
    return {NETWORK: np.clip(network, 0, None), FORMULA: np.clip(formula, 0, None)}


def forecasts(data, models, site):
    network = models["forecast"].predict(data["x"], batch_size=4096, verbose=0)
    return {"No change": no_change(data["power_now"]),
            "No change, sun-adjusted": sun_adjusted(data["power_now"], data["time"], site),
            "Linear regression": np.clip(predict_linear(
                models["forecast_simple"]["linear_regression"], data["x"]), 0, None),
            NETWORK: np.clip(network, 0, None)}


# ---------- Section 1 and 2: the 2018 exam ----------
def exam_2018(models, scalers, results):
    heading("1. FINAL EXAM, NIST 2018: how accurate are the models?")
    data = load("nist_sequences.npz", "test_forecast")
    predicted = forecasts(data, models, NIST)
    print("Forecast model, all 2018 days (errors are % of rated power):")
    results["forecast_2018"] = {n: score(data["y"], p) for n, p in predicted.items()}
    show(results["forecast_2018"])
    print("\nForecast model, healthy 2018 days only:")
    h = data["healthy"]
    results["forecast_2018_healthy"] = {n: score(data["y"][h], p[h]) for n, p in predicted.items()}
    show(results["forecast_2018_healthy"])
    steps = [1, 3, 6, 9, 12]
    ahead = pd.DataFrame({n: [np.abs(p[:, s - 1] - data["y"][:, s - 1]).mean() * 100 for s in steps]
                          for n, p in predicted.items()}, index=[s * STEP_MINUTES for s in steps])
    print("\nAverage error by minutes ahead, all days:")
    print(ahead.round(2).to_string())

    data = load("nist_sequences.npz", "test_warning")
    expected = expected_power(data, models)
    h = data["healthy"]
    print("\nWarning model, healthy 2018 days (it predicts HEALTHY power, so faults are not its errors):")
    results["warning_2018_healthy"] = {n: score(data["y"][h], p[h]) for n, p in expected.items()}
    show(results["warning_2018_healthy"])

    heading("2. NIST 2018: does accuracy change with the weather? (healthy days)")
    sun_spread = scalers["warning"].scale_[WARNING_INPUTS.index("irradiance")]
    changing = data["x"][:, :, WARNING_INPUTS.index("irradiance")].std(axis=1) * sun_spread > 100
    groups = {"Weak sun, under 200": data["irradiance"] < 200,
              "Medium sun, 200-600": (data["irradiance"] >= 200) & (data["irradiance"] < 600),
              "Strong sun, over 600": data["irradiance"] >= 600,
              "Steady past hour": ~changing, "Changing clouds": changing,
              "Panels under 10 C": data["panel_temp"] < 10, "Panels over 45 C": data["panel_temp"] > 45}
    conditions = pd.DataFrame({group: {"sequences": int((mask & h).sum())} | {
        n: np.abs(p - data["y"])[mask & h].mean() * 100 for n, p in expected.items()}
        for group, mask in groups.items()}).T
    conditions["sequences"] = conditions["sequences"].astype(int)
    print("Average error, % of rated power:")
    print(conditions.round(2).to_string())
    results["conditions_2018"] = conditions.to_dict("index")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, color in [("No change, sun-adjusted", GREY), (NETWORK, BLUE)]:
        axes[0].plot(ahead.index, ahead[name], marker="o", markersize=6, color=color, label=name)
    axes[0].set(title="Forecast error on 2018", xlabel="Minutes ahead", xticks=list(ahead.index),
                ylabel="Average error, % of rated power", ylim=(0, None))
    axes[0].legend()
    errors = (expected[NETWORK] - data["y"])[h] * 100
    axes[1].hist(np.clip(errors, -10, 10), bins=80, color=BLUE)
    axes[1].set(title="Warning model errors, healthy 2018 days", ylabel="Sequences",
                xlabel="Model minus actual, % of rated power (ends include anything beyond ±10)")
    save(fig, "09_test_2018.png")
    return data, expected


# ---------- Section 3: the rules ----------
def set_rules(models, results):
    heading("3. WARNING RULES, set on healthy 2017 data only")
    data = load("nist_sequences.npz", "validation_warning")
    expected = expected_power(data, models)
    h = data["healthy"]
    rules = {}
    for name, p in expected.items():
        rules[name], table = tune_rules(data["time"][h], data["irradiance"][h], p[h], data["y"][h], NIST_OFFSET)
        row = table[(table["quantile"] == rules[name]["quantile"])
                    & (table["look_back"] == rules[name]["look_back"])
                    & (table["needed"] == rules[name]["needed"])].iloc[0]
        rules[name] |= {"false_alarm_days_2017": float(row["false_alarm_days"]),
                        "practice_found_2017": float(row["practice_found"])}
        limits = ", ".join(f"{x * 100:.1f}%" for x in rules[name]["limits"])
        print(f"{name}: warn when {rules[name]['needed']} of the last {rules[name]['look_back']} readings "
              f"lose more than the limit\n  limits from weak to strong sun: {limits}\n"
              f"  healthy 2017 days with a false alarm: {row['false_alarm_days'] * 100:.1f}%   "
              f"days noticed with a simulated 10% loss: {row['practice_found'] * 100:.1f}%")
    results["rules"] = rules
    return rules


# ---------- Section 4 and 5: NIST warnings ----------
def nist_warnings(test, expected, rules, models, results):
    heading("4. NIST 2018: warnings on days the rules have never seen")
    results["nist_2018_warnings"] = {}
    for name, p in expected.items():
        r = assess(test["time"], test["irradiance"], p, test["y"], rules[name], NIST_OFFSET)
        day = r.index.date
        ratio = r["actual"].groupby(day).sum() / (r["irradiance"].groupby(day).sum() / 1000)
        alarm = r["alarm"].groupby(day).any()
        low = ratio < 0.70
        out = {"low_output_days": int(low.sum()), "flagged": int(alarm[low].sum()),
               "other_days": int((~low).sum()), "alarms_on_other_days": int(alarm[~low].sum())}
        results["nist_2018_warnings"][name] = out
        print(f"{name}: flagged {out['flagged']} of {out['low_output_days']} low-output days; "
              f"alarms on {out['alarms_on_other_days']} of {out['other_days']} other days")
    print("Low output = under 0.70 of rated performance. This is a rule of thumb, not a verified fault label.")

    heading(f"5. CASE STUDY: the slow decline of April 2016 ({CASE_STUDY[0]} to {CASE_STUDY[1]})")
    print("This period was not used for training, but we chose it because we had seen the decline.")
    data = load("nist_sequences.npz", "train_warning")
    p = expected_power(data, models)[NETWORK]
    r = assess(data["time"], data["irradiance"], p, data["y"], rules[NETWORK], NIST_OFFSET)
    r = r.loc["2016-04-10":"2016-05-06"]
    rows = {}
    for day, g in r.groupby(r.index.strftime("%Y-%m-%d")):
        alarms = g.index[g["alarm"]]
        rows[day] = {"loss_%": round(float(1 - g["actual"].sum() / g["expected"].sum()) * 100, 1),
                     "worst_state": STATES[g["state"].max()],
                     "first_alarm": alarms[0].strftime("%H:%M") if len(alarms) else "-"}
    table = pd.DataFrame(rows).T
    table["loss_%"] = table["loss_%"].astype(float)
    print(table.to_string())
    results["april_2016"] = table.to_dict("index")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    warned = table["worst_state"].isin(STATES[2:])
    x = pd.to_datetime(table.index)
    for mask, color, label in [(~warned, GREY, "No alarm"), (warned, ORANGE, "Alarm raised")]:
        ax.bar(x[mask], table["loss_%"][mask], width=0.6, color=color, label=label)
    ax.set(title="NIST, April-May 2016: power lost compared with the model's expectation",
           ylabel="Daily loss, %")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="x", visible=False)
    ax.legend()
    save(fig, "10_april_2016_replay.png")


# ---------- Section 6 to 8: the independent plant ----------
def edge_mask(r):
    """True for unshaded readings within 15 minutes of a shaded one (not scored)."""
    shaded = r.index[r["fault"] > 0]
    if shaded.empty:
        return np.zeros(len(r), bool)
    stamp = r.index.tz_convert("UTC").tz_localize(None).to_numpy().astype("datetime64[s]").astype("int64")
    marks = np.sort(stamp[(r["fault"] > 0).to_numpy()])
    place = np.searchsorted(marks, stamp)
    before = np.abs(stamp - marks[np.clip(place - 1, 0, len(marks) - 1)])
    after = np.abs(marks[np.clip(place, 0, len(marks) - 1)] - stamp)
    return (np.minimum(before, after) <= LABEL_MARGIN_MINUTES * 60) & (r["fault"] == 0).to_numpy()


def detection(r):
    """Compare alarms with the real shading labels."""
    r = r[r["fault"].notna()]
    r = r[~edge_mask(r)]
    shaded, alarm = r["fault"] > 0, r["alarm"]
    tp, fp = int((shaded & alarm).sum()), int((~shaded & alarm).sum())
    fn, tn = int((shaded & ~alarm).sum()), int((~shaded & ~alarm).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    day = r.index.date
    shaded_days = shaded.groupby(day).any()
    caught = (shaded & alarm).groupby(day).any()[shaded_days]
    delays = []
    for _, g in r[shaded].groupby(r.index[shaded].date):
        if g["alarm"].any():
            delays.append((g.index[g["alarm"]][0] - g.index[0]).total_seconds() / 60)
    other = alarm.groupby(day).any()[~shaded_days]
    return {"precision": precision, "recall": recall,
            "F1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan"),
            "false_alarm_rate": fp / (fp + tn), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "shaded_days": int(shaded_days.sum()), "shaded_days_caught": int(caught.sum()),
            "median_delay_min": float(np.median(delays)) if delays else float("nan"),
            "other_days": int(len(other)), "other_days_with_alarm": int(other.sum())}


def independent_plant(models, rules, results):
    heading("6. INDEPENDENT PLANT, La Reunion: accuracy without any retraining")
    data = {inv: load("reunion_sequences.npz", f"{inv}_warning") for inv in ("inv1", "inv2")}
    expected = {inv: expected_power(d, models) for inv, d in data.items()}
    end = pd.Timestamp(REUNION_START_UP_END, tz="Etc/GMT-4") + pd.Timedelta(days=1)
    start_up = {inv: d["time"] < end.timestamp() for inv, d in data.items()}
    print("Warning model on inverter 2 (never shaded), as trained:")
    show({n: score(data["inv2"]["y"], p) for n, p in expected["inv2"].items()})
    results["reunion_accuracy"] = {n: score(data["inv2"]["y"], p) for n, p in expected["inv2"].items()}

    f = load("reunion_sequences.npz", "inv2_forecast")
    results["reunion_forecast"] = {n: score(f["y"], p) for n, p in forecasts(f, models, REUNION).items()}
    print("\nForecast model on inverter 2, as trained:")
    show(results["reunion_forecast"])

    heading("7. La Reunion: can it find the real shading? (scored from 1 February 2022)")
    print("A = exactly as trained on NIST\n"
          "B = expected power multiplied by one number, learned from the unshaded start-up months\n"
          "C = B, plus limits learned from the same start-up months\n"
          f"Start-up months end on {REUNION_START_UP_END}, before any labelled shading, and are not scored.\n")
    rows, kept, factors = {}, {}, {}
    for name in (NETWORK, FORMULA):
        for mode in "ABC":
            assessed = {}
            for inv, d in data.items():
                p, settings = expected[inv][name], dict(rules[name])
                s = start_up[inv]
                bright = s & (d["irradiance"] >= WARNING_MIN_WM2)
                factor = float(d["y"][bright].sum() / p[bright].sum())
                factors[f"{name} {inv}"] = factor
                if mode != "A":
                    p = p * factor
                if mode == "C":
                    settings["limits"] = fit_limits(d["irradiance"][s], p[s], d["y"][s], settings["quantile"])
                later = ~s
                r = assess(d["time"][later], d["irradiance"][later], p[later], d["y"][later],
                           settings, REUNION_OFFSET)
                fault = pd.Series(d["fault"][later], index=pd.to_datetime(
                    d["time"][later], unit="s", utc=True).tz_convert("Etc/GMT-4"))
                r["fault"] = fault.reindex(r.index)
                assessed[inv] = r
            rows[f"{name}, {mode}"] = detection(assessed["inv1"]) | {
                "inv2_days_with_alarm_%": alarm_days(assessed["inv2"]) * 100}
            kept[f"{name}, {mode}"] = assessed["inv1"]
    table = pd.DataFrame(rows).T
    print(table[["precision", "recall", "F1", "false_alarm_rate", "median_delay_min"]].astype(float).round(3).to_string())
    print("\nReadings (confusion matrix):")
    print(table[["TP", "FP", "FN", "TN"]].astype(int).to_string())
    print("\nWhole days:")
    days = table[["shaded_days", "shaded_days_caught", "other_days", "other_days_with_alarm"]].astype(int)
    days["inv2_days_with_alarm_%"] = table["inv2_days_with_alarm_%"].astype(float).round(1)
    print(days.to_string())
    print("\nB multiplies expected power by:", ", ".join(f"{k} {v:.3f}" for k, v in factors.items()))
    results["reunion_detection"], results["reunion_factors"] = rows, factors

    heading("8. La Reunion: network with B, by type of shading")
    r = kept[f"{NETWORK}, B"]
    names = {1.0: "Whole array", 2.1: "1 module", 2.2: "2 modules", 2.3: "3 modules",
             3.1: "1/3 of a module", 3.2: "2/3 of a module", 4.0: "Intermittent"}
    s = r[r["fault"] > 0]
    by_type = pd.DataFrame({
        "readings": s.groupby("fault").size(),
        "days": s.groupby("fault").apply(lambda g: len(set(g.index.date))),
        "average_loss_%": s.groupby("fault")["loss"].mean() * 100,
        "readings_flagged_%": s.groupby("fault")["alarm"].mean() * 100})
    by_type.index = [names.get(round(float(code), 1), str(code)) for code in by_type.index]
    print(by_type.round(1).to_string())
    results["reunion_by_type"] = by_type.to_dict("index")

    charts_reunion(table, kept)


def charts_reunion(table, kept):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    position = np.arange(len(table))
    ax.bar(position - 0.17, table["precision"].astype(float) * 100, width=0.3, color=BLUE,
           label="Precision: alarms that were real")
    ax.bar(position + 0.17, table["recall"].astype(float) * 100, width=0.3, color=ORANGE,
           label="Recall: shading that was flagged")
    ax.set(title="La Réunion: finding real shading", ylabel="%", ylim=(0, 118), yticks=range(0, 101, 20),
           xticks=position, xticklabels=[n.replace(", ", "\n") for n in table.index])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2)
    save(fig, "11_reunion_detection.png")

    r = kept[f"{NETWORK}, B"]
    available = set(r.index[r["fault"] > 0].strftime("%Y-%m-%d"))
    if not available:
        return
    day = "2022-02-09" if "2022-02-09" in available else sorted(available)[0]
    d = r.loc[day].resample("5min").asfreq()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    shaded = d.index[d["fault"] > 0]
    ax.axvspan(shaded[0], shaded[-1], color="#efefef", zorder=0, label="Labelled as shaded")
    ax.plot(d.index, d["expected"] * REUNION["capacity_kw"], color=BLUE, label="Expected (network, B)")
    ax.plot(d.index, d["actual"] * REUNION["capacity_kw"], color=ORANGE, label="Actual, inverter 1")
    alarms = d.index[d["alarm"].fillna(False).astype(bool)]
    top = np.nanmax(d[["expected", "actual"]].to_numpy()) * REUNION["capacity_kw"]
    ax.plot(alarms, np.full(len(alarms), top * 1.08), "s", color="#dc3c3d", markersize=4, label="Alarm on")
    ax.set(title=f"La Réunion, {day}", ylabel="Power, kW", ylim=(0, top * 1.35))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=r.index.tz))
    ax.legend(ncol=2, loc="upper right")
    save(fig, "12_reunion_day.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    models = {"warning": keras.saving.load_model(MODELS / "best_warning.keras"),
              "forecast": keras.saving.load_model(MODELS / "best_forecast.keras"),
              "warning_simple": joblib.load(MODELS / "warning_baselines.joblib"),
              "forecast_simple": joblib.load(MODELS / "forecast_baselines.joblib")}
    saved = joblib.load(PREPROCESSING_DIR / "preprocessing.joblib")
    if saved["warning_inputs"] != WARNING_INPUTS or saved["forecast_inputs"] != FORECAST_INPUTS:
        raise ValueError("The models and preprocessing do not match. Run prepare_data.py and train_models.py again.")
    print(f"Networks: warning = {models['warning'].name.upper()}, forecast = {models['forecast'].name.upper()}")

    results = {}
    test, expected = exam_2018(models, saved["scalers"], results)
    rules = set_rules(models, results)
    nist_warnings(test, expected, rules, models, results)
    independent_plant(models, rules, results)

    (MODELS / "warning_rules.json").write_text(json.dumps(rules, indent=2))
    (ROOT / "reports" / "evaluation_results.json").write_text(json.dumps(results, indent=2, default=float))
    print("\nSaved models/warning_rules.json, reports/evaluation_results.json and charts 09 to 12.")
    print("\nDone.")


if __name__ == "__main__":
    main()
