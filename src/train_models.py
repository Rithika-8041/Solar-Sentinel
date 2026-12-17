"""Phase 4: train and compare the baselines, LSTM and GRU.

In Colab this is run by notebooks/03_model_training.ipynb.
Only 2015-2016 (training) and 2017 (validation) are loaded. 2018 stays unopened.
"""
import argparse
import json
import os
import shutil
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from config import HORIZON, PROCESSED, ROOT, STEP_MINUTES
from model_builder import (build_network, fit_linear, no_change, predict_linear, sun_adjusted,
                           sunlight_features)

MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
COLORS = {"lstm": "#257de0", "gru": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "lines.linewidth": 2, "legend.frameon": False,
})


def heading(text):
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}", flush=True)


def load(split, task):
    """Healthy sequences only, for 'train' or 'validation'."""
    if split not in ("train", "validation"):
        raise ValueError("The test year must not be opened during training")
    prefix = f"{split}_{task}_"
    with np.load(PROCESSED / "nist_sequences.npz") as data:
        out = {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix)}
    healthy = out.pop("healthy")
    return {key: value[healthy] for key, value in out.items()}


def score(actual, predicted):
    """MAE and RMSE in % of rated power, and R2 (1 = perfect, 0 = no better than the average)."""
    actual, predicted = np.asarray(actual, "float64"), np.asarray(predicted, "float64")
    error = predicted - actual
    return {"MAE_%": float(np.abs(error).mean() * 100),
            "RMSE_%": float(np.sqrt((error ** 2).mean()) * 100),
            "R2": float(1 - (error ** 2).sum() / ((actual - actual.mean()) ** 2).sum())}


def train_network(kind, task, seed, train, valid, epochs):
    keras.utils.set_random_seed(seed)
    outputs = 1 if train["y"].ndim == 1 else train["y"].shape[1]
    model = build_network(kind, train["x"].shape[1:], outputs)
    path = MODELS / "runs" / f"{task}_{kind}_seed{seed}.keras"
    path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        # Keep the version that did best on 2017, not simply the last one.
        keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
    ]
    start = time.time()
    history = model.fit(train["x"], train["y"], validation_data=(valid["x"], valid["y"]),
                        epochs=epochs, batch_size=256, verbose=0, callbacks=callbacks)
    predicted = model.predict(valid["x"], batch_size=2048, verbose=0)
    predicted = np.clip(predicted.reshape(valid["y"].shape), 0, None)
    result = score(valid["y"], predicted)
    best = int(np.argmin(history.history["val_loss"])) + 1
    print(f"  {kind.upper():<5} run {seed}: MAE {result['MAE_%']:.3f}%   best epoch {best} of "
          f"{len(history.history['loss'])}   {time.time() - start:.0f} s", flush=True)
    return {"result": result, "predicted": predicted, "path": path, "parameters": model.count_params(),
            "history": {k: [float(v) for v in history.history[k]] for k in ("loss", "val_loss")}}


def baselines(task, train, valid):
    """Predictions for 2017 from each simple method, plus the fitted ones to save."""
    regression = fit_linear(train["x"], train["y"])
    fitted = {"linear_regression": regression}
    out = {"Linear regression": predict_linear(regression, valid["x"])}
    if task == "forecast":
        out = {"No change": no_change(valid["power_now"]),
               "No change, sun-adjusted": sun_adjusted(valid["power_now"], valid["time"]), **out}
    else:
        formula = LinearRegression().fit(
            sunlight_features(train["irradiance"], train["panel_temp"]), train["y"])
        fitted["sunlight_formula"] = formula
        out = {"Sunlight formula": formula.predict(
            sunlight_features(valid["irradiance"], valid["panel_temp"])), **out}
    joblib.dump(fitted, MODELS / f"{task}_baselines.joblib")
    return {name: np.clip(value, 0, None) for name, value in out.items()}


def run_task(task, title, seeds, epochs):
    heading(title)
    train, valid = load("train", task), load("validation", task)
    print(f"Training sequences: {len(train['y']):,}   validation sequences: {len(valid['y']):,}")
    simple = baselines(task, train, valid)
    rows = {name: score(valid["y"], p) | {"MAE_spread": 0.0} for name, p in simple.items()}

    runs = {kind: [train_network(kind, task, s, train, valid, epochs) for s in seeds]
            for kind in ("lstm", "gru")}
    for kind, items in runs.items():
        table = pd.DataFrame([r["result"] for r in items])
        rows[kind.upper()] = table.mean().to_dict() | {"MAE_spread": float(table["MAE_%"].std(ddof=0))}

    table = pd.DataFrame(rows).T[["MAE_%", "MAE_spread", "RMSE_%", "R2"]]
    print("\nResults on 2017 (errors are % of rated power, lower is better):")
    print(table.round(3).to_string())

    # Choose the network. If the gap is within run-to-run noise, take the smaller GRU.
    gap = abs(rows["LSTM"]["MAE_%"] - rows["GRU"]["MAE_%"])
    noise = max(rows["LSTM"]["MAE_spread"], rows["GRU"]["MAE_spread"])
    tie = bool(gap <= noise)
    chosen = "gru" if tie or rows["GRU"]["MAE_%"] < rows["LSTM"]["MAE_%"] else "lstm"
    best_run = min(runs[chosen], key=lambda r: r["result"]["MAE_%"])
    shutil.copy(best_run["path"], MODELS / f"best_{task}.keras")
    best_simple = min(simple, key=lambda n: rows[n]["MAE_%"])
    gain = (1 - rows[chosen.upper()]["MAE_%"] / rows[best_simple]["MAE_%"]) * 100
    print(f"\nChosen network: {chosen.upper()}" + (" (a tie, so the smaller one)" if tie else ""))
    print(f"Compared with the best simple method ({best_simple}): {gain:+.1f}% "
          f"({'better' if gain > 0 else 'WORSE'})")

    if task == "forecast":
        steps = [1, 3, 6, 9, 12]
        ahead = {name: [score(valid["y"][:, s - 1], p[:, s - 1])["MAE_%"] for s in steps]
                 for name, p in {**simple, chosen.upper(): best_run["predicted"]}.items()}
        print("\nMAE by minutes ahead:")
        print(pd.DataFrame(ahead, index=[s * STEP_MINUTES for s in steps]).round(2).to_string())
    return {"table": table, "runs": runs, "valid": valid, "chosen": chosen, "best_run": best_run,
            "best_simple": best_simple, "gain_%": gain, "tie": tie, "simple": simple,
            "parameters": {k: r[0]["parameters"] for k, r in runs.items()}}


def chart_loss(results):
    fig, axes = plt.subplots(len(results), 2, figsize=(10, 7), squeeze=False)
    for row, (task, r) in zip(axes, results.items()):
        for ax, kind in zip(row, ("lstm", "gru")):
            history = r["runs"][kind][0]["history"]
            epochs = range(1, len(history["loss"]) + 1)
            ax.plot(epochs, history["loss"], color="#257de0", label="Training (2015-2016)")
            ax.plot(epochs, history["val_loss"], color="#f47230", label="Validation (2017)")
            ax.set(title=f"{task.capitalize()} model, {kind.upper()}", xlabel="Epoch",
                   ylabel="Loss (log scale)", yscale="log")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "06_training_loss.png")
    plt.close(fig)


def chart_comparison(results):
    fig, axes = plt.subplots(1, len(results), figsize=(11, 3.8), squeeze=False)
    for ax, (task, r) in zip(axes[0], results.items()):
        values = r["table"]["MAE_%"].sort_values(ascending=False)
        colors = ["#257de0" if n in ("LSTM", "GRU") else "#b8b8b8" for n in values.index]
        ax.barh(values.index, values, height=0.5, color=colors)
        for y, value in enumerate(values):
            ax.annotate(f"{value:.2f}", (value, y), xytext=(4, 0), textcoords="offset points", va="center")
        ax.grid(axis="y", visible=False)
        ax.set(title=f"{task.capitalize()} model", xlabel="Average error on 2017, % of rated power",
               xlim=(0, values.max() * 1.15))
        ax.tick_params(axis="y", length=0, labelcolor=INK)
    fig.suptitle("Blue: neural networks   Grey: simple methods", x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "07_model_comparison.png")
    plt.close(fig)


def chart_days(results):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5))
    for ax, (task, r) in zip(axes, results.items()):
        when = pd.to_datetime(r["valid"]["time"], unit="s", utc=True).tz_convert("Etc/GMT+5")
        y, p = r["valid"]["y"], r["best_run"]["predicted"]
        label = "Model"
        if task == "forecast":        # compare the 60-minute-ahead value with what happened
            y, p, when = y[:, -1], p[:, -1], when + pd.Timedelta(minutes=HORIZON * STEP_MINUTES)
            label = "Forecast made 60 minutes earlier"
        data = pd.DataFrame({"Actual": y * 100, label: p * 100}, index=when).loc["2017-09-18":"2017-09-22"]
        data = data.resample("5min").asfreq()
        ax.plot(data.index, data["Actual"], color="#257de0", label="Actual")
        ax.plot(data.index, data[label], color="#f47230", label=label, linewidth=1.5)
        ax.set(title=f"{task.capitalize()} model ({r['chosen'].upper()}), 18-22 September 2017",
               ylabel="Power, % of rated", ylim=(0, 115))
        ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "08_actual_vs_predicted.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3, help="repeats of each network")
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    for folder in (MODELS, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)

    seeds = range(1, args.runs + 1)
    results = {
        "warning": run_task("warning", "1. Warning model: power a healthy system should make now",
                            seeds, args.epochs),
        "forecast": run_task("forecast", "2. Forecast model: power over the next 60 minutes",
                             seeds, args.epochs),
    }
    chart_loss(results)
    chart_comparison(results)
    chart_days(results)

    summary = {task: {"chosen": r["chosen"], "tie": r["tie"], "best_simple": r["best_simple"],
                      "gain_%": r["gain_%"], "parameters": r["parameters"],
                      "validation_2017": r["table"].to_dict("index"),
                      "history": {k: [x["history"] for x in v] for k, v in r["runs"].items()}}
               for task, r in results.items()}
    summary["versions"] = {"keras": keras.__version__, "backend": keras.backend.backend()}
    (REPORTS / "training_results.json").write_text(json.dumps(summary, indent=2))
    shutil.rmtree(MODELS / "runs")      # only the two chosen models are kept
    heading("Saved")
    for path in sorted([*MODELS.glob("best_*.keras"), *MODELS.glob("*.joblib"),
                        REPORTS / "training_results.json", *FIGURES.glob("0[678]_*.png")]):
        print(f"  {path.relative_to(ROOT)}  ({path.stat().st_size / 1024:,.0f} KB)")
    print("\nDone.")


if __name__ == "__main__":
    main()
