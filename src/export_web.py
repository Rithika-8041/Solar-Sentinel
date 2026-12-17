"""Write the trained models and the real April 2016 example for the web app.

Run from the project folder:   python src/export_web.py
Creates web/public/model.json and web/public/story.json. No model is changed.
"""
import json

import joblib
import numpy as np
import pandas as pd

from config import HISTORY, NIST, PREPROCESSING_DIR, ROOT, SUNLIGHT_LEVELS
from light_networks import load_networks
from prediction import NETWORK, Site, analyse, daily_summary, load_models, read_table

PUBLIC = ROOT / "web" / "public"
DAYS = ("2016-04-19", "2016-04-27")


def short(array):
    return [float(f"{v:.7g}") for v in np.asarray(array, dtype="float64").ravel()]


def export_model():
    network = load_networks(ROOT / "models" / "networks.npz")["warning"]
    formula = joblib.load(ROOT / "models" / "warning_baselines.joblib")["sunlight_formula"]
    scaler = joblib.load(PREPROCESSING_DIR / "preprocessing.joblib")["scalers"]["warning"]
    rules = json.loads((ROOT / "models" / "warning_rules.json").read_text())
    # Known answers, so the browser can prove its copy of the network is right.
    x = np.random.default_rng(0).normal(0, 1, (3, HISTORY, 4)).astype("float32")
    model = {
        "network": {"kind": network.kind,
                    "weights": [{"shape": list(w.shape), "values": short(w)} for w in network.weights]},
        "scaler": {"mean": short(scaler.mean_), "scale": short(scaler.scale_)},
        "formula": {"coef": short(formula.coef_), "intercept": float(np.ravel(formula.intercept_)[0])},
        "limits": {"levels": SUNLIGHT_LEVELS[:-1], "values": rules["Sunlight formula"]["limits"]},
        "checks": [{"x": short(row), "y": float(y)} for row, y in zip(x, network.predict(x)[:, 0])],
    }
    (PUBLIC / "model.json").write_text(json.dumps(model))


def export_story():
    site = Site("NIST Ground array", NIST["latitude"], NIST["longitude"], NIST["capacity_kw"], -5)
    table, _ = read_table(pd.read_csv(ROOT / "data" / "sample" / "nist_april_2016.csv"), site)
    result = analyse(table, site, load_models(), NETWORK)
    part = result["table"].loc[DAYS[0]:DAYS[1]]
    summary = daily_summary({"table": part}).set_index("Day")
    days = []
    for day, row in summary.iterrows():
        rows = part.loc[day.strftime("%Y-%m-%d")]
        rows = rows[rows["expected_kw"].notna()].iloc[::2]
        days.append({
            "date": day.strftime("%Y-%m-%d"), "loss": round(float(row["Loss (%)"]), 1),
            "alarm": None if row["First alarm"] == "None" else row["First alarm"],
            "points": [[t.hour + t.minute / 60, round(float(e), 1), None if pd.isna(m) else round(float(m), 1)]
                       for t, e, m in zip(rows.index, rows["expected_kw"], rows["power_kw"])]})

    test = json.loads((ROOT / "reports" / "evaluation_results.json").read_text())
    other = test["reunion_detection"]["Sunlight formula, B"]
    trust = {"home_error": test["warning_2018_healthy"]["Network"]["MAE_%"],
             "shaded_days": int(other["shaded_days"]), "shaded_days_caught": int(other["shaded_days_caught"]),
             "other_days": int(other["other_days"]), "other_days_with_alarm": int(other["other_days_with_alarm"])}
    (PUBLIC / "story.json").write_text(json.dumps({"days": days, "trust": trust}))


def main():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    export_model()
    export_story()
    for name in ("model.json", "story.json"):
        print(f"  web/public/{name}  ({(PUBLIC / name).stat().st_size / 1024:,.0f} KB)")
    print("Done.")


if __name__ == "__main__":
    main()
