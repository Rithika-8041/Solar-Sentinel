"""Write the trained models for the web app.

Run from the project folder:   python src/export_web.py
Creates web/public/model.json. No model is changed.
"""
import json

import joblib
import numpy as np

from config import HISTORY, PREPROCESSING_DIR, ROOT, SUNLIGHT_LEVELS
from light_networks import load_networks

PUBLIC = ROOT / "web" / "public"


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


def main():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    export_model()
    print(f"  web/public/model.json  ({(PUBLIC / 'model.json').stat().st_size / 1024:,.0f} KB)")
    print("Done.")


if __name__ == "__main__":
    main()
