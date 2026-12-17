"""Copy the trained weights into one small file for the dashboard, and prove nothing changed.

Run after training, from the project folder:   python src/export_models.py
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np

from config import HISTORY, ROOT
from light_networks import load_networks

MODELS = ROOT / "models"


def main():
    original, saved = {}, {}
    for task in ("warning", "forecast"):
        model = keras.saving.load_model(MODELS / f"best_{task}.keras")
        original[task] = model
        saved[f"{task}_kind"] = np.array(model.name)
        for i, weight in enumerate(model.get_weights()):
            saved[f"{task}_{i}"] = weight
    np.savez_compressed(MODELS / "networks.npz", **saved)

    light = load_networks(MODELS / "networks.npz")
    rng = np.random.default_rng(0)
    for task, model in original.items():
        x = rng.normal(0, 1.5, (2000, HISTORY, model.input_shape[-1])).astype("float32")
        gap = float(np.abs(model.predict(x, verbose=0) - light[task].predict(x)).max())
        print(f"{task:<9} {model.name.upper():<5} largest difference from TensorFlow: {gap:.7f}")
        if gap > 1e-3:
            raise SystemExit("The copied network does not match. Do not use it.")
    print(f"Saved models/networks.npz ({(MODELS / 'networks.npz').stat().st_size / 1024:.0f} KB)\nDone.")


if __name__ == "__main__":
    main()
