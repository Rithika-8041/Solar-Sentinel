"""Run the saved LSTM and GRU with NumPy only, so the dashboard does not need TensorFlow.

The weights are the trained ones, copied by export_models.py. Only the arithmetic is
written out here, which makes the app start faster and use far less memory.
"""
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def run_lstm(x, kernel, recurrent, bias):
    """An LSTM keeps a memory (c). Gates decide what to store, forget and show."""
    units = recurrent.shape[0]
    h = c = np.zeros((len(x), units), dtype="float32")
    for step in range(x.shape[1]):
        z = x[:, step] @ kernel + h @ recurrent + bias
        store, forget, new, reveal = np.split(z, 4, axis=1)
        c = sigmoid(forget) * c + sigmoid(store) * np.tanh(new)
        h = sigmoid(reveal) * np.tanh(c)
    return h


def run_gru(x, kernel, recurrent, bias):
    """A GRU has no separate memory. Two gates mix the old state with the new reading."""
    units = recurrent.shape[0]
    h = np.zeros((len(x), units), dtype="float32")
    kz, kr, kh = np.split(kernel, 3, axis=1)
    uz, ur, uh = np.split(recurrent, 3, axis=1)
    (bz, br, bh), (cz, cr, ch) = np.split(bias[0], 3), np.split(bias[1], 3)
    for step in range(x.shape[1]):
        now = x[:, step]
        keep = sigmoid(now @ kz + bz + h @ uz + cz)
        reset = sigmoid(now @ kr + br + h @ ur + cr)
        new = np.tanh(now @ kh + bh + reset * (h @ uh + ch))
        h = keep * h + (1 - keep) * new
    return h


class LightNetwork:
    """One recurrent layer followed by two dense layers, as built in model_builder.py."""

    def __init__(self, kind, weights):
        self.kind = kind
        self.weights = [np.asarray(w, dtype="float32") for w in weights]

    def predict(self, x, batch=8192):
        kernel, recurrent, bias, w1, b1, w2, b2 = self.weights
        layer = {"lstm": run_lstm, "gru": run_gru}[self.kind]
        parts = []
        for start in range(0, len(x), batch):
            h = layer(np.asarray(x[start:start + batch], dtype="float32"), kernel, recurrent, bias)
            parts.append(np.maximum(h @ w1 + b1, 0) @ w2 + b2)
        return np.concatenate(parts)


def load_networks(path):
    with np.load(path) as saved:
        return {task: LightNetwork(str(saved[f"{task}_kind"]), [saved[f"{task}_{i}"] for i in range(7)])
                for task in ("warning", "forecast")}
