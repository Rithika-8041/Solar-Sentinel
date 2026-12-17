"""Cut a time series into fixed-length windows for the LSTM and GRU."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from config import DAYLIGHT_WM2, HISTORY, HORIZON


def _history(values, history):
    """Shape (windows, history, columns). Window i covers rows i .. i+history-1."""
    return sliding_window_view(values, history, axis=0).transpose(0, 2, 1)


def warning_windows(inputs, df, history=HISTORY):
    """Weather from the past hour up to now -> power that should be made NOW."""
    x = _history(inputs, history)
    now = np.arange(history - 1, len(df))
    y = df["target"].to_numpy("float32")[now]
    keep = (np.isfinite(x).all(axis=(1, 2)) & np.isfinite(y)
            & (df["irradiance"].to_numpy()[now] > DAYLIGHT_WM2))
    return {"x": x[keep].copy(), "y": y[keep], "row": now[keep]}


def forecast_windows(inputs, df, history=HISTORY, horizon=HORIZON):
    """The past hour -> power in each of the NEXT `horizon` steps."""
    last = len(df) - horizon
    x = _history(inputs, history)[: last - history + 1]
    now = np.arange(history - 1, last)
    target = df["target"].to_numpy("float32")
    y = sliding_window_view(target[history:], horizon)
    keep = (np.isfinite(x).all(axis=(1, 2)) & np.isfinite(y).all(axis=1)
            & (df["sun_height"].to_numpy()[now] > 0))
    return {"x": x[keep].copy(), "y": y[keep].copy(), "row": now[keep]}


def all_healthy(healthy, rows, before, after):
    """Is every row from `before` steps back to `after` steps ahead healthy?"""
    bad = np.concatenate([[0], np.cumsum(~np.asarray(healthy))])
    return bad[rows + after + 1] - bad[rows - before] == 0
