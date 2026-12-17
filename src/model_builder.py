"""The simple baselines and the two small neural networks."""
import numpy as np
from sklearn.linear_model import LinearRegression

from config import HORIZON, NIST, STEP_MINUTES


# ---------- Baselines for the forecast model ----------
def no_change(power_now):
    """Persistence: power stays exactly as it is now."""
    return np.repeat(power_now[:, None], HORIZON, axis=1)


def sun_adjusted(power_now, time, site=NIST):
    """Persistence that also follows the sun's known rise and fall."""
    import pandas as pd
    from preprocessing import sun_height

    def height(steps):
        index = pd.to_datetime(time + steps * STEP_MINUTES * 60, unit="s", utc=True)
        return np.clip(sun_height(index, site["latitude"], site["longitude"]), 0, None)

    now = np.maximum(height(0), 0.05)    # avoids dividing by almost zero at sunrise
    ahead = np.stack([height(step) for step in range(1, HORIZON + 1)], axis=1)
    return np.clip(power_now[:, None] * ahead / now[:, None], 0, 1)


# ---------- Baselines for the warning model ----------
def sunlight_features(irradiance, panel_temp):
    """Panels make power in proportion to sunlight, and slightly less when hot."""
    sun = irradiance / 1000
    return np.column_stack([sun, sun * panel_temp, sun ** 2])


# ---------- Conventional regression, used for both tasks ----------
def fit_linear(x, y):
    """Linear regression on every reading in the past hour."""
    return LinearRegression().fit(x.reshape(len(x), -1), y)


def predict_linear(model, x):
    return model.predict(x.reshape(len(x), -1))


# ---------- Neural networks ----------
def build_network(kind, input_shape, outputs, units=64, dropout=0.1):
    """One recurrent layer, then a small dense layer. LSTM and GRU are otherwise identical."""
    import keras
    from keras import layers

    recurrent = {"lstm": layers.LSTM, "gru": layers.GRU}[kind]
    model = keras.Sequential([
        keras.Input(shape=input_shape),
        recurrent(units),
        layers.Dropout(dropout),
        layers.Dense(32, activation="relu"),
        layers.Dense(outputs),
    ], name=kind)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model
