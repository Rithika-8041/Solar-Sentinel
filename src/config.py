"""Settings shared by every SolarSentinel script. Change them here only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PREPROCESSING_DIR = ROOT / "models" / "preprocessing"

STEP_MINUTES = 5
HISTORY = 12      # past steps the models see: 12 x 5 min = 1 hour
HORIZON = 12      # future steps the forecaster predicts: 1 hour

WEATHER = ["irradiance", "air_temp", "panel_temp", "sun_height"]
WARNING_INPUTS = WEATHER                # never includes power (it would hide faults)
FORECAST_INPUTS = ["power", *WEATHER]   # power is a share of rated capacity

# La Reunion: a 4 kW plant with two inverters, so 2 kW each is ASSUMED.
NIST = {"latitude": 39.1319, "longitude": -77.2141, "capacity_kw": 271.0}
REUNION = {"latitude": -20.90126, "longitude": 55.48422, "capacity_kw": 2.0}

SPLITS = {"train": (2015, 2016), "validation": (2017,), "test": (2018,)}

MAX_FILL_STEPS = 2          # carry the last reading forward for at most 10 minutes
DAYLIGHT_WM2 = 50           # below this the warning model is not used
HEALTHY_DAY_RATIO = 0.70    # NIST days below this are not used for learning

# Output slid from 0.84 to 0.30 over eight days in April 2016 (cause unknown).
# The whole period is kept out of learning so the warnings can be replayed on it.
CASE_STUDY = ("2016-04-15", "2016-05-04")

# ---------- Warning rules (fixed BEFORE looking at 2018 or La Reunion results) ----------
WARNING_MIN_WM2 = 200                         # weaker sunlight gives unreliable percentages
SUNLIGHT_LEVELS = [200, 400, 600, 800, 2000]  # each level gets its own normal limit
HIGH_LOSS = 0.25                              # a sustained loss of a quarter or more is "high"
PRACTICE_LOSS = 0.10                          # simulated loss used to tune the rules on 2017
FALSE_ALARM_WEIGHT = 3                        # one false alarm day costs as much as 3 missed days
SEVERE_LOSS = 0.50                            # half the power gone for 15 minutes: warn at once
REUNION_START_UP_END = "2022-01-31"           # La Reunion had no labelled shading before February
LABEL_MARGIN_MINUTES = 15                     # labels start a little late, so edges are not scored
