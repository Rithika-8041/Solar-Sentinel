# ☀️ SolarSentinel

**Predictive solar panel underperformance monitoring using recurrent neural networks**

SolarSentinel estimates how much power a healthy solar system should make in the weather measured right now, compares that with what it really makes, and warns when a loss lasts. A second model forecasts power for the next 60 minutes.

It is an academic project. It finds missing power, not the cause, and it is not a fault-diagnosis system.


## Main findings

- **Early warning on a real decline.** In April 2016 output at the NIST array slid for days before collapsing. The first alarm came on 21 April at a loss of about 6%, five days before output fell 65% below expectation on 26 April. The period was kept out of training, but it was chosen because the decline had already been seen.
- **More accurate than a simple formula on the home site.** On the 2018 test year the warning network's average error was 1.55% of rated power, against 2.02% for a sunlight formula.
- **Weak transfer to a new plant.** At an independent plant the network caught all 23 shaded days, but also raised alarms on 70% of days with no labelled shading. The simple formula did better, at 31%.

## Problem

Dust, shading, heat, ageing and electrical faults all reduce solar output. A basic monitor that only watches power cannot tell a fault from a cloud. SolarSentinel compares power with the sunlight measured at the panels, so a cloud lowers the expected level too and does not raise an alarm by itself.

## Objectives

1. Learn how weather relates to power on a healthy system.
2. Forecast power for the next 60 minutes.
3. Compare expected and measured power, and explain every warning.
4. Test on a year and a plant the models have never seen, and report the results whether good or bad.

## How it works

```mermaid
flowchart TD
    A[NIST Ground array, USA<br/>train 2015-16, tune 2017, test 2018] --> C
    B[La Reunion rooftop<br/>independent test with shading labels] --> C
    C[Preprocessing<br/>clean, 5-minute averages, sun height, scaling] --> D[One-hour sequences]
    D --> E[Warning model: LSTM<br/>weather only, never sees power]
    D --> F[Forecast model: GRU<br/>past power and weather]
    E --> G[Expected power now]
    G --> H[Compare with measured power]
    H --> I[Warning state<br/>size and duration of the loss]
    F --> J[Power for the next 60 minutes]
    I --> K[Streamlit dashboard]
    J --> K
```

**Why two models?** A forecast made at 12:00 can be wrong at 12:30 simply because a cloud arrived. Warnings therefore compare power with what the weather *measured at 12:30* should produce.

## Data

| | Primary | Independent test |
|---|---|---|
| Source | [NIST Campus PV data](https://doi.org/10.18434/M3S67G), Ground array | [Graillet et al., 2022](https://doi.org/10.5281/zenodo.7828879) |
| Place | Gaithersburg, Maryland, USA | La Réunion, Indian Ocean |
| Size | 271 kW | 4 kW, two inverters |
| Period used | 2015-2018 | October 2021 to April 2023 |
| Original sampling | 1 minute | 1 second (weather), about 5-7 seconds (power) |
| Fault information | Inverter fault codes | Shading type labelled on inverter 1 |
| Terms | Reuse allowed with credit | CC BY 4.0 |

Both are real measurements. The shared inputs are sunlight in the plane of the panels, air temperature and panel temperature. Sun height is calculated from time and location. Voltage and current are not inputs: multiplied together they give power, which would reveal the answer.

La Réunion power is divided by an **assumed** 2 kW per inverter, half of the plant's 4 kW.

### Citations

- Boyd M, Chen T, Dougherty B (2017) *NIST Campus Photovoltaic (PV) Arrays and Weather Station Data Sets.* National Institute of Standards and Technology. https://doi.org/10.18434/M3S67G
- Boyd M (2017) *Performance Data from the NIST Photovoltaic Arrays and Weather Station.* J Res Natl Inst Stand Technol 122:40. https://doi.org/10.6028/jres.122.040
- Graillet A, Lebreton C, Tang C, Kbidi F, Jegado T, Damour C, Benne M (2022) *Electrical production data of a domestic grid-connected rooftop PV plant in normal and shading faults conditions.* https://doi.org/10.5281/zenodo.7828879

### Related work

- Ruiz Amantegui J, Vu H-C, Do P (2026), PHM Society European Conference: expected-power residuals turned into warnings for PV inverters. A simple neural network beat an LSTM there.
- Betti A et al. (2019), [arXiv:1901.10855](https://arxiv.org/abs/1901.10855): inverter fault prediction up to about 7 days ahead, using plant fault records.

Comparing expected with actual power is an established idea. This project does not claim to have invented it.

## Preprocessing

1. Remove error codes such as `-999` and physically impossible values.
2. Combine nine NIST panel sensors with a median, so that one faulty sensor has little effect.
3. Average to 5 minutes, only where enough readings exist.
4. Carry the last input forward for at most 10 minutes. Missing power targets are never filled in.
5. Split by year **before** building sequences. Nothing is shuffled before the split.
6. Learn the scaling from healthy 2015-2016 daylight only.
7. Train on healthy days only: daily output of at least 0.70 of rated performance and no inverter fault. This kept 625 of 707 days.
8. Night is never treated as a fault. Warnings are given only above 200 W/m².

## Models

| | Warning model | Forecast model |
|---|---|---|
| Chosen network | LSTM | GRU |
| Input | 12 steps × 4 weather values | 12 steps × 5 values, including power |
| Output | Expected power now | Power for the next 12 steps |
| Layers | 64 recurrent units, dropout 0.1, dense 32, output | Same |

Training used the Adam optimiser, mean squared error, batches of 256, at most 60 epochs, early stopping and checkpointing. LSTM and GRU were each trained three times, because a gap smaller than the run-to-run spread is not a real win.

**Validation, 2017** (average error, % of rated power):

| Warning model | Error | Forecast model | Error |
|---|---|---|---|
| **LSTM** | **1.14** | **GRU** | **6.25** |
| GRU | 1.18 | LSTM | 6.28 |
| Sunlight formula | 1.55 | No change, sun-adjusted | 6.81 |
| Linear regression | 2.30 | Linear regression | 7.31 |
| | | No change | 8.94 |

LSTM was only slightly ahead of GRU for warnings. The two tied for forecasting, so the smaller GRU was chosen.

## Results

### Test year 2018, opened once

| Model | Method | MAE (% of rated) | RMSE (% of rated) | R² |
|---|---|---|---|---|
| Warning (healthy days) | **LSTM** | **1.55** | 2.43 | 0.990 |
| | Sunlight formula | 2.02 | 3.28 | 0.982 |
| Forecast (all days) | **GRU** | **6.11** | 10.59 | 0.835 |
| | No change, sun-adjusted | 6.26 | 11.24 | 0.814 |
| | Linear regression | 7.04 | 10.65 | 0.833 |
| | No change | 8.16 | 12.76 | 0.760 |

- **MAE** is the average error. **RMSE** punishes large errors more. **R²** of 1 is perfect. MAPE is not used, because dividing by power near zero gives meaningless values.
- The forecast gain is small. At 5 and 15 minutes the sun-adjusted rule is slightly better; at 60 minutes the GRU is (7.51% against 8.06%).
- The warning network flagged 9 of 10 low-output days, and raised alarms on 46 of 323 other days.

### Independent plant, La Réunion

Expected power is multiplied by one number, learned from unshaded start-up months that are not scored. This version was named as the main result before the scores were seen.

| | LSTM | Sunlight formula |
|---|---|---|
| Precision: alarms that were real | 0.23 | 0.50 |
| Recall: shaded readings flagged | 0.80 | 0.77 |
| F1 | 0.36 | 0.60 |
| Shaded days caught | 23 of 23 | 23 of 23 |
| Other days with an alarm | 254 of 361 | 113 of 361 |
| Median delay | 40 minutes | 35 minutes |

Only about 4% of scored readings are shaded, so accuracy alone would be misleading.

At this plant the forecast network (8.96%) was also worse than two simple methods (8.37% and 8.40%).

### Why the false alarms?

- **La Réunion:** the error follows the clock, not the season. On inverter 2, measured power was about 75% of the network's estimate at 07:00 and 92% at 12:00. One adjustment number cannot correct both, so mornings and late afternoons look like losses. Nearby obstacles, sensor position or the small inverter could be responsible. The data does not say which.
- **The formula's advantage is partly luck of tuning.** Its limit in weak sun is 24%, against 9.7% for the network, so it overlooks the same morning error.
- **NIST 2018:** from September to December, power per unit of expected output was about 4% lower than in the same months of 2017, for both methods. Some alarms on "other" days may therefore reflect a real change. `src/check_sensor.py` compares three sunlight sensors to separate a weaker array from a drifting sensor.

## Run it yourself

Needs Python 3.10 to 3.14 and about 10 GB of free space for the full data.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

The saved models and two small samples are included, so the dashboard runs without the large downloads.

The dashboard does not need TensorFlow. `src/export_models.py` copies the trained weights, and `src/light_networks.py` runs the same LSTM and GRU arithmetic with NumPy. The export stops if the two ever disagree.

### Web app

`web/` holds a simpler React page for beginners. Pick any place or type your own readings, and it tells you what your panels should make. The models run in the browser. See [web/README.md](web/README.md).

The Streamlit dashboard replays recorded data and shows the full test results.

### Rebuild everything

1. From [pvdata.nist.gov](https://pvdata.nist.gov/), use **Bulk Download** to get the one-minute **Ground** files for 2015 to 2018. Unzip them into `data/raw/nist/2015` and so on.
2. From [Zenodo](https://zenodo.org/records/7828879), put the three CSV files in `data/raw/reunion`.
3. Run:

```bash
pip install -r requirements-training.txt
python src/data_loader.py        # 5-minute tables
python src/explore_data.py       # data checks and charts
python src/prepare_data.py       # sequences and leakage checks
python src/train_models.py       # about 25 minutes on a recent Mac
python src/evaluate.py           # final tests
python src/export_models.py      # weights for the dashboard
python src/make_samples.py       # dashboard samples
python -m unittest discover tests
```

Retraining gives slightly different numbers each time.

### Your own CSV

```csv
time,irradiance,air_temp,panel_temp,power_kw
2026-01-05 10:00,612.4,27.1,41.8,2.71
2026-01-05 10:05,618.9,27.2,42.0,2.74
```

One reading at least every 5 minutes. Sunlight must be in W/m² and measured in the plane of the panels. Power must be in kW. If the first days are fault-free, enter how many in the sidebar so the model can adjust to your plant.

## Project structure

```text
SolarSentinel/
├── app/app.py                 dashboard
├── web/                       React web app with the 3D house
├── src/
│   ├── config.py              every setting
│   ├── data_loader.py         raw files to 5-minute tables
│   ├── check_reunion_labels.py  first look at the shading labels
│   ├── explore_data.py        data checks and charts
│   ├── preprocessing.py       features, healthy days, scaling
│   ├── sequence_generator.py  one-hour windows
│   ├── prepare_data.py        runs preprocessing, checks for leakage
│   ├── model_builder.py       baselines, LSTM and GRU
│   ├── train_models.py        training and comparison
│   ├── warning_rules.py       the four warning states
│   ├── evaluate.py            2018 and La Réunion tests
│   ├── explain_errors.py      where the false alarms come from
│   ├── check_sensor.py        array or sensor change in 2018?
│   ├── export_models.py       copies trained weights for the app
│   ├── export_web.py          models and example for the web app
│   ├── light_networks.py      runs the LSTM and GRU without TensorFlow
│   ├── prediction.py          CSV checks and predictions for the app
│   ├── make_samples.py        small sample files
│   └── write_requirements.py  exact package versions
├── models/                    saved models, scalers and rules
├── reports/                   results, logs and charts
├── data/sample/               samples and their credits
└── tests/                     23 automatic tests
```

## Limitations

- Trained on one array, so it does not transfer reliably. Expect false alarms at a new plant.
- The independent test covers shading only: 23 days, with about 70% of the shaded time being one type. Dust, ageing and inverter faults could not be scored.
- Healthy days were chosen with a rule of thumb, not by inspection. NIST's low-output days are not verified faults.
- The forecast cannot see clouds coming.
- A dirty or badly placed sunlight sensor will mislead it.
- It does not predict future faults. No dataset here had labels that would support that claim.

## Future work

1. Adjust expected power by time of day at each new plant, then test on a **third** plant, since the first two have now been used.
2. Train on several plants, so the network cannot rely on one site's details.
3. Find data with verified dust and ageing records.
4. Add sky images or weather forecasts to improve the 60-minute forecast.
5. Try a small panel with an ESP32, voltage, current and temperature sensors, and a reference cell. This would demonstrate the idea. It would not show that it works on commercial plants.
