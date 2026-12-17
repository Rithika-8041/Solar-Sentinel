"""Cut small, real sample files for the dashboard.   Run:   python src/make_samples.py"""
import json

from config import ROOT
from data_loader import load_nist, load_reunion

SAMPLES = ROOT / "data" / "sample"
COLUMNS = ["irradiance", "air_temp", "panel_temp", "power_kw"]
NOTICE = """# Sample data

Both files are real measurements, averaged to 5 minutes, with impossible values removed.

**nist_april_2016.csv** comes from the NIST Ground array, 10 April to 6 May 2016.
Source: Boyd M, Chen T, Dougherty B (2017) NIST Campus Photovoltaic (PV) Arrays and Weather
Station Data Sets. National Institute of Standards and Technology. https://doi.org/10.18434/M3S67G
The National Institute of Standards and Technology is acknowledged as the source of the data.
This file was changed from the original: one period was selected, readings were averaged to
5 minutes and panel sensors 1-9 were combined. The data is provided by NIST "as is", without
warranty of any kind, and may be subject to foreign copyright.

**reunion_february_2022.csv** comes from inverter 1 of a rooftop plant in La Reunion, February 2022.
Source: Graillet A. et al. (2022), https://doi.org/10.5281/zenodo.7828879, licence CC BY 4.0.
This file was changed from the original: one month was selected and readings were averaged to
5 minutes. `fault_code` is the shading label from the source (0 means no shading).
"""


def main():
    SAMPLES.mkdir(parents=True, exist_ok=True)
    nist = load_nist().loc["2016-04-10":"2016-05-06", COLUMNS]
    nist.round(3).to_csv(SAMPLES / "nist_april_2016.csv")
    reunion = load_reunion().loc["2022-02-01":"2022-02-28"].rename(columns={"inv1_kw": "power_kw"})
    reunion[[*COLUMNS, "fault_code"]].round(3).to_csv(SAMPLES / "reunion_february_2022.csv")

    # The one-number adjustment learned from La Reunion's unshaded start-up months in Phase 5.
    factors = json.loads((ROOT / "reports" / "evaluation_results.json").read_text())["reunion_factors"]
    (SAMPLES / "reunion_adjustment.json").write_text(json.dumps(
        {"Neural network": factors["Network inv1"], "Sunlight formula": factors["Sunlight formula inv1"]}, indent=2))
    (SAMPLES / "README.md").write_text(NOTICE)
    for path in sorted(SAMPLES.iterdir()):
        print(f"  {path.relative_to(ROOT)}  ({path.stat().st_size / 1024:,.0f} KB)")
    print("Done.")


if __name__ == "__main__":
    main()
