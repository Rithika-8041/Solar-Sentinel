"""Check data quality and draw the Phase 2 charts.

Run after data_loader.py, from the project folder:   python src/explore_data.py
Charts are saved in reports/figures/.

2018 is the final test year, so only its completeness is reported.
"""
import matplotlib
matplotlib.use("Agg")   # save charts to files without opening windows
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from data_loader import ROOT, REUNION_TZ, load_nist, load_reunion

FIGURES = ROOT / "reports" / "figures"
NIST_KW = 271.0          # rated DC power of the Ground array
INPUTS = ["irradiance", "air_temp", "panel_temp", "power_kw"]
DAYLIGHT = 50            # W/m2; below this we treat it as night or twilight
BLUE, ORANGE, GRID, INK, MUTED = "#257de0", "#f47230", "#e3e3e3", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "lines.linewidth": 2, "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print(f"  saved reports/figures/{name}")


def heading(text):
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


def report_nist_completeness(nist):
    heading("1. NIST: percentage of 5-minute rows that are blank")
    print((nist[INPUTS].isna().groupby(nist.index.year).mean() * 100).round(2).to_string())


def report_nist_values(dev):
    heading("2. NIST 2015-2017: daylight values and link with power")
    day = dev[dev["irradiance"] > DAYLIGHT]
    table = day[INPUTS].describe(percentiles=[0.5]).T[["min", "50%", "max"]]
    table["correlation_with_power"] = day[INPUTS].corr()["power_kw"]
    print(table.round(3).to_string())


def daily_ratio(dev):
    """Power made as a share of rated power for the sunlight received (1.0 = rated)."""
    good = dev[(dev["irradiance"] > 200) & dev["power_kw"].notna()]
    by_day = good.groupby(good.index.strftime("%Y-%m-%d"))
    out = pd.DataFrame({
        "ratio": (by_day["power_kw"].sum() / NIST_KW) / (by_day["irradiance"].sum() / 1000),
        "sunny_hours": by_day.size() / 12,
        "max_air_temp": by_day["air_temp"].max(),
        "fault_blocks": (good["inverter_fault"] > 0).groupby(good.index.strftime("%Y-%m-%d")).sum(),
    })
    return out[out["sunny_hours"] >= 1]


def report_low_days(ratio):
    heading("3. NIST 2015-2017: days with output below half of rated performance")
    low = ratio[ratio["ratio"] < 0.5]
    print(f"{len(low)} of {len(ratio)} days. Typical (median) ratio: {ratio['ratio'].median():.3f}")
    print(low.round(2).to_string() if len(low) else "none")


def horizon_errors(dev):
    """How fast does 'power stays as it is now' stop being a good forecast?"""
    power, sun = dev["power_kw"], dev["irradiance"] > DAYLIGHT
    rows = []
    for minutes in (5, 15, 30, 60, 90, 120):
        now = power.shift(freq=f"{minutes}min").reindex(dev.index)
        yesterday = power.shift(freq="24h").reindex(dev.index)
        use = sun & power.notna() & now.notna() & yesterday.notna()
        rows.append({
            "minutes_ahead": minutes,
            "no_change_error_%": (power - now)[use].abs().mean() / NIST_KW * 100,
            "same_time_yesterday_error_%": (power - yesterday)[use].abs().mean() / NIST_KW * 100,
        })
    return pd.DataFrame(rows).set_index("minutes_ahead")


def report_horizon(errors):
    heading("4. NIST 2015-2017: error of simple forecasts (% of rated power)")
    print(errors.round(2).to_string())


def report_reunion(reunion):
    heading("5. La Reunion: usable daylight data for each fault code")
    print(f"Period: {reunion.index.min()} to {reunion.index.max()}")
    print(f"Highest 5-minute power: inverter 1 {reunion['inv1_kw'].max():.2f} kW, "
          f"inverter 2 {reunion['inv2_kw'].max():.2f} kW")
    sunny = reunion[(reunion["inv2_kw"] > 0.2) & reunion["fault_code"].notna()].copy()
    weather = sunny[["irradiance", "air_temp", "panel_temp"]].notna().all(axis=1)
    sunny["has_weather"] = weather
    sunny["inv1_vs_inv2"] = sunny["inv1_kw"] / sunny["inv2_kw"]
    table = sunny.groupby("fault_code").agg(
        blocks=("has_weather", "size"), with_weather=("has_weather", "sum"),
        median_irradiance=("irradiance", "median"), inv1_vs_inv2=("inv1_vs_inv2", "median"))
    print(table.round(3).to_string())
    day = reunion[reunion["irradiance"] > DAYLIGHT]
    print(f"\nDaylight blocks with weather but no power reading: "
          f"{day['inv2_kw'].isna().mean() * 100:.1f}%")
    values = reunion.loc[reunion["irradiance"] > DAYLIGHT, ["irradiance", "air_temp", "panel_temp"]]
    print(values.describe(percentiles=[0.5]).T[["min", "50%", "max"]].round(2).to_string())


def chart_week(dev):
    week = dev.loc["2016-06-06":"2016-06-12"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    axes[0].plot(week.index, week["irradiance"], color=BLUE)
    axes[0].set(title="Sunlight, W/m²", ylim=(0, None))
    axes[1].plot(week.index, week["power_kw"], color=BLUE)
    axes[1].set(title="Power, kW", ylim=(0, None))
    axes[1].xaxis.set_major_locator(mdates.DayLocator(tz=dev.index.tz))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=dev.index.tz))
    fig.suptitle("NIST: power follows sunlight, 6-12 June 2016", x=0.01, ha="left")
    save(fig, "01_nist_week.png")


def chart_scatter(dev):
    day = dev[dev["irradiance"] > DAYLIGHT].dropna(subset=INPUTS)
    day = day.sample(min(15000, len(day)), random_state=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(day["irradiance"], day["power_kw"], s=5, alpha=0.25, color=BLUE, linewidths=0)
    ax.set(title="NIST 2015-2017: points far below the band need explaining",
           xlabel="Sunlight on the panels, W/m²", ylabel="Power, kW")
    save(fig, "02_nist_power_vs_sunlight.png")


def chart_daily_ratio(ratio):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(pd.to_datetime(ratio.index), ratio["ratio"], s=9, color=BLUE, linewidths=0)
    ax.axhline(0.5, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.annotate("0.5: low-output days in section 3", (1, 0.5), xycoords=("axes fraction", "data"),
                xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED)
    ax.set(title="NIST: daily output compared with rated performance",
           ylabel="Ratio (1.0 = rated)", ylim=(0, 1.2))
    save(fig, "03_nist_daily_ratio.png")


def chart_horizon(errors):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for column, color, label in [
        ("no_change_error_%", BLUE, "No change from now"),
        ("same_time_yesterday_error_%", ORANGE, "Same time yesterday"),
    ]:
        ax.plot(errors.index, errors[column], color=color, marker="o", markersize=6, label=label)
    ax.set(title="NIST: simple forecasts get worse further ahead",
           xlabel="Minutes ahead", ylabel="Average error, % of rated power",
           ylim=(0, None), xticks=list(errors.index))
    ax.legend()
    save(fig, "04_nist_forecast_horizon.png")


def chart_shading(reunion):
    labels = reunion["fault_code"]
    shaded = labels[(labels > 1) & (reunion["inv2_kw"] > 0.2)]
    if shaded.empty:
        print("  no shaded blocks found, so chart 05 was skipped")
        return
    dates = pd.Series(shaded.index.strftime("%Y-%m-%d"), index=shaded.index)
    preferred = "2022-02-09"                       # two whole modules shaded
    shaded_day = preferred if preferred in set(dates) else dates.value_counts().index[0]
    # Nearest day with no shading and a nearly full set of readings.
    ok = reunion[(labels == 0) & (reunion["inv2_kw"] > 0.2)]
    counts = ok.groupby(ok.index.strftime("%Y-%m-%d")).size()
    counts = counts[(counts > 80) & ~counts.index.isin(set(dates))]
    if counts.empty:
        print("  no full healthy day found, so chart 05 was skipped")
        return
    gap = abs(pd.to_datetime(counts.index) - pd.Timestamp(shaded_day))
    healthy_day = counts.index[gap.argmin()]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, day, name in [(axes[0], healthy_day, "No shading"), (axes[1], shaded_day, "Shaded day")]:
        data = reunion.loc[day]
        active = data["fault_code"] > 0
        if active.any():
            ax.axvspan(data.index[active][0], data.index[active][-1], color="#efefef", zorder=0)
            ax.text(0.02, 0.96, "Grey: inverter 1 labelled shaded", transform=ax.transAxes,
                    va="top", color=MUTED, fontsize=9)
        ax.plot(data.index, data["inv2_kw"], color=BLUE, label="Inverter 2 (healthy)")
        ax.plot(data.index, data["inv1_kw"], color=ORANGE, label="Inverter 1")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=REUNION_TZ_INFO))
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(6, 20, 3), tz=REUNION_TZ_INFO))
        ax.set_xlim(pd.Timestamp(f"{day} 05:30", tz=REUNION_TZ), pd.Timestamp(f"{day} 19:00", tz=REUNION_TZ))
        ax.set_title(f"{name}, {day}")
    top = reunion.loc[[healthy_day, shaded_day][0], "inv2_kw"].max()
    top = max(top, reunion.loc[shaded_day, "inv2_kw"].max())
    axes[0].set(ylabel="Power, kW", ylim=(0, top * 1.2))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / "05_reunion_shading.png")
    plt.close(fig)
    print("  saved reports/figures/05_reunion_shading.png")


REUNION_TZ_INFO = pd.Timestamp("2022-01-01", tz=REUNION_TZ).tzinfo


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    nist, reunion = load_nist(), load_reunion()
    dev = nist[nist.index.year <= 2017]     # 2018 stays unseen

    report_nist_completeness(nist)
    report_nist_values(dev)
    ratio = daily_ratio(dev)
    report_low_days(ratio)
    errors = horizon_errors(dev)
    report_horizon(errors)
    report_reunion(reunion)

    heading("Charts")
    chart_week(dev)
    chart_scatter(dev)
    chart_daily_ratio(ratio)
    chart_horizon(errors)
    chart_shading(reunion)
    print("\nDone.")


if __name__ == "__main__":
    main()
