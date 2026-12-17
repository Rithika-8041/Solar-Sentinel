"""SolarSentinel dashboard.   Run from the project folder:   streamlit run app/app.py"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import NIST, REUNION, WARNING_MIN_WM2
from prediction import (COLUMN_HELP, FORMULA, NETWORK, REQUIRED, DataProblem, Site, analyse,
                        daily_summary, forecast, load_models, read_table, status)

SAMPLES = ROOT / "data" / "sample"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
ICONS = {None: "🌙", 0: "✅", 1: "👀", 2: "⚠️", 3: "🚨"}
BOXES = {None: st.info, 0: st.success, 1: st.info, 2: st.warning, 3: st.error}

SAMPLE_SETS = {
    "NIST, USA: slow decline, April 2016": {
        "file": "nist_april_2016.csv", "start": "2016-04-21 first alarm", "method": NETWORK,
        "moments": {"1. Healthy day": "2016-04-14 near noon", "2. First small alarm": "2016-04-21 first alarm",
                    "3. Getting worse": "2016-04-25 near noon", "4. Collapse": "2016-04-26 near noon"},
        "site": Site("NIST Ground array", NIST["latitude"], NIST["longitude"], NIST["capacity_kw"], -5),
        "about": "A 271 kW array near Washington DC. Output slides from 21 April and collapses on 26 April. The array "
                 "was also off for parts of 15 to 18 April. The causes are not known. The days from 15 April to "
                 "4 May were kept out of training, and were picked because the decline had already been seen."},
    "La Réunion: real shading, February 2022": {
        "file": "reunion_february_2022.csv", "start": "2022-02-09 12:30", "method": FORMULA,
        "moments": {"1. No shading": "2022-02-07 near noon", "2. Before the shading": "2022-02-09 10:00",
                    "3. Two panels shaded": "2022-02-09 12:30"},
        "site": Site("La Réunion, inverter 1", REUNION["latitude"], REUNION["longitude"], REUNION["capacity_kw"], 4),
        "about": "A small rooftop plant the models never saw in training, with periods of shading labelled by "
                 "its owners. Expected power is adjusted with one number learned from earlier, unshaded months. "
                 "The 2 kW size per inverter is an assumption: half of the 4 kW plant."},
}

st.set_page_config(page_title="SolarSentinel", page_icon="☀️", layout="wide")


# ---------- Loading ----------
@st.cache_resource(show_spinner="Loading the saved models…")
def get_models():
    return load_models()


@st.cache_data(show_spinner="Checking the data and estimating expected power…", max_entries=8)
def run(source, content, site, method, factor, start_up_days):
    """`source` is a file name or 'upload'; `content` is the uploaded file's bytes."""
    import io
    raw = pd.read_csv(io.BytesIO(content) if content is not None else SAMPLES / source)
    table, notes = read_table(raw, site)
    result = analyse(table, site, get_models(), method, factor, start_up_days)
    labels = None
    if source != "upload" and "fault_code" in raw:
        labels = pd.Series(raw["fault_code"].to_numpy(),
                           index=pd.to_datetime(raw["time"], utc=True).dt.tz_convert(site.zone))
    return result, notes, labels


@st.cache_data
def get_report(name):
    path = ROOT / "reports" / name
    return json.loads(path.read_text()) if path.exists() else None


# ---------- Charts ----------
def local(index):
    """Charts show the plant's own clock time, whatever the viewer's time zone."""
    return index.tz_localize(None)


def line_chart(series, unit, colors, height=300, now=None):
    """Lines that break where readings are missing, with values shown on hover."""
    data = pd.DataFrame({name: values.set_axis(local(values.index)) for name, values in series.items()})
    names = list(series)
    long = data.rename_axis("time").reset_index().melt("time", var_name="line", value_name="value")
    x = alt.X("time:T", title=None, axis=alt.Axis(grid=False, labelOverlap=True))
    color = alt.Color("line:N", title=None, sort=names, legend=alt.Legend(orient="top") if len(names) > 1 else None,
                      scale=alt.Scale(domain=names, range=[colors[n] for n in names]))
    base = alt.Chart(long)
    lines = base.mark_line(strokeWidth=2).encode(
        x=x, y=alt.Y("value:Q", title=unit, axis=alt.Axis(gridColor="#e9e9e9")), color=color,
        strokeDash=alt.condition(alt.datum.line == "Forecast", alt.value([6, 4]), alt.value([1, 0])))
    hover = alt.selection_point(fields=["time"], nearest=True, on="pointerover", empty=False)
    points = base.mark_circle(size=70).encode(
        x=x, y="value:Q", color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("time:T", title="Time", format="%d %b %Y, %H:%M"),
                 alt.Tooltip("line:N", title="Line"), alt.Tooltip("value:Q", title=unit, format=",.2f")],
    ).add_params(hover)
    layers = [lines, points]
    if now is not None:
        layers.append(alt.Chart(pd.DataFrame({"time": [now.tz_localize(None)]})).mark_rule(
            color="#666666", strokeDash=[6, 4], strokeWidth=1.5).encode(x="time:T"))
    return alt.layer(*layers).properties(height=height).configure_view(strokeWidth=0)


def daily_chart(days):
    data = days.assign(Alarm=days["First alarm"].map(lambda v: "No alarm" if v == "None" else "Alarm raised"))
    return alt.Chart(data).mark_bar(size=18).encode(
        x=alt.X("yearmonthdate(Day):T", title=None, axis=alt.Axis(grid=False, format="%d %b")),
        y=alt.Y("Loss (%):Q", title="Power below expected, %", axis=alt.Axis(gridColor="#e9e9e9")),
        color=alt.Color("Alarm:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["No alarm", "Alarm raised"], range=["#b8b8b8", ORANGE])),
        tooltip=[alt.Tooltip("Day:T", format="%d %b %Y"), alt.Tooltip("Loss (%):Q", format=".1f"),
                 "Worst state", "First alarm"],
    ).properties(height=280).configure_view(strokeWidth=0)


# ---------- Sidebar ----------
def sidebar():
    with st.sidebar:
        st.title("☀️ SolarSentinel")
        st.caption("Solar underperformance monitoring")
        source = st.radio("Data", ["Sample data", "Upload a CSV"])
        content, problems = None, []
        if source == "Sample data":
            available = {k: v for k, v in SAMPLE_SETS.items() if (SAMPLES / v["file"]).exists()}
            if not available:
                st.error("No sample files found. Run: python src/make_samples.py")
                st.stop()
            name = st.selectbox("Sample", list(available))
            sample = available[name]
            site, default, filename, about = sample["site"], sample["method"], sample["file"], sample["about"]
            start, start_up, moments = sample["start"], 0, sample["moments"]
        else:
            filename, default, start, about, moments = "upload", FORMULA, None, None, {}
            file = st.file_uploader("CSV file", type="csv", help="See the “Your data” tab for the format.")
            content = file.getvalue() if file else None
            st.subheader("About this plant")
            size = st.number_input("Rated size, kW", 0.1, 10000.0, 5.0, help="Use the DC rating of the panels.")
            a, b = st.columns(2)
            latitude = a.number_input("Latitude", -66.0, 66.0, 13.0, format="%.3f")
            longitude = b.number_input("Longitude", -180.0, 180.0, 80.2, format="%.3f")
            offset = st.number_input("Hours from UTC", -12.0, 14.0, 5.5, step=0.5, help="India is 5.5.")
            start_up = st.number_input(
                "Fault-free days at the start", 0, 120, 0,
                help="Strongly recommended. The model uses these days to adjust to your plant. "
                     "Choose 0 to skip this.")
            site = Site("Uploaded plant", latitude, longitude, size, offset)
        options = [NETWORK, FORMULA]
        method = st.radio("Expected power from", options, index=options.index(default), key=f"method-{filename}",
                          help="On the NIST site the neural network was more accurate. At the independent plant "
                               "the simple sunlight formula gave fewer false alarms. See “Model information”.")
    return {"file": filename, "content": content, "site": site, "method": method, "start": start,
            "about": about, "moments": moments, "start_up": int(start_up), "uploaded": source != "Sample data"}


def format_help():
    st.subheader("What your file needs")
    st.dataframe(pd.DataFrame({"Column": REQUIRED, "Meaning": [COLUMN_HELP[c] for c in REQUIRED]}),
                 hide_index=True, width="stretch")
    st.markdown("- One reading at least every 5 minutes, for at least one hour of daylight\n"
                "- Sunlight measured in the plane of the panels, not on flat ground\n"
                "- Extra columns are ignored, and missing readings are never invented")
    example = pd.DataFrame({"time": ["2026-01-05 10:00", "2026-01-05 10:05"], "irradiance": [612.4, 618.9],
                            "air_temp": [27.1, 27.2], "panel_temp": [41.8, 42.0], "power_kw": [2.71, 2.74]})
    st.download_button("Download an example CSV", example.to_csv(index=False), "solarsentinel_example.csv", "text/csv")


def moment(text, table):
    """Turn "2016-04-21 12:00", "... first alarm" or "... near noon" into a time in the data."""
    day, _, rest = text.partition(" ")
    if rest == "near noon":       # the assessed reading closest to noon, whatever its result
        noon = pd.Timestamp(f"{day} 12:00", tz=table.index.tz)
        assessed = table.index[table["state"].notna() & (table.index.strftime("%Y-%m-%d") == day)]
        return assessed[abs(assessed - noon).argmin()] if len(assessed) else noon
    if rest == "first alarm":
        alarms = table.index[(table["alarm"] == True) & (table.index.strftime("%Y-%m-%d") == day)]  # noqa: E712
        if len(alarms):
            return alarms[0]
        rest = "12:00"
    return pd.Timestamp(f"{day} {rest}", tz=table.index.tz)


def go_to(when, day_key, time_key):
    st.session_state[day_key] = when.date()
    earliest, latest = pd.Timestamp("05:00").time(), pd.Timestamp("20:00").time()
    st.session_state[time_key] = min(max(when.time(), earliest), latest)


def choose_time(result, settings):
    """Pick the moment to view. Everything shown uses readings up to this point only."""
    table = result["table"]
    assessed = table.index[table["state"].notna()]
    days = sorted(set(assessed.date))
    key = f"{settings['file']}-{hash(settings['content'])}"
    day_key, time_key = f"day-{key}", f"time-{key}"
    if day_key not in st.session_state or time_key not in st.session_state:
        go_to(moment(settings["start"], table) if settings["start"] else assessed[-1], day_key, time_key)
    st.session_state[day_key] = min(max(st.session_state[day_key], days[0]), days[-1])

    if settings["moments"]:
        st.markdown("**Try these moments in order**")
        for column, (label, text) in zip(st.columns(len(settings["moments"])), settings["moments"].items()):
            column.button(label, on_click=go_to, args=(moment(text, table), day_key, time_key),
                          width="stretch", key=f"moment-{label}")
    a, b, c = st.columns([1, 3, 1], vertical_alignment="bottom")
    a.date_input("Day", min_value=days[0], max_value=days[-1], key=day_key)
    b.slider("Time of day", pd.Timestamp("05:00").time(), pd.Timestamp("20:00").time(),
             step=pd.Timedelta(minutes=5).to_pytimedelta(), key=time_key, format="HH:mm")
    chosen = pd.Timestamp.combine(st.session_state[day_key], st.session_state[time_key]).tz_localize(table.index.tz)
    alarm = (table["alarm"] == True).to_numpy()  # noqa: E712
    starts = table.index[alarm & ~pd.Series(alarm).shift(1, fill_value=False).to_numpy()]
    later = starts[starts > chosen]
    c.button("Next alarm ▶", on_click=go_to, args=(later[0] if len(later) else chosen, day_key, time_key),
             disabled=not len(later), width="stretch")
    earlier = table.index[table.index <= chosen]
    return earlier[-1] if len(earlier) else table.index[0]


# ---------- Tabs ----------
NEXT_STEP = {
    None: "Nothing to do. Choose a brighter time of day to see an assessment.",
    0: "Nothing to do.",
    1: "Nothing yet. Check again within the hour.",
    2: "Look for dust, new shade or damaged panels, and compare with the inverter's own display.",
    3: "Check the inverter and its breakers first, then the panels. Leave electrical work to a qualified person.",
}


def tab_overview(result, settings, now, info):
    table, size = result["table"].loc[:now], settings["site"].capacity_kw
    row = table.iloc[-1]
    BOXES[info["state"]](f"**{info['label']}**\n\n{info['reason']}\n\n**What to do:** {NEXT_STEP[info['state']]}",
                         icon=ICONS[info["state"]])
    measured, expected = row["target"] * size, row["expected_kw"]
    a, b, c, d = st.columns(4)
    a.metric("Measured power", "No reading" if pd.isna(measured) else f"{measured:,.2f} kW")
    b.metric("Expected power", "Not available" if pd.isna(expected) else f"{expected:,.2f} kW")
    c.metric("Difference", "Not available" if pd.isna(row["loss"]) else f"{-row['loss'] * 100:+.1f}%",
             help="Compared with expected power. Negative means less than expected.")
    day = table[table.index.date == now.date()]
    missing = (day["expected_kw"] - day["target"] * size).where(day["state"].notna()).sum() * 5 / 60
    d.metric("Energy missing today", f"{max(missing, 0):,.1f} kWh",
             help="Expected minus measured energy so far today, counted only in enough sunlight.")
    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"Today so far, {now:%d %B %Y}")
        day = day.loc[day["sun_height"] > -0.05]
        if len(day) > 1:
            st.altair_chart(line_chart({"Expected": day["expected_kw"], "Measured": day["target"] * size},
                                       "Power, kW", {"Expected": BLUE, "Measured": ORANGE}), width="stretch")
        else:
            st.write("There is no daylight data yet on this day.")
    with right:
        st.subheader("Last 7 days")
        days = daily_summary({"table": table.loc[now.normalize() - pd.Timedelta(days=6):]})
        if days.empty:
            st.write("No day has been assessed yet.")
        else:
            st.altair_chart(daily_chart(days), width="stretch")


def tab_forecast(result, settings, now):
    site = settings["site"]
    st.subheader("Power over the next 60 minutes")
    ahead = forecast(result, site, get_models(), now)
    if ahead is None:
        st.info("No forecast at this time. It needs a full hour of readings and the sun above the horizon.")
        return
    power = result["table"]["target"] * site.capacity_kw
    past = power.loc[now - pd.Timedelta(hours=4):now]
    later = power.loc[now + pd.Timedelta(minutes=5):ahead.index[-1]]
    a, b, c = st.columns(3)
    a.metric("Now", f"{power.loc[now]:,.2f} kW" if pd.notna(power.loc[now]) else "No reading")
    b.metric("Forecast in 30 minutes", f"{ahead.iloc[5]:,.2f} kW")
    c.metric("Forecast in 60 minutes", f"{ahead.iloc[11]:,.2f} kW")
    lines = {"Measured": past, "Forecast": ahead}
    if later.notna().any():
        lines["What happened next"] = later
    st.altair_chart(line_chart(lines, "Power, kW", {"Measured": ORANGE, "Forecast": BLUE, "What happened next": AQUA},
                               now=now), width="stretch")
    st.caption("The forecast uses readings up to the dashed line only. It cannot see clouds coming, so sudden "
               "changes are missed." + (" “What happened next” is shown for comparison because this is past data."
                                        if later.notna().any() else ""))
    report = get_report("evaluation_results.json")
    if report:
        net, simple = report["forecast_2018"]["Network"]["MAE_%"], report["forecast_2018"]["No change, sun-adjusted"]["MAE_%"]
        st.caption(f"On NIST's 2018 test year the average error was {net:.1f}% of rated power, against {simple:.1f}% "
                   "for a simple “no change” rule that follows the sun. At the independent plant, the simple rule was "
                   "more accurate.")


def tab_warnings(result, labels, now, info):
    table, rules = result["table"].loc[:now], result["rules"]
    a, b, c = st.columns(3)
    a.metric("Warning level", f"{ICONS[info['state']]} {info['label'].split()[0] if info['state'] else info['label']}")
    recent = table["recent_loss"].iloc[-1]
    b.metric("Loss over the last hour", "Not available" if pd.isna(recent) else f"{recent * 100:.1f}%")
    c.metric("Abnormal for", f"{info['minutes'] // 60} h {info['minutes'] % 60} min" if info["minutes"] else "0 min",
             help="Since the current spell began today. Single better readings do not end a spell.")
    st.markdown(f"**Why:** {info['reason']}")

    st.subheader("Each day so far")
    days = daily_summary({"table": table})
    if days.empty:
        st.write("No day has been assessed yet.")
    else:
        st.altair_chart(daily_chart(days), width="stretch")
        st.dataframe(days.sort_values("Day", ascending=False), hide_index=True, width="stretch",
                     column_config={"Day": st.column_config.DateColumn(format="DD MMM YYYY"),
                                    "Loss (%)": st.column_config.NumberColumn(format="%.1f"),
                                    "Energy below expected (kWh)": st.column_config.NumberColumn(format="%.1f")})
    if labels is not None:
        today = labels[labels.index.date == now.date()]
        today = today[today > 0]
        if len(today):
            st.info(f"The plant's owners labelled inverter 1 as shaded from {today.index[0]:%H:%M} to "
                    f"{today.index[-1]:%H:%M} on this day. The models never see this label.")
        else:
            st.caption("The plant's owners did not label any shading on this day.")
    with st.expander("How the four levels work"):
        st.markdown(
            f"- **Normal:** the loss is within the usual range for this sunlight\n"
            f"- **Monitor:** the latest reading is past its limit, but the loss may be brief\n"
            f"- **Potential underperformance:** {rules['needed']} of the last {rules['look_back']} readings are past the limit\n"
            f"- **High underperformance:** as above with a loss of 25% or more, or half the power gone for 15 minutes\n\n"
            f"Nothing is assessed below {WARNING_MIN_WM2} W/m², so night never counts as a fault. "
            "A warning says that power is missing. It does not say why.")


def tab_environment(result, now):
    table = result["table"].loc[:now]
    row = table.iloc[-1]
    show = lambda value, unit: "No reading" if pd.isna(value) else f"{value:,.1f} {unit}"
    a, b, c = st.columns(3)
    a.metric("Sunlight on the panels", show(row["irradiance"], "W/m²"))
    b.metric("Panel temperature", show(row["panel_temp"], "°C"))
    c.metric("Air temperature", show(row["air_temp"], "°C"))
    span = st.segmented_control("Show", ["1 day", "3 days", "7 days"], default="1 day") or "1 day"
    part = table.loc[now - pd.Timedelta(days=int(span.split()[0])):]
    st.subheader("Sunlight")
    st.altair_chart(line_chart({"Sunlight": part["irradiance"]}, "W/m²", {"Sunlight": BLUE}, 220), width="stretch")
    st.subheader("Temperature")
    st.altair_chart(line_chart({"Panel": part["panel_temp"], "Air": part["air_temp"]}, "°C",
                               {"Panel": ORANGE, "Air": BLUE}, 220), width="stretch")


def tab_data(result, notes, settings):
    st.subheader("Data in use")
    table = result["table"]
    st.write(f"**{settings['site'].name}**, {table.index[0]:%d %b %Y} to {table.index[-1]:%d %b %Y}: "
             f"{len(table):,} five-minute periods, {int(table['state'].notna().sum()):,} with enough sunlight to assess.")
    if abs(result["factor"] - 1) > 1e-9:
        when = (f"the first days, up to {result['start_up_end'] - pd.Timedelta(days=1):%d %b %Y}"
                if result["start_up_end"] is not None else "earlier fault-free months")
        st.write(f"Expected power is multiplied by **{result['factor']:.3f}**, learned from {when}.")
    elif settings["uploaded"]:
        st.warning("The model has not been adjusted to your plant, so expect false alarms. If the first days of your "
                   "file are fault-free, enter how many in the sidebar.", icon="⚠️")
    for note in notes:
        st.write(f"- {note}")
    columns = ["irradiance", "air_temp", "panel_temp", "power_kw", "expected_kw", "loss", "state"]
    export = table[columns].copy()
    export["state"] = export["state"].map({0: "Normal", 1: "Monitor", 2: "Potential underperformance",
                                           3: "High underperformance"}).fillna("Not assessed")
    export = export.rename(columns={"loss": "loss_share", "state": "warning_state"}).round(4)
    st.download_button("Download results as CSV", export.to_csv(index_label="time"), "solarsentinel_results.csv", "text/csv")
    st.divider()
    format_help()


def tab_model():
    training, test = get_report("training_results.json"), get_report("evaluation_results.json")
    if not training or not test:
        st.warning("The results files are missing from the reports folder.")
        return
    st.subheader("The two models")
    warning, ahead = training["warning"], training["forecast"]
    st.dataframe(pd.DataFrame({
        "": ["Question", "Network", "Inputs", "Trained on"],
        "Warning model": ["What should power be now?", warning["chosen"].upper(),
                          "Past hour of sunlight, air and panel temperature, sun height", "NIST Ground array, 2015-2016, healthy days"],
        "Forecast model": ["What will power be in the next 60 minutes?", ahead["chosen"].upper(),
                           "The same, plus past power", "NIST Ground array, 2015-2016, healthy days"],
    }), hide_index=True, width="stretch")

    st.subheader("Accuracy on 2018, a year kept for testing")
    rows = [("Warning model", "Neural network", test["warning_2018_healthy"]["Network"]),
            ("Warning model", "Sunlight formula", test["warning_2018_healthy"]["Sunlight formula"])]
    rows += [("Forecast model", name.replace("Network", "Neural network"), values)
             for name, values in test["forecast_2018"].items()]
    st.dataframe(pd.DataFrame([{"Model": m, "Method": n, "MAE (% of rated)": v["MAE_%"],
                                "RMSE (% of rated)": v["RMSE_%"], "R²": v["R2"]} for m, n, v in rows]).round(3),
                 hide_index=True, width="stretch")
    st.caption("Warning model: healthy days only, because it predicts healthy power. Forecast model: all days. "
               "MAE is the average error. RMSE punishes large errors more. R² of 1 is perfect.")

    st.subheader("Finding real shading at an independent plant")
    found = pd.DataFrame([{
        "Method": name.replace("Network", "Neural network").removesuffix(", B"),
        "Precision": v["precision"], "Recall": v["recall"], "F1": v["F1"],
        "Shaded days caught": f"{v['shaded_days_caught']:.0f} of {v['shaded_days']:.0f}",
        "Other days with an alarm": f"{v['other_days_with_alarm']:.0f} of {v['other_days']:.0f}",
        "Median delay (min)": v["median_delay_min"]}
        for name, v in test["reunion_detection"].items() if name.endswith(", B")])
    st.dataframe(found.round(2), hide_index=True, width="stretch")
    st.caption("La Réunion, scored from February 2022, after adjusting expected power with one number. Precision is the "
               "share of alarms that were real. Recall is the share of shaded readings that were flagged.")

    st.subheader("Limits you should know")
    st.markdown(
        "- **Too many false alarms at new plants.** At the independent plant, both methods raised alarms on many days "
        "with no labelled shading. Treat warnings there as prompts to look, not as proof.\n"
        "- **The simple formula gave fewer false alarms there.** It is the default for plants other than NIST. Part of "
        "the reason is that its limits are looser in weak sun. That choice was made after seeing these results, so it "
        "still needs testing on another plant.\n"
        "- **Mornings and late afternoons are the weak spot.** At the independent plant, power was well below the "
        "expected level at those hours every month, and one adjustment number cannot correct that.\n"
        "- **It finds missing power, not causes.** It cannot tell dust from shading, wear or an inverter fault.\n"
        "- **It depends on good sensors.** A dirty or badly placed sunlight sensor will mislead it.\n"
        "- **It is an academic project** and has not been tested for commercial use.")


# ---------- Page ----------
def main():
    settings = sidebar()
    st.markdown("<style>.stMainBlockContainer{padding-top:3rem}</style>", unsafe_allow_html=True)
    st.header("Is this solar plant making the power it should?")
    st.write("SolarSentinel estimates what a healthy plant would make in the sunlight measured at its panels, and warns "
             "when real output stays lower.")
    if settings["uploaded"] and settings["content"] is None:
        st.info("Choose a CSV file in the sidebar, then describe the plant. The format is below.", icon="⬅️")
        format_help()
        return

    factor = 1.0
    adjustment = SAMPLES / "reunion_adjustment.json"
    if settings["file"].startswith("reunion") and adjustment.exists():
        factor = json.loads(adjustment.read_text())[settings["method"]]
    try:
        result, notes, labels = run(settings["file"], settings["content"], settings["site"], settings["method"],
                                    factor, settings["start_up"])
    except DataProblem as problem:
        st.error("**This file cannot be used yet.**\n\n" + "\n".join(f"- {m}" for m in problem.messages))
        format_help()
        return
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        st.error("This file could not be read as a CSV. Please save it as a comma-separated CSV and try again.")
        format_help()
        return
    except (FileNotFoundError, RuntimeError) as problem:
        st.error(f"The saved models could not be loaded. {problem}")
        return
    if not result["table"]["state"].notna().any():
        st.warning(f"Sunlight never reaches {WARNING_MIN_WM2} W/m² in this file, so no warning can be given.")
        return

    st.caption("🕘 **Replay of past data, not a live feed.** The page uses only the readings up to the moment you pick. "
               "Times are the plant's local time.")
    if settings["about"]:
        with st.expander("About this data"):
            st.write(settings["about"])
    now = choose_time(result, settings)
    info = status(result, now)
    tabs = st.tabs(["Overview", "Forecast", "Underperformance", "Environment", "Your data", "Model information"])
    with tabs[0]:
        tab_overview(result, settings, now, info)
    with tabs[1]:
        tab_forecast(result, settings, now)
    with tabs[2]:
        tab_warnings(result, labels, now, info)
    with tabs[3]:
        tab_environment(result, now)
    with tabs[4]:
        tab_data(result, notes, settings)
    with tabs[5]:
        tab_model()


main()
