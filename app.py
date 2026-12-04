import pandas as pd
import requests
import streamlit as st

from cleaning import clean_load
from features import build_features
from forecast import forecast_next_day
from model import train_model
from weather import get_weather_combined, search_places
from holiday_utils import get_holiday_dates
from streamlit_searchbox import st_searchbox

st.set_page_config(page_title="Electricity Load Forecaster", layout="wide")


@st.cache_data(ttl=3600, show_spinner=False)
def cached_places(name):
    return search_places(name)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_weather(lat, lon, start, end):
    return get_weather_combined(lat, lon, start, end)

def suggest_places(term):
    term = term.strip()
    if len(term) < 3:
        return []
    try:
        places = cached_places(term)
    except requests.RequestException:
        return []
    return [(p["label"], p) for p in places]

def show_results(res):
    report = res["report"]
    metrics = res["metrics"]
    load = res["load"]
    forecast = res["forecast"]

    st.subheader("Data cleaning report")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hours in cleaned data", f"{report['hours_total']:,}")
    c2.metric("Duplicate timestamps merged", report["duplicate_timestamps"])
    c3.metric("Missing hours filled", report["missing_hours_filled"])
    c4.metric("Missing hours left", report["missing_hours_left"])
    if report["bad_timestamps"] > 0:
        st.warning(f"{report['bad_timestamps']} rows had an unreadable time and were removed.")

    mae = metrics["mae"]
    base = metrics["baseline_mae"]
    pct = mae / metrics["mean_load"] * 100

    st.subheader("How accurate is the model?")
    m1, m2, m3 = st.columns(3)
    m1.metric("Model error (MAE)", f"{mae:,.0f}")
    m2.metric("'Same as yesterday' error", f"{base:,.0f}")
    m3.metric("Model error as % of average load", f"{pct:.1f}%")

    if mae < base:
        st.success(f"The model's error is {(1 - mae / base) * 100:.0f}% lower than simply copying yesterday.")
    else:
        st.warning("On your data, the model is not better than simply copying yesterday.")

    st.caption(
        f"Error is measured on the last {metrics['holdout_hours']:,} hours of your data, "
        "which the model did not see during this check, in the same unit as your file. "
        "The final model is then trained on all your data."
    )

    if res["used_weather"]:
        st.caption(
            f"Weather for {res['place']} was used. In this accuracy check it is the weather that "
            "actually happened, so real-world accuracy with forecasted weather will be somewhat lower."
        )
    elif res["weather_note"] is not None:
        st.warning(res["weather_note"])
    else:
        st.caption("No location was given, so the model used only your past consumption.")

    if res["holiday_country"] is not None:
        st.caption(
            f"Public holidays of country code {res['holiday_country']} were used as an input. "
            "Dates come from the open-source 'holidays' library and may not match every workplace."
        )

    st.subheader("Last 14 days of consumption")
    st.line_chart(load.tail(24 * 14))

    st.subheader("Forecast for the next 24 hours")
    if forecast is None:
        st.warning(res["forecast_note"])
    else:
        history = load.tail(24 * 3).rename("actual")
        st.line_chart(pd.concat([history, forecast], axis=1))

        if res["used_weather"] and res["recent_file"]:
            note = "Weather for these hours comes from Open-Meteo's recent and forecast data."
        elif res["used_weather"]:
            note = (
                "Your file ends in the past, so the weather used here is the weather that "
                "actually happened. A real forecast would be less accurate."
            )
        else:
            note = "This forecast uses only your own past consumption."
        st.caption("The forecast covers the 24 hours right after the last reading in your file. " + note)
        st.dataframe(forecast.round(0).to_frame())

    if res["used_weather"]:
        st.caption("Weather data by [Open-Meteo.com](https://open-meteo.com/)")


st.title("Electricity Load Forecaster")
st.write(
    "Upload your hourly electricity consumption as a CSV file. "
    "The tool cleans it, trains a forecasting model on it, and shows how accurate the model is. "
    "Adding a location lets the model use weather."
)

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded is not None:
    file_key = (uploaded.name, uploaded.size)

    try:
        raw = pd.read_csv(uploaded)
    except Exception:
        st.error("This file could not be read as a CSV.")
        st.stop()

    if len(raw.columns) < 2:
        st.error("The file needs at least two columns: time and consumption.")
        st.stop()

    st.subheader("Preview")
    st.dataframe(raw.head(10))

    columns = list(raw.columns)
    time_col = st.selectbox("Which column is the time?", columns, index=0)
    value_col = st.selectbox("Which column is the consumption?", columns, index=1)

    st.subheader("Weather (optional)")
    place = st_searchbox(
        suggest_places,
        placeholder="Start typing a city, e.g. Columbus",
        label="City or town where the load is located",
        key="place_search",
    )
    st.caption("Type at least 3 letters, then pick from the list. Add a state or country after a comma to narrow it, e.g. Columbus, Ohio.")
    st.caption("Weather is matched to your file by clock time, so the times in your file should be in the local time of the place you pick. If they are in another time zone, the weather will be shifted by a few hours.")
    if st.button("Run analysis"):
        if time_col == value_col:
            st.error("Choose two different columns.")
            st.stop()

        weather = None
        weather_note = None
        holiday_dates = None

        try:
            with st.spinner("Cleaning the data..."):
                load, report = clean_load(raw, time_col, value_col)

            if place is not None:
                with st.spinner("Downloading weather data..."):
                    start = load.index.min().strftime("%Y-%m-%d")
                    end = (load.index.max() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
                    try:
                        weather = cached_weather(place["lat"], place["lon"], start, end)
                    except (requests.RequestException, ValueError):
                        weather_note = "Weather could not be downloaded, so the analysis ran without it."

                holiday_dates = get_holiday_dates(
                    place.get("country_code"),
                    load.index.min().year,
                    load.index.max().year + 1,
                )

            with st.spinner("Training the model (this can take up to a minute)..."):
                data = build_features(load, weather=weather, holidays=holiday_dates)
                model, cols, metrics = train_model(data)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        forecast = None
        forecast_note = None
        try:
            forecast = forecast_next_day(model, cols, load, weather, holiday_dates)
        except ValueError as e:
            forecast_note = str(e)

        today = pd.Timestamp.today().normalize()
        st.session_state["result"] = {
            "file_key": file_key,
            "report": report,
            "metrics": metrics,
            "load": load,
            "forecast": forecast,
            "forecast_note": forecast_note,
            "used_weather": weather is not None,
            "weather_note": weather_note,
            "place": place["label"] if place is not None else None,
            "recent_file": load.index.max() >= today - pd.Timedelta(days=7),
            "holiday_country": place.get("country_code") if holiday_dates is not None else None,
        }

    result = st.session_state.get("result")
    if result is not None and result["file_key"] == file_key:
        show_results(result)
