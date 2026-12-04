import time

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
VARIABLES = "temperature_2m,relative_humidity_2m,wind_speed_10m,cloud_cover"


def _hourly_to_frame(payload):
    w = pd.DataFrame(payload["hourly"])
    w["time"] = pd.to_datetime(w["time"])
    w = w.set_index("time")
    w = w.rename(columns={
        "temperature_2m": "temp",
        "relative_humidity_2m": "humidity",
        "wind_speed_10m": "wind",
        "cloud_cover": "cloud",
    })
    return w


def search_places(name, count=5):
    params = {"name": name, "count": count, "language": "en", "format": "json"}
    r = requests.get(GEOCODING_URL, params=params, timeout=30)
    r.raise_for_status()

    places = []
    for p in r.json().get("results", []):
        parts = [p.get("name"), p.get("admin1"), p.get("country")]
        label = ", ".join([x for x in parts if x])
        places.append({
            "label": label,
            "lat": p["latitude"],
            "lon": p["longitude"],
            "country_code": p.get("country_code"),
        })

    return places


def fetch_weather_chunk(lat, lon, start, end):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": VARIABLES,
        "timezone": "auto",
    }
    r = requests.get(ARCHIVE_URL, params=params, timeout=60)
    r.raise_for_status()
    return _hourly_to_frame(r.json())


def get_weather(lat, lon, start, end):
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()

    last_available = pd.Timestamp.today().normalize() - pd.Timedelta(days=7)
    end = min(end, last_available)
    if start > end:
        raise ValueError("No historical weather is available for these dates.")

    parts = []
    for year in range(start.year, end.year + 1):
        chunk_start = max(start, pd.Timestamp(year=year, month=1, day=1))
        chunk_end = min(end, pd.Timestamp(year=year, month=12, day=31))
        parts.append(
            fetch_weather_chunk(
                lat, lon,
                chunk_start.strftime("%Y-%m-%d"),
                chunk_end.strftime("%Y-%m-%d"),
            )
        )
        time.sleep(1)

    return pd.concat(parts)


def get_recent_weather(lat, lon, past_days=14, forecast_days=3):
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": VARIABLES,
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "auto",
    }
    r = requests.get(FORECAST_URL, params=params, timeout=60)
    r.raise_for_status()
    return _hourly_to_frame(r.json())


def get_weather_combined(lat, lon, start, end):
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    today = pd.Timestamp.today().normalize()
    archive_end = min(end, today - pd.Timedelta(days=7))

    parts = []
    if start <= archive_end:
        parts.append(get_weather(lat, lon, start, archive_end))
    if end > archive_end:
        parts.append(get_recent_weather(lat, lon))

    weather = pd.concat(parts).sort_index()
    weather = weather[~weather.index.duplicated(keep="last")]
    return weather.loc[start:end + pd.Timedelta(hours=23)]
