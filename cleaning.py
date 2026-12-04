import pandas as pd


def clean_load(df, time_col, value_col):
    data = df[[time_col, value_col]].copy()
    data.columns = ["time", "load"]

    data["time"] = pd.to_datetime(data["time"], errors="coerce")
    data["load"] = pd.to_numeric(data["load"], errors="coerce")

    bad_timestamps = int(data["time"].isna().sum())
    data = data.dropna(subset=["time"])
    data = data.set_index("time").sort_index()

    if len(data) < 48:
        raise ValueError("The file has too few valid rows. At least 48 readings are needed.")

    step = data.index.to_series().diff().median()
    if step > pd.Timedelta(hours=1):
        raise ValueError("Readings are less frequent than hourly. This tool needs hourly data or finer.")

    duplicates = int(data.index.duplicated().sum())

    hourly = data["load"].resample("h").mean()
    missing_before = int(hourly.isna().sum())

    hourly = hourly.interpolate(limit=6, limit_area="inside")
    missing_after = int(hourly.isna().sum())

    report = {
        "rows_in": len(data),
        "bad_timestamps": bad_timestamps,
        "duplicate_timestamps": duplicates,
        "hours_total": len(hourly),
        "missing_hours_filled": missing_before - missing_after,
        "missing_hours_left": missing_after,
    }
    return hourly, report
