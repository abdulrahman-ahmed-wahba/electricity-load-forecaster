import pandas as pd


def build_features(load, weather=None, holidays=None):
    data = load.to_frame("load")

    data["hour"] = data.index.hour
    data["dayofweek"] = data.index.dayofweek
    data["month"] = data.index.month
    data["dayofyear"] = data.index.dayofyear

    data["lag_24"] = data["load"].shift(24)
    data["lag_48"] = data["load"].shift(48)
    data["lag_168"] = data["load"].shift(168)
    data["roll_mean_24"] = data["load"].shift(24).rolling(24).mean()

    if holidays is not None:
        holiday_dates = pd.DatetimeIndex(holidays)
        data["is_holiday"] = data.index.normalize().isin(holiday_dates).astype(int)

    if weather is not None:
        w = weather[["temp", "humidity", "wind", "cloud"]].copy()
        w["hdd"] = (18 - w["temp"]).clip(lower=0)
        w["cdd"] = (w["temp"] - 18).clip(lower=0)
        w["temp_lag_24"] = w["temp"].shift(24)
        w["temp_mean_24"] = w["temp"].rolling(24).mean()
        w["temp_mean_72"] = w["temp"].rolling(72).mean()
        data = data.join(w)

    return data
