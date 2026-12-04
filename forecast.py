import pandas as pd

from features import build_features


def forecast_next_day(model, cols, load, weather=None, holidays=None):
    last_time = load.index[-1]
    future_index = pd.date_range(last_time + pd.Timedelta(hours=1), periods=24, freq="h")

    extended = pd.concat([load, pd.Series(float("nan"), index=future_index)])
    extended.name = "load"

    data = build_features(extended, weather=weather, holidays=holidays)
    future = data.loc[future_index]

    missing = [c for c in cols if future[c].isna().any()]
    if missing:
        raise ValueError(
            "Some inputs for the next 24 hours are missing: " + ", ".join(missing)
            + ". Weather for these hours may not be available yet."
        )

    pred = model.predict(future[cols])
    return pd.Series(pred, index=future_index, name="forecast")
