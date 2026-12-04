import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

TARGET = "load"


def make_model():
    return lgb.LGBMRegressor(
        num_leaves=63,
        learning_rate=0.05,
        n_estimators=500,
        random_state=42,
        verbose=-1,
    )


def train_model(data):
    data = data.dropna()
    if len(data) < 24 * 30:
        raise ValueError("Not enough data after cleaning. At least 30 days of hourly readings are needed.")

    cols = [c for c in data.columns if c != TARGET]

    holdout = min(24 * 365, len(data) // 5)
    train = data.iloc[:-holdout]
    test = data.iloc[-holdout:]

    check_model = make_model()
    check_model.fit(train[cols], train[TARGET])
    pred = check_model.predict(test[cols])

    metrics = {
        "mae": float(mean_absolute_error(test[TARGET], pred)),
        "baseline_mae": float(mean_absolute_error(test[TARGET], test["lag_24"])),
        "mean_load": float(test[TARGET].mean()),
        "holdout_hours": int(holdout),
    }

    final_model = make_model()
    final_model.fit(data[cols], data[TARGET])
    return final_model, cols, metrics
