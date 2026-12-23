# Electricity Load Forecaster

A Streamlit app that takes a CSV of hourly electricity consumption, cleans it,
trains a LightGBM forecasting model on it, checks how accurate the model is, and
forecasts the next 24 hours.

**Live demo:** https://electricity-load-forecaster-ml.streamlit.app/

![Electricity Load Forecaster demo](assets/electricity_load_forecaster_demo.gif)
![Inputs: upload a file and pick a city](assets/app-screenshot-1.png)
![Results: accuracy and 24-hour forecast](assets/app-screenshot-2.png)

The accuracy check is the point of the app: it is always computed on your own file,
on the most recent part of it that the model did not see, and it is always compared
with the simplest possible forecast ("same hour as yesterday").

## What it does

1. **Upload** a CSV and choose which column is the time and which is the consumption.
2. **Cleaning.** Duplicate timestamps are merged, missing hours are filled by
   interpolation (up to 6 hours in a row), readings finer than hourly are averaged to
   hourly, and a report shows exactly what was changed. Files that are too short or
   less frequent than hourly are rejected with a clear message.
3. **Optional location.** Type a city (with autocomplete) and the model also uses
   weather (temperature, humidity, wind, cloud cover) and the public holidays of that
   country.
4. **Accuracy check.** The model is trained on all but the last part of your data
   (up to one year) and tested on that last part. The error (MAE, mean absolute error,
   in the same unit as your file) is shown next to the error of "same as yesterday".
   The final model is then trained on all of your data.
5. **Forecast** for the 24 hours right after the last reading in your file.

## How leakage is avoided

- The split is by time: the past is used for training, the future for testing.
  Rows are never shuffled.
- Every feature built from consumption looks back at least 24 hours
  (`lag_24`, `lag_48`, `lag_168`, and a rolling mean that ends 24 hours earlier), so
  the same features are available when forecasting a day ahead.

## Features used by the model

- Time: hour, day of week, month, day of year
- Consumption history: same hour 1, 2 and 7 days earlier; mean of the 24 hours that
  ended 24 hours earlier
- Public holidays (optional)
- Weather (optional): temperature, humidity, wind, cloud cover; heating and cooling
  degrees (distance below or above 18 C); temperature 24 hours earlier; mean
  temperature over the previous 24 and 72 hours

## Results during development

Developed on 14 years of hourly load for one US utility region (AEP), taken from the
public [Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
dataset on Kaggle, originally from PJM Interconnection (data is not included in this
repository). Numbers below are on a test year that was kept aside
(August 2017 to August 2018):

| Method | Error (MAE, MW) |
|---|---|
| Same hour as yesterday | about 930 |
| Model using consumption history only | about 720 |
| Model with weather and holidays, using the weather that actually happened | about 410 (2.7% of average load) |
| Same model, with random errors added to all weather inputs (about 1 to 3 degrees of temperature error) | about 430 to 550 |

The weather and holiday features were chosen, and the model settings were tuned, with
time-series cross-validation on the data before the test year.

## Limitations

- **Not tested on a real factory.** The model was developed on a whole utility region.
  Accuracy on other data can be very different, which is why the app measures
  accuracy on your own file each time.
- **Weather in the accuracy check is the weather that actually happened.** Real
  forecasts are less accurate, so real-world error will be higher. The simulated
  errors above are random and independent for each hour, which is probably milder than
  real forecast errors.
- **If your file ends in the past,** the 24-hour forecast uses the weather that
  actually happened as a stand-in for a forecast, and the app says so.
- **Holiday dates** come from the open-source `holidays` library. Some dates (for
  example some Islamic holidays) are estimates, and holidays may not match every
  workplace.
- **Time zone:** the app assumes the timestamps in your file are in the local time of
  the place you choose.
- **Outages** in your data are not detected; they look like low consumption.
- **The test set was looked at once early in development,** before the final design
  was fixed, so the test numbers are slightly optimistic.
- A new model is trained on every run; nothing is saved between runs.

## Project structure

| File | What it does |
|---|---|
| `app.py` | The Streamlit interface |
| `cleaning.py` | Validates and cleans the uploaded data |
| `features.py` | Builds time, consumption-history, holiday and weather features |
| `weather.py` | Place search and weather download (Open-Meteo) |
| `holiday_utils.py` | Public holiday dates for a country |
| `model.py` | Trains the model and measures accuracy |
| `forecast.py` | Forecasts the next 24 hours |

## Run locally

```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Data sources

- Electricity consumption: [PJM Hourly Energy Consumption on Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption).
  The data originally comes from PJM Interconnection.
- Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Place search
  uses the Open-Meteo Geocoding API (GeoNames data). Open-Meteo's free API is for
  non-commercial use; read their terms before using this app commercially.
- Public holidays from the [`holidays`](https://github.com/vacanza/python-holidays)
  library.

## Ideas for next steps

- Detect outages and treat them as missing data
- Evaluate on real factory data
- Train with archived weather forecasts instead of actual weather
- Suggest when to run flexible machines to lower the electricity bill
