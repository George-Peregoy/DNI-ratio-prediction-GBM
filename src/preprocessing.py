import pandas as pd
from datetime import datetime
import os
import json

def process():
    """
    Imports raw json file and exports processed csv.

    Steps
    -----
    1. Import raw data.
    2. Normalize json file.
    3. Drop metadata and irrelevant columns.
    4. Make time features numeric.
    5. Drop time features.
    6. Shuffle data by date.
    7. Export data to csv.
    """

    # import data
    try:
        with open("data/raw_data/solar_raw.json") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"fetch data must be run before preprocessing")
        return

    # make file readable
    df = pd.json_normalize(data, record_path=["intervals"], meta=["date", "lat", "lon", "tz", "sunrise", "sunset"])
    df = df.rename(columns={
    "avg_irradiance.clear_sky.ghi" : "avg_ghi_clear",
    "avg_irradiance.clear_sky.dni" : "avg_dni_clear",
    "avg_irradiance.clear_sky.dhi" : "avg_dhi_clear",
    "avg_irradiance.cloudy_sky.ghi" : "avg_ghi_cloudy",
    "avg_irradiance.cloudy_sky.dni" : "avg_dni_cloudy",
    "avg_irradiance.cloudy_sky.dhi" : "avg_dhi_cloudy",
    "max_irradiance.clear_sky.ghi" : "max_ghi_clear",
    "max_irradiance.clear_sky.dni" : "max_dni_clear",
    "max_irradiance.clear_sky.dhi" : "max_dhi_clear",
    "max_irradiance.cloudy_sky.ghi" : "max_ghi_cloudy",
    "max_irradiance.cloudy_sky.dni" : "max_dni_cloudy",
    "max_irradiance.cloudy_sky.dhi" : "max_dhi_cloudy",
    "irradiation.clear_sky.ghi" : "ghi_clear",
    "irradiation.clear_sky.dni" : "dni_clear",
    "irradiation.clear_sky.dhi" : "dhi_clear",
    "irradiation.cloudy_sky.ghi" : "ghi_cloudy",
    "irradiation.cloudy_sky.dni" : "dni_cloudy",
    "irradiation.cloudy_sky.dhi" : "dhi_cloudy"
    })

    # drop metadata and irrelevant columns
    drop_columns = (["lat", "lon", "tz", "avg_ghi_clear", "avg_dni_clear", "avg_dhi_clear", "avg_ghi_cloudy", "avg_dni_cloudy",
                    "avg_dhi_cloudy", "max_ghi_clear", "max_dni_clear", "max_dhi_clear", "max_ghi_cloudy", "max_dni_cloudy", "max_dhi_cloudy"])
    df = df.drop(columns=drop_columns)

    # convert date and time into usable metrics
    df["day_length_hours"] = df.apply(lambda row: (datetime.strptime(row["sunset"], "%Y-%m-%dT%H:%M:%S") -
                                                (datetime.strptime(row["sunrise"], "%Y-%m-%dT%H:%M:%S"))).total_seconds() / 3600, axis=1)

    df["hour_start"] = df["start"].apply(lambda x: int(x[:2]) + int(x[3:]) / 60)
    df["hour_end"] = df["end"].apply(lambda x: int(x[:2]) + int(x[3:]) / 60)

    # create target values
    df["dni_ratio"] = (df["dni_cloudy"] / df["dni_clear"]).mask(df["dni_clear"] == 0, 0)

    # drop columns used for transforming data
    drop_columns = ["sunrise", "sunset", "start", "end", "dni_clear", "dni_cloudy"]
    df = df.drop(columns=drop_columns)

    # shuffle data
    df = df.groupby("date", group_keys=False)[df.columns].apply(lambda x: x.sample(frac= 1, random_state= 81)).reset_index(drop=True)
    days = df["date"].unique()

    train_dates = days[:int(len(days) * 0.7)]
    val_days = days[int(len(days) * 0.7):int(len(days) * 0.85)]
    test_days = days[int(len(days) * 0.85):]

    df_train = df[df["date"].isin(train_dates)].drop(columns=["date"])
    df_val = df[df["date"].isin(val_days)].drop(columns=["date"])
    df_test = df[df["date"].isin(test_days)].drop(columns=["date"])

    # export data
    os.makedirs("data/processed_data", exist_ok=True)
    df_train.to_csv("data/processed_data/training_data.csv", index=False)
    df_val.to_csv("data/processed_data/validation_data.csv", index=False)
    df_test.to_csv("data/processed_data/testing_data.csv", index=False)

if __name__=="__main__":
    process()