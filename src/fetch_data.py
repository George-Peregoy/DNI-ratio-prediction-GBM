from dotenv import load_dotenv
import json
import os
from datetime import datetime, timedelta, timezone
import requests
import time

def fetch_data():
    """
    Fetch the raw data through an API call.

    Steps
    -----
    1. Load API from env.
    2. Set url variables.
    3. Fetch data.
    4. Dump data to json file.
    """
    
    load_dotenv()
    API_key = os.getenv("OPEN_WEATHER_API_KEY")

    if API_key is None:
        print(f"error reading API key")
        return

    lat = 38.9897
    lon = 76.9378
    interval = "1h"
    tz = "-05:00"
    
    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=120)

    os.makedirs("../data/raw_data", exist_ok=True)

    data = [] # stores data
    current_date = start_date
    while current_date <= end_date:
        date = current_date.strftime("%Y-%m-%d")
        url = f"https://api.openweathermap.org/energy/2.0/solar/interval_data?lat={lat}&lon={lon}&date={date}&interval={interval}&tz={tz}&appid={API_key}"
        response = requests.get(url)
        if response.status_code == 200:
            print(f"fetching {date}")
            data.append(response.json())

        else:
            print(f"failed to retrieve data for {date}: {response.status_code}")

        current_date += timedelta(days=1)
        time.sleep(1.1) # Used to avoid API call limit

    with open("../data/raw_data/solar_raw.json", "w") as f:
            print(f"Saving data to: {os.path.abspath('../data/raw_data/solar_raw.json')}")
            json.dump(data, f, indent=2)

if __name__=="__main__":
      fetch_data()