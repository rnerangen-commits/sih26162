import os
import requests
import pandas as pd

from io import StringIO
from datetime import timedelta

MAP_KEY = os.environ["FIRMS_MAP_KEY"]
SOURCE = "VIIRS_NOAA20_NRT"
AREA = "67,6,98,38"

BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api"

live = pd.read_csv("live_hotspots.csv")

# Start 90 days before the earliest live observation
end_date = pd.to_datetime(live["acq_date"]).min().date()
start_date = end_date - timedelta(days=90)

# Check whether NASA has the required historical dates
url = f"{BASE_URL}/data_availability/csv/{MAP_KEY}/{SOURCE}"
availability = pd.read_csv(url)

print(availability)

available_from = pd.to_datetime(
    availability["min_date"].iloc[0]
).date()

available_until = pd.to_datetime(
    availability["max_date"].iloc[0]
).date()

if start_date < available_from or end_date - timedelta(days=1) > available_until:
    raise SystemExit(
        "Requested dates are not fully available in NRT."
        " Standard processing data may also be needed."
    )

all_data = []

current_date = start_date

while current_date < end_date:

    days = min(5, (end_date - current_date).days)

    url = (
        f"{BASE_URL}/area/csv/{MAP_KEY}/{SOURCE}"
        f"/{AREA}/{days}/{current_date}"
    )

    response = requests.get(url, timeout=60)

    if response.status_code != 200:
        raise SystemExit("Historical data request failed.")

    df = pd.read_csv(StringIO(response.text))

    if not {"latitude", "longitude", "acq_date"}.issubset(df.columns):
        raise SystemExit("Invalid response from NASA.")

    all_data.append(df)

    print(current_date, "Hotspots:", len(df))

    current_date += timedelta(days=days)

history = pd.concat(all_data, ignore_index=True)

history.to_csv("historical_hotspots.csv", index=False)

print("Total historical hotspots:", len(history))