import os
import requests
import pandas as pd
from io import StringIO

MAP_KEY = os.environ["FIRMS_MAP_KEY"]

SOURCE = "VIIRS_NOAA20_NRT"

AREA = "67,6,98,38"

DAY_RANGE = 3

url = (
    f"https://firms.modaps.eosdis.nasa.gov"
    f"/api/area/csv/{MAP_KEY}/{SOURCE}/{AREA}/{DAY_RANGE}"
)

response = requests.get(url, timeout=60)
print(response.status_code)
print("NASA says:", response.text.replace(MAP_KEY, "[REDACTED]").strip()[:300])
if response.status_code == 200:
    df = pd.read_csv(StringIO(response.text))
    print(df.shape)
    print(df.columns.tolist())
    print(df["acq_date"].max())
    if {"latitude", "longitude"}.issubset(df.columns):
        print(df.head())
        print("Total hotspots:", len(df))
        df.to_csv("live_hotspots.csv", index=False)
    else:
        print("NASA did not return valid hotspot data.")
else:
    print("Failed to fetch data:", response.status_code)