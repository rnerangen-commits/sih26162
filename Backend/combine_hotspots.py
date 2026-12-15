import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Read both datasets
historical = pd.read_csv(
    BASE_DIR / "historical_hotspots.csv",
    dtype={"acq_time": str}
)

live = pd.read_csv(
    BASE_DIR / "live_hotspots.csv",
    dtype={"acq_time": str}
)

# Combine both datasets
historical["is_live"] = False
live["is_live"] = True
combined = pd.concat([historical, live], ignore_index=True)

# Add missing columns
if "industrial_distance_m" not in combined.columns:
    combined["industrial_distance_m"] = float("nan")

if "label" not in combined.columns:
    combined["label"] = ""

# Generate geographical site IDs
if "site_id" not in combined.columns:
    combined["site_id"] = ""

missing = combined["site_id"].fillna("").str.strip().eq("")

combined.loc[missing, "site_id"] = combined.loc[missing].apply(
    lambda row: f"grid_{row['latitude']:.2f}_{row['longitude']:.2f}",
    axis=1
)

# Save the updated dataset
combined.to_csv(
    BASE_DIR / "combined_hotspots.csv",
    index=False
)

print("Total hotspots:", len(combined))
print("Columns:", combined.columns.tolist())
print("Combined CSV saved successfully.")