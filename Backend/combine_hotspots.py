import argparse

import pandas as pd


def read_hotspots(path, *, is_live):
    df = pd.read_csv(path, dtype={"acq_time": "string"})

    # Keep acquisition times in HHMM format, including leading zeros.
    df["acq_time"] = df["acq_time"].str.strip().str.zfill(4)
    df["satellite"] = df["satellite"].str.strip().str.upper()
    df["is_live"] = is_live
    return df


def main():
    parser = argparse.ArgumentParser(description="Combine historical and live FIRMS data")
    parser.add_argument("history_csv", help="Path to the 90-day history CSV")
    parser.add_argument("live_csv", help="Path to the live hotspots CSV")
    args = parser.parse_args()

    history = read_hotspots(args.history_csv, is_live=False)
    live = read_hotspots(args.live_csv, is_live=True)

    combined = pd.concat([history, live], ignore_index=True)

    # Live rows come last, so a detection in both files keeps is_live=True.
    combined = combined.drop_duplicates(
        subset=["satellite", "acq_date", "acq_time", "latitude", "longitude"],
        keep="last",
    ).sort_values(["acq_date", "acq_time"])

    combined.to_csv("combined_hotspots.csv", index=False)

    print(f"History input: {len(history):,} rows")
    print(f"Live input: {len(live):,} rows")
    print(f"Saved: {len(combined):,} unique rows to combined_hotspots.csv")
    print(f"Live rows to predict: {combined['is_live'].sum():,}")


if __name__ == "__main__":
    main()