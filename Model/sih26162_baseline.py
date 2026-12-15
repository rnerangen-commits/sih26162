"""SIH26162 | First hotspot classification baseline.

Install: python -m pip install pandas scikit-learn
Demo:    python sih26162_baseline.py --demo
Train:   python sih26162_baseline.py hotspots.csv

Input CSV header:
site_id,acq_date,acq_time,daynight,frp,bright_ti4,industrial_distance_m,label

Use one VIIRS platform per dataset. Supply the full detection history, including
unlabeled rows, and leave their label blank. Supply a consistent site_id from a
spatial join or cluster, independent of the target labels. Keep all detections
for a single incident in the same site group. acq_date is YYYY-MM-DD, acq_time
is UTC HHMM, daynight is D or N, frp is in MW, bright_ti4 in kelvin, and
industrial_distance_m is distance to the nearest mapped industrial footprint
(0 inside, blank if unavailable). Missing radiometry may be left blank.

Allowed labels: industrial_fire, persistent_thermal_source,
unknown_thermal_anomaly. Match documented incidents to pixels in time and
space before assigning industrial_fire. Use independently verified recurring
sources for persistent_thermal_source and reviewed out-of-scope examples for
unknown_thermal_anomaly. Leave unresolved or unmatched rows unlabeled.
Preserve incident window details and label evidence alongside the source data.

Include at least 90 days of history before the first labeled date where
possible. Detected days count observed hotspots. They do not measure how
often the source was active when observations were unavailable.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline


LABELS = (
    "industrial_fire",
    "persistent_thermal_source",
    "unknown_thermal_anomaly",
)
FEATURES = [
    "frp", "bright_ti4", "industrial_distance_m", "is_night",
    "detected_days_30d", "previous_overpasses_90d", "frp_above_site_median",
]
REQUIRED = {"site_id", "acq_date", "acq_time", "daynight", "label", *FEATURES[:3]}


def build_features(rows):
    """Build historical features at the start of each observed overpass."""
    missing = REQUIRED - set(rows.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    rows = rows.reset_index(drop=True).copy()
    if rows["site_id"].isna().any() or rows["site_id"].str.strip().eq("").any():
        raise ValueError("All detections need a site_id, including history rows.")
    rows["site_id"] = rows["site_id"].str.strip()
    rows["daynight"] = rows["daynight"].str.strip().str.upper()
    if not rows["daynight"].isin(["D", "N"]).all():
        raise ValueError("Use D or N in daynight.")
    rows["label"] = rows["label"].astype("string").fillna("").str.strip()
    if not rows["label"].isin(["", *LABELS]).all():
        raise ValueError(f"Use blank labels or one of {', '.join(LABELS)}.")
    times = rows["acq_time"].astype("string").str.strip()
    if not times.str.fullmatch(r"\d{1,4}", na=False).all():
        raise ValueError("Use UTC acquisition time in HHMM format.")
    rows["timestamp"] = pd.to_datetime(
        rows["acq_date"] + " " + times.str.zfill(4),
        format="%Y-%m-%d %H%M", utc=True, errors="raise",
    )
    if rows["timestamp"].isna().any():
        raise ValueError("All detections need an acquisition date and time.")
    for column in FEATURES[:3]:
        rows[column] = pd.to_numeric(rows[column], errors="raise").astype(float)
        if np.isinf(rows[column]).any() or rows[column].lt(0).any():
            raise ValueError(f"{column} must be blank or a finite nonnegative number.")
    rows["is_night"] = rows["daynight"].eq("N").astype(int)
    for _, site in rows.groupby(["site_id", "daynight"], sort=False):
        # Compare daytime with daytime and nighttime with nighttime.
        # Use one median FRP per acquisition timestamp to limit pixel duplication.
        overpasses = site.groupby("timestamp")["frp"].median().to_frame()
        timestamps = overpasses.index
        times_ns = timestamps.to_numpy(dtype="datetime64[ns]")
        days = times_ns.astype("datetime64[D]")
        counts = []
        for position, timestamp in enumerate(times_ns):
            start = times_ns.searchsorted(timestamp - np.timedelta64(30, "D"))
            counts.append(np.unique(days[start:position]).size)
        overpasses["detected_days_30d"] = counts
        overpasses["previous_overpasses_90d"] = (
            overpasses["frp"].fillna(0).rolling("90D", closed="left").count().fillna(0)
        )
        # Require three earlier FRP values before using the site baseline.
        overpasses["median_frp_90d"] = overpasses["frp"].rolling(
            "90D", closed="left", min_periods=3
        ).median()
        history = overpasses.reindex(site["timestamp"])
        for column in ("detected_days_30d", "previous_overpasses_90d"):
            rows.loc[site.index, column] = history[column].to_numpy()
        rows.loc[site.index, "frp_above_site_median"] = (
            site["frp"].to_numpy() - history["median_frp_90d"].to_numpy()
        )
    return rows


def train_and_evaluate(rows):
    labeled = build_features(rows)
    labeled = labeled[labeled["label"].ne("")]
    sites_per_class = labeled.groupby("label")["site_id"].nunique().reindex(
        LABELS, fill_value=0
    )
    if sites_per_class.min() < 3:
        raise ValueError(
            "Provide labeled detections from at least three distinct sites per class "
            f"for this evaluation. Sites per class: {sites_per_class.to_dict()}"
        )

    features = labeled[FEATURES]
    labels = labeled["label"]
    sites = labeled["site_id"]
    predictions = pd.Series(index=labeled.index, dtype="object")
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for train, test in splitter.split(features, labels, groups=sites):
        if set(labels.iloc[train]) != set(LABELS):
            raise ValueError("A training fold lacks a class. Add sites for that class.")
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            RandomForestClassifier(
                n_estimators=200, min_samples_leaf=2,
                class_weight="balanced", random_state=42,
            ),
        )
        model.fit(features.iloc[train], labels.iloc[train])
        predictions.iloc[test] = model.predict(features.iloc[test])

    print(f"Site-held-out evaluation of {len(labeled)} labeled detections")
    print(f"Labeled sites per class: {sites_per_class.to_dict()}")
    print(classification_report(labels, predictions, labels=LABELS, zero_division=0))
    print("Confusion matrix (rows = actual, columns = predicted, label order as above)")
    print(confusion_matrix(labels, predictions, labels=LABELS))


def demo_rows():
    """Make a synthetic fixture with both recurring and first-time fires."""
    rng = np.random.default_rng(26162)
    rows = []
    for site_number in range(36):
        category = site_number // 12
        routine = category == 0 or (category == 1 and site_number % 2 == 0)
        distance = rng.uniform(0, 300) if category != 2 else rng.uniform(20, 3000)
        dates = [(day, "") for day in range(0, 45, 4)] if routine else []
        dates.append((48, LABELS[(1, 0, 2)[category]]))
        for day, label in dates:
            nominal_frp = 11 if routine else 6
            frp = rng.uniform(nominal_frp - 2, nominal_frp + 2)
            if label == "industrial_fire":
                frp += rng.uniform(9, 25)
            if label == "unknown_thermal_anomaly":
                frp += rng.uniform(2, 12)
            rows.append({
                "site_id": f"demo-{site_number:02}",
                "acq_date": (pd.Timestamp("2025-01-01") + pd.Timedelta(days=day))
                .strftime("%Y-%m-%d"),
                "acq_time": "1930",
                "daynight": "N",
                "frp": frp,
                "bright_ti4": 315 + frp + rng.normal(0, 5),
                "industrial_distance_m": distance,
                "label": label,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="SIH26162 hotspot classifier baseline")
    parser.add_argument("csv", nargs="?", help="CSV of detections and reviewed labels")
    parser.add_argument("--demo", action="store_true", help="Run a synthetic fixture")
    args = parser.parse_args()
    if bool(args.csv) == args.demo:
        parser.error("Provide either a CSV path or --demo.")
    if args.demo:
        print("Synthetic smoke test only. Scores do not estimate real-world accuracy.")
    try:
        rows = (
            demo_rows() if args.demo else
            pd.read_csv(args.csv, dtype={"site_id": "string", "acq_time": "string"})
        )
        train_and_evaluate(rows)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()

