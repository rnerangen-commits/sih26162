import joblib
import pandas as pd
from sih26162_baseline import build_features

bundle = joblib.load("sih26162_random_forest.joblib")

combined = pd.read_csv("../Backend/combined_hotspots.csv")

featured = build_features(combined)

live = featured.loc[featured["is_live"]].copy()

live["prediction"] = bundle["model"].predict(live[bundle["features"]])

live.to_csv("live_predictions.csv", index=False)