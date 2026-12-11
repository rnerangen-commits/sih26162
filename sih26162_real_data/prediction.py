import joblib
from sih26162_baseline import build_features

bundle = joblib.load("sih26162_real_data/sih26162_random_forest.joblib")

featured = build_features(combined)
live = featured.loc[featured["is_live"]].copy()
live["prediction"] = bundle["model"].predict(live[bundle["features"]])

live.to_csv("live_predictions.csv", index=False)