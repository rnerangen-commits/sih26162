"""Train and evaluate the SIH26162 pilot Random Forest on the accompanying CSV."""
from pathlib import Path
import json

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from sih26162_baseline import FEATURES, LABELS, build_features


def new_model():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        ),
    )


def main():
    folder = Path(__file__).resolve().parent
    records = pd.read_csv(
        folder / "hotspots.csv", dtype={"site_id": "string", "acq_time": "string"}
    )
    featured = build_features(records)
    labeled = featured.loc[featured["label"].ne("")].copy()
    features = [feature for feature in FEATURES if labeled[feature].notna().any()]
    sites = labeled[["site_id", "label"]].drop_duplicates().reset_index(drop=True)
    if sites["site_id"].duplicated().any():
        raise ValueError("For this pilot evaluator each site must have one reviewed class.")
    sites_per_class = sites["label"].value_counts().reindex(LABELS, fill_value=0)
    if sites_per_class.min() < 3:
        raise ValueError("Three distinct sites per class are required for the three folds.")

    # Stratify on sites so each class is represented in every held-out fold.
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    folds = []
    for number, (train_indices, test_indices) in enumerate(
        splitter.split(sites, sites["label"]), start=1
    ):
        training_sites = sites.iloc[train_indices]["site_id"]
        testing_sites = sites.iloc[test_indices]["site_id"]
        assert set(training_sites).isdisjoint(testing_sites)
        train = labeled["site_id"].isin(training_sites)
        test = labeled["site_id"].isin(testing_sites)
        model = new_model()
        model.fit(labeled.loc[train, features], labeled.loc[train, "label"])
        labeled.loc[test, "predicted"] = model.predict(labeled.loc[test, features])
        labeled.loc[test, "fold"] = number
        folds.append({"fold": number, "held_out_sites": testing_sites.tolist()})

    assert labeled["predicted"].notna().all()
    actual = labeled["label"]
    predicted = labeled["predicted"]
    report = classification_report(actual, predicted, labels=LABELS, zero_division=0,
                                   output_dict=True)
    matrix = confusion_matrix(actual, predicted, labels=LABELS).tolist()
    result = {
        "total_hotspot_rows": len(records),
        "labeled_hotspots": len(labeled),
        "sites_per_class": sites_per_class.to_dict(),
        "features": features,
        "excluded_features": [feature for feature in FEATURES if feature not in features],
        "class_order": list(LABELS),
        "held_out_metrics": report,
        "confusion_matrix": matrix,
        "folds": folds,
        "sklearn_version": sklearn.__version__,
    }
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    labeled[["site_id", "country", "acq_date", "acq_time", "label", "predicted", "fold"]].to_csv(
        folder / "held_out_predictions.csv", index=False
    )
    final = new_model().fit(labeled[features], actual)
    joblib.dump({"model": final, "features": features, "classes": final.classes_.tolist(),
                 "sklearn_version": sklearn.__version__},
                folder / "sih26162_random_forest.joblib", compress=3)
    print(classification_report(actual, predicted, labels=LABELS, zero_division=0))
    print("Rows = actual classes, columns = predictions")
    print(matrix)


if __name__ == "__main__":
    main()
