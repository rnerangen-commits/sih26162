# SIH26162 real-data Random Forest pilot

This experiment uses historical Suomi-NPP VIIRS detections from a public mirror of NASA FIRMS standard archive files. The CSV contains the regional observations selected for this pilot, including unlabeled history up to 90 days before each label window. A history window can contain zero detections. A blank label keeps that row out of model fitting while allowing it to contribute to earlier-detection features for later rows.

## Files

| File | Contents |
|---|---|
| hotspots.csv | Satellite records, training labels, matching criteria, and source links |
| train.py | One-command fit, site-held-out evaluation, and model export |
| sih26162_baseline.py | Original feature builder and synthetic demo |
| sih26162_random_forest.joblib | Final pilot model trained on all labeled rows and its feature names |
| evaluation.json | Evaluation metrics, confusion matrix, and site assignments for each fold |
| held_out_predictions.csv | One held-out prediction per labeled row |
| requirements.txt | Versions used to train and serialize the model |

## Run the experiment

Use Python 3.12 and run these commands from the extracted folder.

```powershell
python -m pip install -r requirements.txt
python train.py
```

The script rebuilds the model, evaluation, and predictions in that folder. The model accepts feature rows produced by `build_features` in `sih26162_baseline.py`. The required feature order is recorded in `evaluation.json` and the saved model bundle.

## How the labels were made

- **Industrial fire.** Documented facility incidents were matched to detections in a narrow time window and within a stated radius of a reported well or facility reference location. The pilot includes Baghjan-5 in India, Balongan refinery in Indonesia, and Chemtool and Moss Landing in the United States. Locations and windows were reviewed manually. Labels are provisional because a satellite pixel can cover multiple heat sources.
- **Persistent thermal source.** Indian onshore gas flares in the World Bank location catalogue had positive estimated flaring in 2018 through 2021. Selected sites were separated by at least 25 km from each other and Baghjan-5. The catalogue also uses satellite evidence, so these are proxy labels for routine flaring. Each site contributes at most eight labeled overpasses.
- **Unknown thermal anomaly.** This class is represented by detections near clusters from documented Indian wildfires in Dzukou, Similipal, and Bandhavgarh. They are out of scope for industrial fire and routine flaring. This pilot provides no evidence about performance on other unknown anomaly types.
- The nearest eligible detection to a reference point was labeled per acquisition time within a site. Other detections retained for history remain unlabeled. FIRMS confidence and type fields are retained for inspection.
- Local OpenStreetMap polygons are recorded as audit context where available. The pilot leaves the model's industrial distance feature blank and excludes it from fitting because consistent historical mapping was unavailable. Local OSM extracts may postdate an incident. Map data © OpenStreetMap contributors, ODbL, https://www.openstreetmap.org/copyright.

## Evaluation

Each of the three folds holds out entire sites. Stratification uses labels at the site level. All reported predictions were made with the corresponding site held out. The score is measured on labeled satellite detections. It cannot measure the ability to detect industrial fires that VIIRS never observed.

The sample is small, includes industrial incidents outside India, and is imbalanced toward flares. Large documented incidents are easier to find in the archive than brief or small fires. The test is an initial check of transfer between sampled sites. Performance across India and performance on future incidents remain unmeasured.
