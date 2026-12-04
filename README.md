# SIH26162 Thermal Hotspot Classifier

This repository starts with a Python baseline for classifying satellite hotspot detections as industrial fires, persistent thermal sources, or unknown thermal anomalies.

## Run on Windows

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe sih26162_baseline.py --demo
```

The demo trains and evaluates on synthetic detections. Its scores are for a smoke test. Real-world performance needs independently reviewed data.

## Evaluate on your data

Put your CSV in `data/` and run:

```powershell
.\.venv\Scripts\python.exe sih26162_baseline.py data\hotspots.csv
```

See the script's opening docstring for the CSV schema, label definitions, and history requirements. The script prints held-out evaluation metrics. The training data and any generated model files stay local.

## Develop with Git

Use `main` for working code and name each feature branch for its task, such as `feature/firms-ingestion`. Pull the latest `main` before branching. Use short commits that describe individual changes, then open a pull request to review and merge the branch.

When the application grows, add `backend/` for the API and `frontend/` for the map UI.
