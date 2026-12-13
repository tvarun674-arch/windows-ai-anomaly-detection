# WinAnomaly AI

Train an Isolation Forest on the initial baseline and score later observations without refitting. The demo uses a seeded synthetic holdout. Run `python detect.py trace.csv --baseline 40` with more than 40 WinPulse samples and at least two complete metrics. Columns containing blanks are listed under skipped. Negative scores flag anomalies. Largest deviation uses scaled distance from the baseline median and is a troubleshooting hint. Validate against labelled workloads before choosing alert thresholds.

## Run locally

Use Python 3.12 in a virtual environment. Run from the repository root.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python detect.py
```

The Windows workflow runs on pushes, pull requests and manual dispatch. Check the Actions log for results.
