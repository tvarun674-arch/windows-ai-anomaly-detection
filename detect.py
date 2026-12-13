import argparse
import csv
import json
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report

FIELDS = ['cpu','memory','disk_mib_s','switches_s']


def detect(data, split, fields=FIELDS):
    x = np.asarray(data, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(fields) or len(fields) < 2 or not np.isfinite(x).all():
        raise ValueError('Expected at least two finite measurements per sample')
    if not 20 <= split < len(x):
        raise ValueError('Need at least 20 baseline rows and one evaluation row')
    train, test = x[:split], x[split:]
    model = IsolationForest(n_estimators=150, random_state=42).fit(train)
    median = np.median(train, axis=0)
    scale = np.maximum(np.median(abs(train-median), axis=0), [.1 if k == "disk_mib_s" else 1 for k in fields])
    output = []
    for index, (row, score) in enumerate(zip(test, model.decision_function(test)), split):
        output.append(dict(index=index, anomaly=bool(score < 0), score=float(score),
                           largest_deviation=fields[np.argmax(abs(row-median)/scale)]))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace', nargs='?')
    parser.add_argument('--baseline', type=int, default=40)
    args = parser.parse_args()
    if args.trace:
        with open(args.trace) as f:
            records = list(csv.DictReader(f))
        fields = [k for k in FIELDS if all(r.get(k) for r in records)]
        data = [[float(r[k]) for k in fields] for r in records]
        rows = detect(data, args.baseline, fields)
        print(json.dumps(dict(skipped=[k for k in FIELDS if k not in fields], evaluated=len(rows),
                              alerts=[r for r in rows if r['anomaly']]), indent=2))
    else:
        rng = np.random.default_rng(42)
        data = abs(rng.normal([25,50,5,800], [4,2,1,40], (600,4)))
        data[580:] += [60,35,100,3000]
        predictions = detect(data, 400)
        print('Synthetic holdout')
        print(classification_report([0]*180+[1]*20, [int(r['anomaly']) for r in predictions],
                                    zero_division=0))
