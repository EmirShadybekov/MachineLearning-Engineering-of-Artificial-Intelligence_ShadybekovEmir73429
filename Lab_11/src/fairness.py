import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Lab_11/results"
sys.path.insert(0, str(ROOT / "Lab_04/src"))
from ingestion import load_raw_data
from pipeline import LeakageFreePreprocessor


def rates(actual, pred):
    pos = actual == 1
    return dict(n=len(pred), positives=int(pos.sum()), accuracy=np.mean(actual == pred),
                positive_rate=pred.mean(), tpr=pred[pos].mean(), fpr=pred[~pos].mean())


def main():
    OUT.mkdir(exist_ok=True)
    data = load_raw_data()
    sensitive = ["sex", "race"]
    train, test = train_test_split(data, test_size=.3, stratify=data.income, random_state=42)
    train = train.drop(columns=sensitive).drop_duplicates()
    pre = LeakageFreePreprocessor()
    pre.cat_cols = [c for c in pre.cat_cols if c not in sensitive]
    x = pre.fit(train.drop(columns="income")).transform(train.drop(columns="income"))
    xt = pre.transform(test.drop(columns=sensitive + ["income"]))
    y = (train.income == ">50K").astype(int).to_numpy()
    yt = (test.income == ">50K").astype(int).to_numpy()
    assert 0 < y.sum() < len(y)
    groups, summary = [], []
    for name, weights in [("Baseline", None), ("Balanced", "balanced")]:
        clf = LogisticRegression(max_iter=1000, class_weight=weights, random_state=42)
        pred = clf.fit(x, y).predict(xt)
        for attr in sensitive:
            rows = []
            for group in sorted(test[attr].unique()):
                mask = (test[attr] == group).to_numpy()
                rows.append(dict(model=name, attribute=attr, group=group, **rates(yt[mask], pred[mask])))
            groups.extend(rows)
            scores = pd.DataFrame(rows)
            assert scores.n.sum() == len(test)
            gaps = scores[["positive_rate", "tpr", "fpr"]].agg(np.ptp)
            summary.append(dict(model=name, attribute=attr, accuracy=(pred == yt).mean(),
                                dp_gap=gaps.positive_rate, eo_gap=max(gaps.tpr, gaps.fpr)))
    pd.DataFrame(groups).to_csv(OUT / "groups.csv", index=False, float_format="%.6f")
    pd.DataFrame(summary).to_csv(OUT / "fairness.csv", index=False, float_format="%.6f")
    print(pd.DataFrame(summary))


if __name__ == "__main__":
    main()
