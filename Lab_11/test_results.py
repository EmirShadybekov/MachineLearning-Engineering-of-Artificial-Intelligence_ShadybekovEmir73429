import csv
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class LabResults(unittest.TestCase):
    def test_budget(self):
        measurements = rows("Lab_01/results/system_measurements.csv")
        self.assertEqual(len(measurements), 2)
        for row in measurements:
            if float(row["Inference RSS (MB)"]) > .25:
                self.assertEqual(row["TinyML Fit"], "NO")

    def test_training(self):
        gradients = rows("Lab_02/results/gradient_check.csv")
        self.assertEqual({r["param"] for r in gradients}, {"W1", "W2", "W3"})
        self.assertGreaterEqual(sum(float(r["rel_error"]) < 1e-6 for r in gradients), 9)
        epochs = rows("Lab_02/results/epochs.csv")
        self.assertEqual(len({(r["config"], r["epoch"]) for r in epochs}), 300)
        runs = rows("Lab_06/results/grad_accumulation.csv")
        self.assertEqual([int(r["Effective Batch Size"]) for r in runs], [256, 256])

    def test_class_slices(self):
        slices = rows("Lab_11/results/slices.csv")
        scores = rows("Lab_11/results/corruptions.csv")
        self.assertEqual(len(scores), 24)
        for score in scores:
            group = [s for s in slices if all(s[k] == score[k] for k in ("model", "condition", "level"))]
            self.assertEqual(len(group), 10)
            self.assertEqual(sum(int(s["count"]) for s in group), 10000)
            self.assertAlmostEqual(1 - sum(int(s["errors"]) for s in group) / 10000,
                                   float(score["accuracy"]))

    def test_group_metrics(self):
        groups = rows("Lab_11/results/groups.csv")
        summary = rows("Lab_11/results/fairness.csv")
        self.assertEqual(len(summary), 4)
        for score in summary:
            group = [s for s in groups if all(s[k] == score[k] for k in ("model", "attribute"))]
            self.assertEqual(sum(int(s["n"]) for s in group), 14653)

            def gap(column):
                values = [float(s[column]) for s in group]
                return max(values) - min(values)

            self.assertAlmostEqual(gap("positive_rate"), float(score["dp_gap"]), places=5)
            self.assertAlmostEqual(max(gap("tpr"), gap("fpr")), float(score["eo_gap"]), places=5)
