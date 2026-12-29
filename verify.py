"""Run portable CPU checks with Python's standard unittest runner."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from counting_data import timestamps, windows
from metrics import (
    DATA, ROOT, check_probability, indices, initialization_weighting, primary, rows, window_index,
)
from reproduce import run


class SyntheticTests(unittest.TestCase):
    def test_clocks(self):
        for bad in ([0, 1, 1], [0, 2, 1], [0, float("nan"), 2]):
            with self.assertRaisesRegex(ValueError, "demo"):
                timestamps({"timestamp_us": np.array(bad)}, "demo")
        times = np.arange(0, 75, 0.02)
        test = list(windows(times, "test_tail"))
        self.assertEqual(test[0][2], 0)
        self.assertTrue(all(0 <= w[4] < w[5] <= len(times) for w in test))

    def test_probabilities(self):
        check_probability(np.array([[0.1, 0.9], [0.5, 0.5]]))
        for pair in ([0.3, 0.2], [-0.5, 1.5], [float("nan"), 0.5]):
            with self.assertRaises(ValueError):
                check_probability(np.array([pair]))

    def test_paired_draws(self):
        draws = indices(np.random.default_rng(42), 3)
        self.assertEqual(draws.shape, (20000, 3))
        self.assertTrue(np.all((0 <= draws) & (draws < 3)))
        np.testing.assert_array_equal(draws, indices(np.random.default_rng(42), 3))


@unittest.skipUnless(
    DATA.is_dir() and (ROOT / "splits").is_dir(),
    "Requires separate results/ and splits/ inputs",
)
class ReplayTests(unittest.TestCase):
    def test_partitions(self):
        windows_by_id = window_index()
        self.assertEqual(len(windows_by_id), 6734)
        for env, counts in [("A", [2336, 429, 487]), ("B", [2777, 403, 302])]:
            data = [r for r in windows_by_id.values() if r["environment"] == env]
            self.assertEqual(
                [sum(r["split"] == s for r in data) for s in ("train", "monitor", "test")], counts
            )
            test = {r["recording"] for r in data if r["split"] == "test"}
            self.assertTrue(test.isdisjoint(r["recording"] for r in data if r["split"] != "test"))
            for r in data:
                self.assertEqual(
                    int(r["packet_stop"]) - int(r["packet_start"]),
                    int(r["segment_stop"]) - int(r["segment_start"]),
                )
        for fold, counts in [("fold1", [1510, 1670]), ("fold2", [1792, 1388])]:
            train, dev = [
                [r for r in windows_by_id.values() if r[fold] == v] for v in ("fit", "validation")
            ]
            self.assertEqual([len(train), len(dev)], counts)
            self.assertTrue(
                set(r["recording"] for r in train).isdisjoint(r["recording"] for r in dev)
            )
            self.assertTrue(
                all(r["environment"] == "B" and r["split"] != "test" for r in train + dev)
            )
            self.assertEqual({int(r["count"]) for r in dev}, set(range(1, 17)) - {8})
            self.assertEqual(sum(r["count"] == "8" for r in train), 122)
        occupancy = rows(ROOT / "splits/occupancy.csv")
        self.assertEqual(len({r["recording"] for r in occupancy}), 42)
        self.assertEqual(
            sum(int(r["endpoints"]) for r in occupancy if r["split"] == "final_test"), 386
        )

    def test_contrast_order(self):
        for alt, target in [
            (False, [0.028, 0.164, 0.164, 0.822, 0.160, 0.007]),
            (True, [0.028, 0.163, 0.163, 0.823, 0.161, 0.007]),
        ]:
            self.assertEqual([round(float(r["holm_p"]), 3) for r in primary(alt)], target)

    def test_initialization_weighting(self):
        results = initialization_weighting()
        reference = rows(DATA / "v_d1_weighting_comparison.csv")
        self.assertEqual(len(results), 8)
        self.assertEqual(len({(r["room"], r["counts"], r["aggregation"]) for r in results}), 8)
        for result, target in zip(results, reference, strict=True):
            with self.subTest(room=result["room"], counts=result["counts"], mode=result["aggregation"]):
                for field, expected in target.items():
                    if field in ("estimate", "lower", "upper"):
                        self.assertAlmostEqual(result[field], float(expected), delta=1e-12)
                    else:
                        self.assertEqual(str(result[field]), expected)
        reported = [round(float(r["estimate"]), 3) for r in results if r["estimate_in_V_D1"]]
        self.assertEqual(reported, [-0.513, -0.210, -0.133, -0.130])

    def test_paper_values(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            run(out)
            self.assertEqual([int(r["epochs"]) for r in rows(out / "epochs.csv")], [48, 49])
            first = rows(out / "first_evaluation.csv")
            self.assertEqual([int(r["decisions"]) for r in first], [761, 761])
            self.assertEqual([round(float(r["macro_ba"]), 1) for r in first], [78.1, 94.8])
            self.assertEqual(float(first[1]["room2_one_recall"]), 46.0)
            cells = rows(out / "tables.csv")
            self.assertEqual(len(cells), 546)
            for value, target in zip(cells, rows(DATA / "table_targets.csv"), strict=True):
                for k in ("table", "row", "column"):
                    self.assertEqual(value[k], target[k])
                decimals = len(target["reported"].partition(".")[2])
                self.assertEqual(
                    round(float(value["value"]), decimals), float(target["reported"]), value
                )
            intervals = rows(out / "intervals.csv")
            self.assertEqual(len(intervals), 80)
            weighting = rows(out / "v_d1_weighting_comparison.csv")
            self.assertEqual(len(weighting), 8)
            fields = ("estimate", "lower", "upper")
            printed = [r for r in weighting if r["interval_in_V_D1"] == "True"]
            self.assertEqual(len(printed), 2)
            self.assertEqual(
                [tuple(r[k] for k in fields) for r in printed],
                [tuple(r[k] for k in fields) for r in intervals if r["location"] == "V-D1"],
            )
            for value, target in zip(intervals, rows(DATA / "interval_targets.csv"), strict=True):
                self.assertEqual(value["location"], target["location"])
                for endpoint in ("lower", "upper"):
                    self.assertEqual(
                        round(float(value[endpoint]), 3), float(target[endpoint]), target
                    )
            folds = rows(out / "paired_folds.csv")
            self.assertEqual(len(folds), 10)
            self.assertEqual(
                [round(float(r["estimate"]), 3) for r in folds[4::5]], [-0.104, -0.162]
            )
            self.assertTrue(
                all(
                    float(r["lower"]) <= 0 <= float(r["upper"])
                    for r in folds
                    if "none" in r["comparison"]
                )
            )
            self.assertEqual(len(rows(out / "scores.csv")), 48 * 260)


if __name__ == "__main__":
    unittest.main(verbosity=2)
