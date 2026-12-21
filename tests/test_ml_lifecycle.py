"""Stdlib unittest suite: validation, splits, metrics, registry, drift, e2e."""
import tempfile
import unittest
from pathlib import Path

from ml_lifecycle.cli import main, run_demo, run_training
from ml_lifecycle.config import Config
from ml_lifecycle.data import (
    Dataset,
    fingerprint,
    generate_synthetic,
    split_dataset,
    validate_dataset,
)
from ml_lifecycle.model import LogisticRegression, evaluate
from ml_lifecycle.monitoring import PredictionLogger, drift_check
from ml_lifecycle.registry import ModelRegistry, S3Storage
from ml_lifecycle.tracking import LocalJSONTracker, MLflowTracker


class TestValidation(unittest.TestCase):
    def test_valid_synthetic_passes(self):
        report = validate_dataset(generate_synthetic(n=100, seed=1))
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(report.n_rows, 100)

    def test_nan_and_bad_label_and_range_fail(self):
        ds = Dataset(X=[[float("nan"), 0.0, 0.0]] * 20, y=[2] * 20)
        report = validate_dataset(ds, ranges={"feature_a": (-5, 5)})
        self.assertFalse(report.ok)
        self.assertTrue(any("null/NaN" in e for e in report.errors))

    def test_range_check(self):
        ds = generate_synthetic(n=50, seed=2)
        ds.X[0][0] = 999.0
        report = validate_dataset(ds, ranges={"feature_a": (-5, 5)})
        self.assertFalse(report.ok)

    def test_too_few_rows(self):
        self.assertFalse(validate_dataset(generate_synthetic(n=5)).ok)


class TestSplitAndFingerprint(unittest.TestCase):
    def test_split_reproducible_with_seed(self):
        ds = generate_synthetic(n=200, seed=3)
        a = split_dataset(ds, seed=7)
        b = split_dataset(ds, seed=7)
        self.assertEqual([d.y for d in a], [d.y for d in b])
        self.assertEqual(sum(len(d) for d in a), 200)
        c = split_dataset(ds, seed=8)
        self.assertNotEqual(a[0].X, c[0].X)

    def test_split_is_stratified_roughly(self):
        ds = generate_synthetic(n=400, seed=3)
        _, _, test = split_dataset(ds, seed=7)
        self.assertTrue(0.3 < sum(test.y) / len(test.y) < 0.7)

    def test_fingerprint_stable_and_sensitive(self):
        ds = generate_synthetic(n=50, seed=4)
        self.assertEqual(fingerprint(ds), fingerprint(generate_synthetic(n=50, seed=4)))
        ds.X[0][0] += 1.0
        self.assertNotEqual(fingerprint(ds), fingerprint(generate_synthetic(n=50, seed=4)))


class TestModelAndMetrics(unittest.TestCase):
    def test_metrics_known_values(self):
        m = evaluate([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(m["confusion_matrix"], {"tp": 1, "fp": 1, "tn": 1, "fn": 1})
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.5)

    def test_training_learns_and_loss_decreases(self):
        ds = generate_synthetic(n=300, seed=5)
        train, _, test = split_dataset(ds, seed=5)
        model = LogisticRegression(epochs=300).fit(train.X, train.y)
        self.assertLess(model.loss_history[-1], model.loss_history[0])
        self.assertGreater(evaluate(test.y, model.predict(test.X))["accuracy"], 0.7)

    def test_model_round_trip(self):
        ds = generate_synthetic(n=100, seed=6)
        model = LogisticRegression(epochs=50).fit(ds.X, ds.y)
        clone = LogisticRegression.from_dict(model.to_dict())
        self.assertEqual(model.predict(ds.X), clone.predict(ds.X))


class TestRegistryAndTracking(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _trained(self):
        ds = generate_synthetic(n=100, seed=9)
        return LogisticRegression(epochs=50).fit(ds.X, ds.y)

    def test_versioning_and_promotion(self):
        reg = ModelRegistry(self.root / "registry")
        v1 = reg.register("m", self._trained(), metrics={"accuracy": 0.8})
        v2 = reg.register("m", self._trained(), metrics={"accuracy": 0.9})
        self.assertEqual((v1, v2), (1, 2))
        self.assertEqual(reg.list_versions("m"), [1, 2])
        reg.promote("m", v2, "production")
        self.assertEqual(reg.stage_version("m", "production"), 2)
        self.assertEqual(reg.get_metadata("m", v2)["stage"], "production")
        self.assertTrue(reg.load_model("m", stage="production").weights)
        with self.assertRaises(ValueError):
            reg.promote("m", v1, "live")
        with self.assertRaises(KeyError):
            reg.promote("m", 99, "staging")

    def test_local_tracker_writes_run(self):
        tracker = LocalJSONTracker(self.root / "tracking")
        run_id = tracker.start_run("test")
        tracker.log_params({"seed": 1})
        tracker.log_metrics({"accuracy": 0.9, "cm": {"tp": 1}})  # non-scalar skipped
        tracker.end_run()
        text = (self.root / "tracking" / run_id / "run.json").read_text()
        self.assertIn('"accuracy": 0.9', text)
        self.assertIn('"status": "finished"', text)

    def test_optional_adapters_fail_clearly_without_deps(self):
        # Only meaningful when the optional packages are absent (the default).
        try:
            import mlflow  # noqa: F401
            self.skipTest("mlflow installed")
        except ImportError:
            with self.assertRaises(RuntimeError):
                MLflowTracker()
        try:
            import boto3  # noqa: F401
            self.skipTest("boto3 installed")
        except ImportError:
            with self.assertRaises(RuntimeError):
                S3Storage(bucket="example")


class TestMonitoring(unittest.TestCase):
    def test_drift_detected_on_shift_not_on_same_distribution(self):
        ref = generate_synthetic(n=400, seed=11)
        same = generate_synthetic(n=400, seed=12)
        shifted = generate_synthetic(n=400, seed=12, shift=2.0)
        self.assertFalse(drift_check(ref.X, same.X, ref.feature_names).drifted)
        report = drift_check(ref.X, shifted.X, ref.feature_names)
        self.assertTrue(report.drifted)
        self.assertTrue(report.features[0].drifted)

    def test_prediction_logger(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = PredictionLogger(Path(tmp) / "preds.jsonl")
            logger.log([0.1, 0.2, 0.3], 1, 0.9, "m", 1)
            rows = logger.read_all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["model_version"], 1)


class TestEndToEnd(unittest.TestCase):
    def test_run_training_and_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                registry_dir=Path(tmp) / "registry",
                tracking_dir=Path(tmp) / "tracking",
                prediction_log=Path(tmp) / "preds.jsonl",
            )
            result = run_training(cfg, generate_synthetic(n=300, seed=42))
            self.assertEqual(result["model_version"], 1)
            self.assertGreater(result["test_metrics"]["accuracy"], 0.7)
            self.assertEqual(sum(result["split_sizes"].values()), 300)

            demo = run_demo(cfg)
            self.assertEqual(demo["promoted_to"], "staging")
            self.assertTrue(demo["drift_check_vs_shifted_synthetic"]["drifted"])
            self.assertEqual(len(PredictionLogger(cfg.prediction_log).read_all()), 5)

    def test_cli_demo_and_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = str(Path(tmp) / "registry")
            self.assertEqual(main(["demo", "--registry-dir", reg]), 0)
            self.assertEqual(
                main(["promote", "--registry-dir", reg,
                      "--version", "1", "--stage", "production"]), 0)
            self.assertEqual(
                main(["evaluate", "--registry-dir", reg, "--stage", "production"]), 0)


if __name__ == "__main__":
    unittest.main()
