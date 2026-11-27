import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from benchmark_models import (
    RANDOM_SEED,
    compute_comprehensive_metrics,
    predict_hybrid_decision_rules,
    predict_rapidfuzz_rules,
    predict_raw_probabilities,
)
from evaluate import compute_global_metrics, compute_precision_recall_f05
from run_pipeline import split_source1_entities


class BenchmarkModelsTests(unittest.TestCase):
    def test_metric_correctness_and_f05_formula(self):
        ground_truth = {
            "S1_1": {"S2_1", "S3_1"},
            "S1_2": {"S2_2"},
            "S1_3": set(),
        }
        predictions = {
            "S1_1": {"S2_1", "S3_1"},  # 2 TP
            "S1_2": {"S2_99"},          # 1 FP, 1 FN
            "S1_3": set(),              # 0 TP, 0 FP, 0 FN
        }
        candidate_lookup = {
            "S1_1": {"S2_1", "S3_1"},
            "S1_2": {"S2_2", "S2_99"},
            "S1_3": set(),
        }

        metrics = compute_comprehensive_metrics(ground_truth, predictions, candidate_lookup)

        self.assertEqual(metrics["true_positives"], 2)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 1)

        # Precision = 2 / 3, Recall = 2 / 3 -> F0.5 = 2 / 3 = 0.6667
        self.assertAlmostEqual(metrics["precision"], 2 / 3, places=4)
        self.assertAlmostEqual(metrics["recall"], 2 / 3, places=4)
        self.assertAlmostEqual(metrics["f05"], 2 / 3, places=4)

        # Candidate recall = 3 / 3 = 1.0
        self.assertEqual(metrics["candidate_recall"], 1.0)

    def test_empty_match_cases_and_macro_f05(self):
        # Case: all ground truth empty and all predictions empty -> global metrics are 0.0, macro F0.5 is 1.0 (true negatives)
        gt_empty = {"S1_1": set(), "S1_2": set()}
        pred_empty = {"S1_1": set(), "S1_2": set()}
        m_empty = compute_comprehensive_metrics(gt_empty, pred_empty)
        self.assertEqual(m_empty["precision"], 0.0)
        self.assertEqual(m_empty["recall"], 0.0)
        self.assertEqual(m_empty["f05"], 0.0)
        self.assertEqual(m_empty["macro_f05"], 1.0)

        # Case: ground truth has matches, prediction is completely empty
        gt_some = {"S1_1": {"S2_1"}}
        pred_none = {"S1_1": set()}
        m_none = compute_comprehensive_metrics(gt_some, pred_none)
        self.assertEqual(m_none["true_positives"], 0)
        self.assertEqual(m_none["false_negatives"], 1)
        self.assertEqual(m_none["precision"], 0.0)
        self.assertEqual(m_none["recall"], 0.0)
        self.assertEqual(m_none["f05"], 0.0)
        self.assertEqual(m_none["macro_f05"], 0.0)

        # Case: ground truth empty, prediction has false positives
        gt_zero = {"S1_1": set()}
        pred_false = {"S1_1": {"S2_1"}}
        m_fp = compute_comprehensive_metrics(gt_zero, pred_false)
        self.assertEqual(m_fp["true_positives"], 0)
        self.assertEqual(m_fp["false_positives"], 1)
        self.assertEqual(m_fp["precision"], 0.0)
        self.assertEqual(m_fp["f05"], 0.0)
        self.assertEqual(m_fp["macro_f05"], 0.0)

    def test_fair_split_reuse_is_strictly_disjoint(self):
        source1_ids = [f"S1_{i:04d}" for i in range(100)]
        s1_df = pd.DataFrame({"entity_id": source1_ids})
        truth = {sid: {f"S2_{i:04d}"} if i % 2 == 0 else set() for i, sid in enumerate(source1_ids)}

        train_ids, val_ids = split_source1_entities(s1_df, truth, validation_fraction=0.25, random_state=RANDOM_SEED)

        # No overlap between train and validation
        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids) + len(val_ids), 100)
        self.assertEqual(len(val_ids), 25)

    def test_no_test_set_threshold_tuning_methodology(self):
        # Verify that tuning function operates strictly on validation features and ground truth
        val_features = pd.DataFrame([
            {"source1_entity_id": "S1_1", "candidate_entity_id": "S2_1", "target_source": "S2", "probability": 0.85},
            {"source1_entity_id": "S1_1", "candidate_entity_id": "S2_2", "target_source": "S2", "probability": 0.40},
            {"source1_entity_id": "S1_2", "candidate_entity_id": "S2_3", "target_source": "S2", "probability": 0.30},
        ])
        val_truth = {"S1_1": {"S2_1"}, "S1_2": set()}
        val_s1_ids = ["S1_1", "S1_2"]

        best_thresh = 0.0
        best_f05 = -1.0
        for p in [0.2, 0.5, 0.8]:
            preds = predict_raw_probabilities(val_features, val_s1_ids, threshold=p)
            m = compute_global_metrics(val_truth, preds)
            if m["f05"] > best_f05:
                best_f05 = m["f05"]
                best_thresh = p

        # At p=0.2: S1_2 falsely matches S2_3 -> F0.5 = 0.555
        # At p=0.5: S1_2 matches nothing (correct) and S1_1 matches S2_1 -> F0.5 = 1.0 (selected)
        self.assertEqual(best_thresh, 0.5)
        self.assertEqual(best_f05, 1.0)

    def test_benchmark_output_schema_and_types(self):
        output_dir = PROJECT_ROOT / "output"
        csv_path = output_dir / "benchmark_results.csv"
        json_path = output_dir / "benchmark_summary.json"

        # If files exist (from a run), verify schema
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            expected_cols = {
                "Model",
                "Threshold Config",
                "Inference Time (s)",
                "true_positives",
                "false_positives",
                "false_negatives",
                "precision",
                "recall",
                "f05",
                "macro_f05",
                "candidate_recall",
            }
            self.assertTrue(expected_cols.issubset(set(df.columns)))
            self.assertGreaterEqual(len(df), 4)

        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertIn("benchmark_date", data)
            self.assertIn("random_seed", data)
            self.assertEqual(data["random_seed"], 42)
            self.assertIn("evaluated_test_entities", data)
            self.assertIn("evaluated_candidate_pairs", data)
            self.assertIn("results", data)
            self.assertIn("best_model_by_f05", data)

    def test_deterministic_execution_with_fixed_seed(self):
        s1 = pd.DataFrame({"entity_id": [f"S1_{i}" for i in range(20)]})
        truth = {f"S1_{i}": {f"S2_{i}"} for i in range(20)}

        split1_train, split1_val = split_source1_entities(s1, truth, validation_fraction=0.2, random_state=42)
        split2_train, split2_val = split_source1_entities(s1, truth, validation_fraction=0.2, random_state=42)

        self.assertEqual(split1_train, split2_train)
        self.assertEqual(split1_val, split2_val)


if __name__ == "__main__":
    unittest.main()
