from io import StringIO
import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluate import compute_global_metrics, compute_precision_recall_f05
from matching_engine import decide_matches, validate_matches
from run_pipeline import split_source1_entities


class MatchingPipelineTests(unittest.TestCase):
    def test_entity_split_is_disjoint_and_stratified(self):
        source1_ids = [f"S1_{index}" for index in range(9)]
        source1 = pd.DataFrame({"entity_id": source1_ids})
        ground_truth = {
            source1_ids[index]: (
                set()
                if index % 3 == 0
                else {f"S2_{index}"}
                if index % 3 == 1
                else {f"S2_{index}", f"S3_{index}"}
            )
            for index in range(9)
        }

        train_ids, validation_ids = split_source1_entities(
            source1,
            ground_truth,
            validation_fraction=1 / 3,
        )

        self.assertFalse(train_ids & validation_ids)
        self.assertEqual(train_ids | validation_ids, set(source1_ids))
        self.assertEqual(
            {len(ground_truth[entity_id]) for entity_id in validation_ids},
            {0, 1, 2},
        )

    def test_entity_split_handles_folds_too_small_to_stratify(self):
        source1_ids = [f"S1_{index}" for index in range(6)]
        source1 = pd.DataFrame({"entity_id": source1_ids})
        ground_truth = {
            source1_ids[index]: (
                set()
                if index % 3 == 0
                else {f"S2_{index}"}
                if index % 3 == 1
                else {f"S2_{index}", f"S3_{index}"}
            )
            for index in range(6)
        }

        train_ids, validation_ids = split_source1_entities(source1, ground_truth)

        self.assertFalse(train_ids & validation_ids)
        self.assertEqual(train_ids | validation_ids, set(source1_ids))

    def test_f05_uses_precision_and_recall(self):
        precision, recall, f05 = compute_precision_recall_f05(
            {"S2_match"},
            {"S2_match", "S3_missed"},
        )

        self.assertEqual(precision, 1.0)
        self.assertEqual(recall, 0.5)
        self.assertAlmostEqual(f05, 5 / 6)

    def test_global_metrics_count_unmatched_predictions(self):
        metrics = compute_global_metrics(
            {"S1_1": {"S2_match", "S3_missed"}, "S1_2": set()},
            {"S1_1": {"S2_match"}, "S1_2": {"S2_false_positive"}},
        )

        self.assertEqual(metrics["true_positives"], 1)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 1)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["f05"], 0.5)

    def test_decision_can_accept_one_match_per_target_source(self):
        rows = []
        for candidate_id, probability in (
            ("S2_best", 0.96),
            ("S2_runner", 0.70),
            ("S3_best", 0.95),
            ("S3_runner", 0.65),
        ):
            rows.append({
                "source1_entity_id": "S1_1",
                "candidate_entity_id": candidate_id,
                "probability": probability,
                "name_token_set_ratio": 90.0,
                "address_token_set_ratio": 85.0,
                "character_similarity": 88.0,
                "country_match": 1,
            })
        probabilities = pd.DataFrame(rows)
        reciprocal_map = {
            "S2_best": {"S1_1"},
            "S3_best": {"S1_1"},
        }

        matches, explanations = decide_matches(
            probabilities,
            reciprocal_map,
            source1_ids=["S1_1", "S1_2"],
        )

        self.assertEqual(matches.loc[0, "matched_entity_ids"], "S2_best,S3_best")
        self.assertEqual(matches.loc[1, "matched_entity_ids"], "")
        self.assertEqual(
            set(explanations.loc[explanations["final_decision"] == "MATCH", "matched_source"]),
            {"S2", "S3"},
        )

    def test_output_validation_is_row_specific(self):
        matching = pd.DataFrame([{
            "source1_entity_id": "S1_1",
            "matched_entity_ids": "S2_1,S3_1",
        }])
        candidates = pd.DataFrame([{
            "source1_entity_id": "S1_1",
            "candidate_entity_ids": "S2_1,S3_1",
        }])
        self.assertTrue(validate_matches(matching, candidates, ["S1_1"]))

        wrong_row_candidates = pd.DataFrame([{
            "source1_entity_id": "S1_1",
            "candidate_entity_ids": "S2_other,S3_1",
        }])
        with self.assertRaises(ValueError):
            validate_matches(matching, wrong_row_candidates, ["S1_1"])

    def test_output_validation_accepts_blank_tsv_cells(self):
        matching = pd.DataFrame([
            {"source1_entity_id": "S1_1", "matched_entity_ids": "S2_1"},
            {"source1_entity_id": "S1_2", "matched_entity_ids": ""},
        ])
        candidates = pd.DataFrame([
            {"source1_entity_id": "S1_1", "candidate_entity_ids": "S2_1"},
            {"source1_entity_id": "S1_2", "candidate_entity_ids": ""},
        ])
        matching = pd.read_csv(StringIO(matching.to_csv(sep="\t", index=False)), sep="\t")
        candidates = pd.read_csv(StringIO(candidates.to_csv(sep="\t", index=False)), sep="\t")

        self.assertTrue(validate_matches(matching, candidates, ["S1_1", "S1_2"]))


if __name__ == "__main__":
    unittest.main()