"""
tests/test_explainability_transparency.py — Unit tests for Prompt 9:
Explainable AI, Match Evidence, and Decision Transparency.
"""

from pathlib import Path
import sys
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from explainability import (
    build_detailed_explanation_table,
    build_full_export_explanations,
    explain_candidate_pair,
    get_saved_model_thresholds,
)


class ExplainabilityTransparencyTests(unittest.TestCase):
    def setUp(self):
        self.thresholds = {
            "probability_threshold": 0.20,
            "margin_threshold": 0.12,
            "similarity_threshold": 65.0,
        }

    def test_1_correct_acceptance_explanation(self):
        """Test explanation for an accepted candidate meeting all criteria."""
        exp = explain_candidate_pair(
            source1_id="S1_001",
            candidate_id="S2_001",
            target_source="Source 2",
            is_accepted=True,
            probability=0.88,
            name_similarity=92.0,
            address_similarity=85.0,
            country_match=1,
            margin=0.45,
            reciprocal_ok=True,
            thresholds=self.thresholds,
        )

        self.assertEqual(exp["final_decision"], "Accepted")
        self.assertEqual(exp["is_accepted"], True)
        self.assertEqual(exp["probability_check"], "PASS")
        self.assertEqual(exp["similarity_check"], "PASS")
        self.assertEqual(exp["margin_check"], "PASS")
        self.assertEqual(exp["reciprocal_check"], "PASS")
        self.assertFalse(exp["high_prob_rejected"])
        self.assertEqual(exp["rejection_reason"], "None (Accepted)")
        self.assertIn("Accepted", exp["explanation_note"])

    def test_2_correct_rejection_explanation_low_similarity(self):
        """Test rejection when probability is high but name similarity fails floor."""
        exp = explain_candidate_pair(
            source1_id="S1_001",
            candidate_id="S2_002",
            target_source="Source 2",
            is_accepted=False,
            probability=0.95,
            name_similarity=25.0,  # Below 65.0
            address_similarity=85.0,
            country_match=1,
            margin=0.30,
            reciprocal_ok=True,
            thresholds=self.thresholds,
        )

        self.assertEqual(exp["final_decision"], "Rejected")
        self.assertEqual(exp["probability_check"], "PASS")
        self.assertEqual(exp["similarity_check"], "FAIL")
        self.assertTrue(exp["high_prob_rejected"])
        self.assertIn("Name similarity", exp["rejection_reason"])
        self.assertIn("REVIEW-WORTHY", exp["explanation_note"])

    def test_3_high_probability_rejected_candidate_flag(self):
        """Verify high probability (>= 50%) rejected candidate is flagged as review-worthy."""
        exp_high = explain_candidate_pair(
            source1_id="S1_001",
            candidate_id="S2_003",
            target_source="Source 2",
            is_accepted=False,
            probability=0.75,
            name_similarity=40.0,
            address_similarity=90.0,
            country_match=1,
            thresholds=self.thresholds,
        )
        self.assertTrue(exp_high["high_prob_rejected"])

        exp_low = explain_candidate_pair(
            source1_id="S1_001",
            candidate_id="S2_004",
            target_source="Source 2",
            is_accepted=False,
            probability=0.10,
            name_similarity=40.0,
            address_similarity=40.0,
            country_match=1,
            thresholds=self.thresholds,
        )
        self.assertFalse(exp_low["high_prob_rejected"])

    def test_4_threshold_values_read_from_saved_configuration(self):
        """Verify thresholds are read from processing_info or saved file, not hardcoded."""
        mock_info = {
            "probability_threshold": 0.35,
            "margin_threshold": 0.18,
            "similarity_threshold": 70.0,
        }
        thresh = get_saved_model_thresholds(processing_info=mock_info)
        self.assertEqual(thresh["probability_threshold"], 0.35)
        self.assertEqual(thresh["margin_threshold"], 0.18)
        self.assertEqual(thresh["similarity_threshold"], 70.0)

    def test_5_arbitrary_entity_ids_without_s2_s3_prefixes(self):
        """Verify support for arbitrary business UUIDs and custom formats."""
        records = {
            "Source 2": {
                "uuid-abc-123": {
                    "entity_id": "uuid-abc-123",
                    "business_name": "Apex Global Logistics",
                    "business_address": "500 Harbor Blvd",
                    "country": "Singapore",
                }
            },
            "Source 3": {},
        }
        table = build_detailed_explanation_table(
            source1_id="company_999",
            candidate_ids=["uuid-abc-123"],
            matched_ids=["uuid-abc-123"],
            record_lookups=records,
            features_df=pd.DataFrame([{
                "source1_entity_id": "company_999",
                "candidate_entity_id": "uuid-abc-123",
                "probability": 0.92,
                "name_token_set_ratio": 95.0,
                "address_token_set_ratio": 88.0,
                "country_match": 1,
            }]),
            explanation_df=None,
            thresholds=self.thresholds,
        )

        self.assertEqual(len(table), 1)
        row = table.iloc[0]
        self.assertEqual(row["Candidate ID"], "uuid-abc-123")
        self.assertEqual(row["Target Source"], "Source 2")
        self.assertEqual(row["Decision"], "Accepted")

    def test_6_missing_similarity_features_shows_not_available(self):
        """Verify condition checks show 'Not available' when features cannot be reconstructed."""
        exp = explain_candidate_pair(
            source1_id="S1_001",
            candidate_id="S2_005",
            target_source="Source 2",
            is_accepted=False,
            probability=None,
            name_similarity=None,
            address_similarity=None,
            country_match=None,
            margin=None,
            reciprocal_ok=None,
            thresholds=self.thresholds,
        )

        self.assertEqual(exp["probability_check"], "Not available")
        self.assertEqual(exp["similarity_check"], "Not available")
        self.assertEqual(exp["margin_check"], "Not available")
        self.assertEqual(exp["reciprocal_check"], "Not available")

    def test_7_explainability_download_content_and_schema(self):
        """Test build_full_export_explanations produces challenge-compatible schema with explanations."""
        matching_results = pd.DataFrame([
            {"source1_entity_id": "S1_1", "matched_entity_ids": "S2_1"},
            {"source1_entity_id": "S1_2", "matched_entity_ids": ""},
        ])
        candidate_pairs = pd.DataFrame([
            {"source1_entity_id": "S1_1", "candidate_entity_ids": "S2_1,S2_2"},
            {"source1_entity_id": "S1_2", "candidate_entity_ids": "S3_1"},
        ])
        record_lookups = {"Source 2": {}, "Source 3": {}}

        export_df = build_full_export_explanations(
            matching_results=matching_results,
            candidate_pairs=candidate_pairs,
            candidate_features=None,
            match_explanations=None,
            record_lookups=record_lookups,
            thresholds=self.thresholds,
        )

        self.assertIn("Source1 Entity ID", export_df.columns)
        self.assertIn("Candidate ID", export_df.columns)
        self.assertIn("Decision", export_df.columns)
        self.assertIn("Rejection Reason", export_df.columns)
        self.assertIn("Explanation Note", export_df.columns)
        self.assertEqual(len(export_df), 3)  # 2 candidates for S1_1 + 1 candidate for S1_2

    def test_8_no_change_to_actual_predictions(self):
        """Verify that explanation generation does not mutate matching results or thresholds."""
        orig_matches = pd.DataFrame([{"source1_entity_id": "S1_1", "matched_entity_ids": "S2_1"}])
        matches_copy = orig_matches.copy()

        _ = build_full_export_explanations(
            matching_results=orig_matches,
            candidate_pairs=pd.DataFrame([{"source1_entity_id": "S1_1", "candidate_entity_ids": "S2_1"}]),
            candidate_features=None,
            match_explanations=None,
            record_lookups={"Source 2": {}, "Source 3": {}},
        )

        pd.testing.assert_frame_equal(orig_matches, matches_copy)


if __name__ == "__main__":
    unittest.main()
