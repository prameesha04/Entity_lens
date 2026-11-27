import sys
import unittest
from pathlib import Path
import tempfile
import pickle

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# pyrefly: ignore [missing-import]
from predict import run_entity_resolution, ResolutionResult


class ReusableInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = PROJECT_ROOT / "output" / "entity_resolution_model.pkl"
        if not cls.model_path.is_file():
            # If for any reason the model isn't on disk, create a mock model payload
            from sklearn.dummy import DummyClassifier
            # pyrefly: ignore [missing-import]
            from feature_engineering import FEATURE_COLUMNS
            dummy = DummyClassifier(strategy="constant", constant=1)
            dummy.fit([[0] * (len(FEATURE_COLUMNS) - 2)], [1])
            cls.temp_dir = tempfile.TemporaryDirectory()
            cls.model_path = Path(cls.temp_dir.name) / "mock_model.pkl"
            with open(cls.model_path, "wb") as f:
                pickle.dump({
                    "model": dummy,
                    "feature_columns": [c for c in FEATURE_COLUMNS if c not in ("source1_entity_id", "candidate_entity_id")],
                    "model_name": "dummy",
                }, f)
        else:
            cls.temp_dir = None

    @classmethod
    def tearDownClass(cls):
        if cls.temp_dir is not None:
            cls.temp_dir.cleanup()

    def setUp(self):
        self.s1 = pd.DataFrame([
            {
                "entity_id": "S1_001",
                "business_name": "Apex Tech Solutions",
                "business_address": "123 Tech Park Road, Bangalore",
                "country": "India",
            },
            {
                "entity_id": "S1_002",
                "business_name": "Unique Isolated Enterprise",
                "business_address": "999 Faraway Desert Street",
                "country": "United States",
            },
        ])
        self.s2 = pd.DataFrame([
            {
                "entity_id": "S2_001",
                "business_name": "Apex Tech Solutions Pvt Ltd",
                "business_address": "123 Tech Park Rd, Bangalore",
                "country": "India",
            },
            {
                "entity_id": "S2_999",
                "business_name": "Random Corp Beta",
                "business_address": "456 Market St, Sydney",
                "country": "Australia",
            },
        ])
        self.s3 = pd.DataFrame([
            {
                "entity_id": "S3_001",
                "business_name": "Apex Tech Solutions Ltd",
                "business_address": "123 Tech Park Road, Bangalore",
                "country": "India",
            },
            {
                "entity_id": "S3_999",
                "business_name": "Another Unrelated Ltd",
                "business_address": "789 High Street, London",
                "country": "United Kingdom",
            },
        ])

    def test_valid_sources_enter_pipeline_and_returns_resolution_result(self):
        """Test 1: valid Source1/Source2/Source3 data can enter the inference pipeline."""
        result = run_entity_resolution(
            source1_df=self.s1,
            source2_df=self.s2,
            source3_df=self.s3,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
        )
        self.assertIsInstance(result, ResolutionResult)
        self.assertIsInstance(result.matching_results, pd.DataFrame)
        self.assertIsInstance(result.candidate_pairs, pd.DataFrame)
        self.assertIsInstance(result.match_explanations, pd.DataFrame)

    def test_output_contains_one_row_per_source1_entity(self):
        """Test 2: output contains exactly one result row per Source1 entity."""
        result = run_entity_resolution(
            source1_df=self.s1,
            source2_df=self.s2,
            source3_df=self.s3,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
        )
        output_ids = result.matching_results["source1_entity_id"].astype(str).tolist()
        expected_ids = self.s1["entity_id"].astype(str).tolist()
        self.assertEqual(output_ids, expected_ids)
        self.assertEqual(len(output_ids), len(self.s1))

    def test_predicted_ids_come_only_from_source2_or_source3(self):
        """Test 3: predicted IDs come only from Source2/Source3."""
        result = run_entity_resolution(
            source1_df=self.s1,
            source2_df=self.s2,
            source3_df=self.s3,
            model_path=self.model_path,
            probability_threshold=0.1,  # lenient threshold to trigger matches
            margin_threshold=0.01,
            similarity_threshold=50.0,
            validate_output=True,
            save_outputs=False,
        )
        valid_target_ids = set(self.s2["entity_id"]).union(set(self.s3["entity_id"]))
        for _, row in result.matching_results.iterrows():
            m_str = str(row["matched_entity_ids"]).strip()
            if m_str and m_str != "nan":
                matched_ids = [x.strip() for x in m_str.split(",") if x.strip()]
                for mid in matched_ids:
                    self.assertIn(mid, valid_target_ids)
                    self.assertTrue(mid.startswith(("S2_", "S3_")))

    def test_candidate_constraint_is_respected(self):
        """Test 4: candidate constraint is respected (every match must be in candidate pairs)."""
        result = run_entity_resolution(
            source1_df=self.s1,
            source2_df=self.s2,
            source3_df=self.s3,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
        )
        cand_map = {}
        for _, row in result.candidate_pairs.iterrows():
            cand_str = str(row["candidate_entity_ids"])
            cand_map[str(row["source1_entity_id"])] = {
                c.strip() for c in cand_str.split(",") if c.strip() and cand_str != "nan"
            }

        for _, row in result.matching_results.iterrows():
            sid = str(row["source1_entity_id"])
            m_str = str(row["matched_entity_ids"]).strip()
            if m_str and m_str != "nan":
                matched_ids = [c.strip() for c in m_str.split(",") if c.strip()]
                for mid in matched_ids:
                    self.assertIn(mid, cand_map.get(sid, set()))

    def test_empty_no_match_cases_handled(self):
        """Test 5: completely unmatched entities receive an empty string match row."""
        # s1 has S1_002 which has zero similarity with any s2/s3 company
        result = run_entity_resolution(
            source1_df=self.s1,
            source2_df=self.s2,
            source3_df=self.s3,
            model_path=self.model_path,
            probability_threshold=0.8,
            validate_output=True,
            save_outputs=False,
        )
        row_002 = result.matching_results[result.matching_results["source1_entity_id"] == "S1_002"]
        self.assertEqual(len(row_002), 1)
        val = str(row_002.iloc[0]["matched_entity_ids"]).strip()
        self.assertTrue(val == "" or val == "nan")

    def test_inference_uses_saved_model_without_retraining(self):
        """Test 6: inference uses the pre-saved model directly without modifying/retraining it."""
        initial_mtime = self.model_path.stat().st_mtime
        result = run_entity_resolution(
            source1_df=self.s1,
            source2_df=self.s2,
            source3_df=self.s3,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
        )
        after_mtime = self.model_path.stat().st_mtime
        self.assertEqual(initial_mtime, after_mtime, "Model file timestamp must not change during inference!")
        self.assertEqual(result.processing_info["source1_records"], 2)


    def test_arbitrary_entity_ids_without_s2_s3_prefixes(self):
        """Test 7: EntityLens can correctly distinguish Source2 and Source3 candidates with arbitrary IDs."""
        s1_arbitrary = pd.DataFrame([{
            "entity_id": "REF_001",
            "business_name": "Global Horizon Logistics",
            "business_address": "100 Port Road, Singapore",
            "country": "Singapore",
        }])
        s2_arbitrary = pd.DataFrame([
            {
                "entity_id": "CUST_A001",
                "business_name": "Global Horizon Logistics Pte Ltd",
                "business_address": "100 Port Rd, Singapore",
                "country": "Singapore",
            },
            {
                "entity_id": "CUST_A002",
                "business_name": "Totally Disjoint Services",
                "business_address": "555 Market St, Sydney",
                "country": "Australia",
            },
        ])
        s3_arbitrary = pd.DataFrame([
            {
                "entity_id": "VENDOR_X001",
                "business_name": "Global Horizon Logistics Corp",
                "business_address": "100 Port Road, Singapore",
                "country": "Singapore",
            },
            {
                "entity_id": "VENDOR_X002",
                "business_name": "Unrelated Bakery",
                "business_address": "12 Bakery Ln, London",
                "country": "United Kingdom",
            },
        ])

        result = run_entity_resolution(
            source1_df=s1_arbitrary,
            source2_df=s2_arbitrary,
            source3_df=s3_arbitrary,
            model_path=self.model_path,
            probability_threshold=0.1,  # lenient threshold for synthetic pair
            margin_threshold=0.01,
            similarity_threshold=50.0,
            validate_output=True,
            save_outputs=False,
        )

        self.assertEqual(len(result.matching_results), 1)
        row = result.matching_results.iloc[0]
        self.assertEqual(row["source1_entity_id"], "REF_001")
        matched_str = str(row["matched_entity_ids"]).strip()
        matched_ids = set(x.strip() for x in matched_str.split(",") if x.strip())

        # Verify arbitrary IDs are accepted and correctly tagged by source
        self.assertIn("CUST_A001", matched_ids)
        self.assertIn("VENDOR_X001", matched_ids)

        # Check explanations have correct source tags based on metadata
        s2_exp = result.match_explanations[result.match_explanations["matched_entity_id"] == "CUST_A001"]
        self.assertFalse(s2_exp.empty)
        self.assertEqual(s2_exp.iloc[0]["matched_source"], "S2")

        s3_exp = result.match_explanations[result.match_explanations["matched_entity_id"] == "VENDOR_X001"]
        self.assertFalse(s3_exp.empty)
        self.assertEqual(s3_exp.iloc[0]["matched_source"], "S3")


if __name__ == "__main__":
    unittest.main()

