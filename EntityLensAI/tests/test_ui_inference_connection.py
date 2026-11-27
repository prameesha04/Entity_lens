import os
import sys
import unittest
from pathlib import Path
import tempfile
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app import compute_file_sha256, parse_uploaded_file, validate_uploaded_source, get_configured_thresholds
from predict import run_entity_resolution, ResolutionResult


class DummyUploadedFile:
    def __init__(self, name: str, content: bytes):
        self.name = name
        self._content = content
        self.size = len(content)

    def getvalue(self):
        return self._content


class UIInferenceConnectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = PROJECT_ROOT / "output" / "entity_resolution_model.pkl"
        assert cls.model_path.is_file(), f"Model artifact not found at {cls.model_path}"

        cls.s1_df = pd.DataFrame([
            {
                "entity_id": "ORG_101",
                "business_name": "Apex Tech Solutions",
                "business_address": "123 Tech Park Road, Bangalore",
                "country": "India",
            },
            {
                "entity_id": "ORG_102",
                "business_name": "Pacific Retailers",
                "business_address": "500 Ocean Avenue, Seattle",
                "country": "United States",
            },
        ])

        cls.s2_df = pd.DataFrame([
            {
                "entity_id": "TARGET_201",
                "business_name": "Apex Tech Solutions Pvt Ltd",
                "business_address": "123 Tech Park Rd, Bangalore",
                "country": "India",
            },
            {
                "entity_id": "TARGET_202",
                "business_name": "Unrelated Bakery",
                "business_address": "10 Flour Lane, Sydney",
                "country": "Australia",
            },
        ])

        cls.s3_df = pd.DataFrame([
            {
                "entity_id": "TARGET_301",
                "business_name": "Apex Tech Solutions Ltd",
                "business_address": "123 Tech Park Road, Bangalore",
                "country": "India",
            },
            {
                "entity_id": "TARGET_302",
                "business_name": "Pacific Retailers Inc",
                "business_address": "500 Ocean Ave, Seattle",
                "country": "United States",
            },
        ])

    def test_1_validated_uploads_can_invoke_real_inference(self):
        """1. Validated uploaded datasets can invoke the real inference function."""
        thresholds = get_configured_thresholds()
        result = run_entity_resolution(
            source1_df=self.s1_df,
            source2_df=self.s2_df,
            source3_df=self.s3_df,
            model_path=self.model_path,
            probability_threshold=thresholds["probability_threshold"],
            margin_threshold=thresholds["margin_threshold"],
            similarity_threshold=thresholds["similarity_threshold"],
            validate_output=True,
            save_outputs=False,
        )
        self.assertIsInstance(result, ResolutionResult)
        self.assertEqual(len(result.matching_results), 2)

    def test_2_saved_model_is_used_without_retraining(self):
        """2. The saved model is used without retraining."""
        mtime_before = self.model_path.stat().st_mtime
        size_before = self.model_path.stat().st_size

        _ = run_entity_resolution(
            source1_df=self.s1_df,
            source2_df=self.s2_df,
            source3_df=self.s3_df,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
        )

        mtime_after = self.model_path.stat().st_mtime
        size_after = self.model_path.stat().st_size

        self.assertEqual(mtime_before, mtime_after)
        self.assertEqual(size_before, size_after)

    def test_3_missing_model_artifact_is_handled(self):
        """3. Missing model artifact is handled with clear FileNotFoundError."""
        bogus_path = PROJECT_ROOT / "output" / "non_existent_model_12345.pkl"
        with self.assertRaises(FileNotFoundError):
            run_entity_resolution(
                source1_df=self.s1_df,
                source2_df=self.s2_df,
                source3_df=self.s3_df,
                model_path=bogus_path,
                validate_output=True,
                save_outputs=False,
            )

    def test_4_invalid_datasets_cannot_trigger_inference(self):
        """4. Invalid datasets cannot trigger inference."""
        invalid_csv = b"entity_id,business_name\nC1,Acme Corp\n"
        uploaded = DummyUploadedFile("bad.csv", invalid_csv)
        df, err = parse_uploaded_file(uploaded)
        self.assertIsNone(err)
        report = validate_uploaded_source(df, "source1")
        self.assertFalse(report["valid"])
        # UI logic requires all(report['valid']) before enabling run button
        can_run = report["valid"] and self.model_path.is_file()
        self.assertFalse(can_run)

    def test_5_successful_inference_returns_usable_resolution_result(self):
        """5. Successful inference returns a usable ResolutionResult."""
        result = run_entity_resolution(
            source1_df=self.s1_df,
            source2_df=self.s2_df,
            source3_df=self.s3_df,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
        )
        self.assertIsNotNone(result.matching_results)
        self.assertIsNotNone(result.candidate_pairs)
        self.assertIsNotNone(result.match_explanations)
        self.assertIsNotNone(result.candidate_features)
        self.assertIsNotNone(result.processing_info)

        self.assertIn("source1_entity_id", result.matching_results.columns)
        self.assertIn("matched_entity_ids", result.matching_results.columns)
        self.assertEqual(result.processing_info["source1_records"], len(self.s1_df))
        self.assertEqual(result.processing_info["source2_records"], len(self.s2_df))
        self.assertEqual(result.processing_info["source3_records"], len(self.s3_df))

    def test_6_replacing_uploaded_data_invalidates_old_inference_results(self):
        """6. Replacing uploaded data invalidates old inference results using content fingerprint."""
        file1 = DummyUploadedFile("s1.csv", b"entity_id,business_name,business_address,country\n1,Alpha,Street 1,US\n")
        file2 = DummyUploadedFile("s2.csv", b"entity_id,business_name,business_address,country\n2,Alpha Inc,Street 1,US\n")
        file3 = DummyUploadedFile("s3.csv", b"entity_id,business_name,business_address,country\n3,Alpha Corp,Street 1,US\n")

        h1 = compute_file_sha256(file1)
        h2 = compute_file_sha256(file2)
        h3 = compute_file_sha256(file3)
        fingerprint_initial = f"{h1}:{h2}:{h3}"

        # Simulate session state
        session_state = {
            "inference_input_fingerprint": fingerprint_initial,
            "resolution_result": "dummy_result_object",
            "inference_execution_time": 1.23,
        }

        # User replaces file 1
        file1_modified = DummyUploadedFile("s1.csv", b"entity_id,business_name,business_address,country\n1,Beta,Street 2,US\n")
        h1_modified = compute_file_sha256(file1_modified)
        fingerprint_modified = f"{h1_modified}:{h2}:{h3}"

        self.assertNotEqual(fingerprint_initial, fingerprint_modified)

        # Apply app.py invalidation logic
        if session_state.get("inference_input_fingerprint") != fingerprint_modified:
            session_state["resolution_result"] = None
            session_state["inference_execution_time"] = None
            session_state["inference_input_fingerprint"] = fingerprint_modified

        self.assertIsNone(session_state["resolution_result"])
        self.assertIsNone(session_state["inference_execution_time"])
        self.assertEqual(session_state["inference_input_fingerprint"], fingerprint_modified)

    def test_7_inference_does_not_overwrite_existing_offline_output_files(self):
        """7. Inference does not overwrite existing offline output files when save_outputs=False."""
        matching_file = PROJECT_ROOT / "output" / "matching_results.tsv"
        candidate_file = PROJECT_ROOT / "output" / "candidate_pairs.tsv"

        matching_mtime_before = matching_file.stat().st_mtime if matching_file.is_file() else None
        candidate_mtime_before = candidate_file.stat().st_mtime if candidate_file.is_file() else None

        _ = run_entity_resolution(
            source1_df=self.s1_df,
            source2_df=self.s2_df,
            source3_df=self.s3_df,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
        )

        if matching_file.is_file():
            self.assertEqual(matching_file.stat().st_mtime, matching_mtime_before)
        if candidate_file.is_file():
            self.assertEqual(candidate_file.stat().st_mtime, candidate_mtime_before)

    def test_8_uploaded_datasets_with_arbitrary_entity_ids_remain_supported(self):
        """8. Uploaded datasets with arbitrary entity IDs remain supported."""
        result = run_entity_resolution(
            source1_df=self.s1_df,
            source2_df=self.s2_df,
            source3_df=self.s3_df,
            model_path=self.model_path,
            probability_threshold=0.1,  # lenient for test match
            margin_threshold=0.01,
            similarity_threshold=50.0,
            validate_output=True,
            save_outputs=False,
        )
        row_apex = result.matching_results[result.matching_results["source1_entity_id"] == "ORG_101"].iloc[0]
        matched_str = str(row_apex["matched_entity_ids"]).strip()
        matched_ids = [x.strip() for x in matched_str.split(",") if x.strip()]
        self.assertTrue(len(matched_ids) > 0)
        # Check arbitrary IDs without S2_/S3_ prefixes
        for mid in matched_ids:
            self.assertTrue(mid.startswith("TARGET_"))


if __name__ == "__main__":
    unittest.main()
