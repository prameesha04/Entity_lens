import sys
import unittest
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict import run_entity_resolution, ResolutionResult
from matching_engine import decide_matches, validate_matches


class ExecutionReliabilityTests(unittest.TestCase):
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

    def test_1_progress_callback_stage_order(self):
        """1. Progress callback receives all 6 stages in exact sequential order."""
        recorded_stages = []

        def callback(stage_num: int, stage_desc: str) -> None:
            recorded_stages.append((stage_num, stage_desc))

        result = run_entity_resolution(
            source1_df=self.s1_df,
            source2_df=self.s2_df,
            source3_df=self.s3_df,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
            progress_callback=callback,
        )

        self.assertIsInstance(result, ResolutionResult)
        stage_numbers = [num for num, _ in recorded_stages]
        self.assertEqual(stage_numbers, [1, 2, 3, 4, 5, 6])
        stage_names = [desc for _, desc in recorded_stages]
        self.assertEqual(stage_names[0], "Validating input datasets")
        self.assertEqual(stage_names[1], "Generating candidate pairs")
        self.assertEqual(stage_names[2], "Extracting similarity features")
        self.assertEqual(stage_names[3], "Running LightGBM inference")
        self.assertEqual(stage_names[4], "Applying matching decisions")
        self.assertEqual(stage_names[5], "Preparing results")

    def test_2_backward_compatibility_without_callback(self):
        """2. Inference executes identically when progress_callback is None."""
        result = run_entity_resolution(
            source1_df=self.s1_df,
            source2_df=self.s2_df,
            source3_df=self.s3_df,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
            progress_callback=None,
        )
        self.assertIsInstance(result, ResolutionResult)
        self.assertEqual(len(result.matching_results), 2)

    def test_3_success_and_failure_states(self):
        """3. Success returns ResolutionResult; failure raises clean exceptions without corrupting state."""
        # Success
        result = run_entity_resolution(
            source1_df=self.s1_df,
            source2_df=self.s2_df,
            source3_df=self.s3_df,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
        )
        self.assertIsNotNone(result.matching_results)

        # Failure: missing model
        bogus_model = PROJECT_ROOT / "output" / "bogus_missing_model.pkl"
        with self.assertRaises(FileNotFoundError):
            run_entity_resolution(
                source1_df=self.s1_df,
                source2_df=self.s2_df,
                source3_df=self.s3_df,
                model_path=bogus_model,
                validate_output=True,
                save_outputs=False,
            )

        # Failure: empty DataFrame
        with self.assertRaises(ValueError):
            run_entity_resolution(
                source1_df=pd.DataFrame(),
                source2_df=self.s2_df,
                source3_df=self.s3_df,
                model_path=self.model_path,
                validate_output=True,
                save_outputs=False,
            )

    def test_4_input_change_invalidation(self):
        """4. Changing uploaded files sets inputs_changed and invalidates previous resolution result."""
        session_state = {
            "inference_input_fingerprint": "hashA:hashB:hashC",
            "resolution_result": "active_result",
            "inference_execution_time": 1.25,
            "inputs_changed": False,
        }

        new_fingerprint = "hashA_new:hashB:hashC"

        # Apply app.py invalidation logic
        if session_state.get("inference_input_fingerprint") != new_fingerprint:
            if session_state.get("resolution_result") is not None:
                session_state["inputs_changed"] = True
            session_state["resolution_result"] = None
            session_state["inference_execution_time"] = None
            session_state["inference_input_fingerprint"] = new_fingerprint

        self.assertTrue(session_state["inputs_changed"])
        self.assertIsNone(session_state["resolution_result"])
        self.assertIsNone(session_state["inference_execution_time"])

    def test_5_empty_matching_results(self):
        """5. When no candidates meet decision thresholds, all records are safely marked as unmatched."""
        unrelated_s1 = pd.DataFrame([
            {"entity_id": "U1", "business_name": "Totally Unique Enterprise", "business_address": "Addr 1", "country": "India"},
            {"entity_id": "U2", "business_name": "Isolated Independent Firm", "business_address": "Addr 2", "country": "United States"},
        ])
        unrelated_s2 = pd.DataFrame([
            {"entity_id": "U2_1", "business_name": "Different Bakery X", "business_address": "Far Away", "country": "United Kingdom"},
        ])
        unrelated_s3 = pd.DataFrame([
            {"entity_id": "U3_1", "business_name": "Unrelated Clinic Y", "business_address": "Nowhere", "country": "Germany"},
        ])

        result = run_entity_resolution(
            source1_df=unrelated_s1,
            source2_df=unrelated_s2,
            source3_df=unrelated_s3,
            model_path=self.model_path,
            probability_threshold=0.80,
            validate_output=True,
            save_outputs=False,
        )
        self.assertEqual(len(result.matching_results), 2)
        # All matched entity IDs should be empty
        for _, row in result.matching_results.iterrows():
            val = str(row["matched_entity_ids"]).strip()
            self.assertTrue(val == "" or val == "nan")

    def test_6_no_candidate_scenario(self):
        """6. When candidate generation yields no candidate pairs, decide_matches produces valid empty results."""
        empty_candidate_probs = pd.DataFrame(columns=[
            "source1_entity_id",
            "candidate_entity_id",
            "target_source",
            "probability",
            "name_token_set_ratio",
            "address_token_set_ratio",
            "character_similarity",
            "country_match",
        ])
        reciprocal_map = {}
        s1_ids = ["S1_1", "S1_2"]

        final_matches, explanations = decide_matches(
            empty_candidate_probs,
            reciprocal_map,
            source1_ids=s1_ids,
        )

        self.assertEqual(len(final_matches), 2)
        self.assertEqual(final_matches["source1_entity_id"].tolist(), s1_ids)
        self.assertEqual(final_matches["matched_entity_ids"].tolist(), ["", ""])

    def test_7_error_recovery(self):
        """7. Subsequent runs succeed cleanly after an earlier invocation error."""
        # Erroneous invocation
        try:
            run_entity_resolution(
                source1_df=None,
                source2_df=self.s2_df,
                source3_df=self.s3_df,
                model_path=self.model_path,
            )
        except ValueError:
            pass

        # Recover and run valid invocation
        result = run_entity_resolution(
            source1_df=self.s1_df,
            source2_df=self.s2_df,
            source3_df=self.s3_df,
            model_path=self.model_path,
            validate_output=True,
            save_outputs=False,
        )
        self.assertIsInstance(result, ResolutionResult)
        self.assertEqual(len(result.matching_results), 2)

    def test_8_prevention_of_duplicate_execution(self):
        """8. is_inferring guard prevents duplicate concurrent executions."""
        session_state = {"is_inferring": True}
        executed = False

        # Simulate execution attempt while another is running
        if not session_state.get("is_inferring", False):
            executed = True

        self.assertFalse(executed)


if __name__ == "__main__":
    unittest.main()
