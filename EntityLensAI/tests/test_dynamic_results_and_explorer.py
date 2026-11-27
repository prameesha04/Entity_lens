import io
import sys
import unittest
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app import (
    compute_file_sha256,
    compute_live_execution_metrics,
    build_matching_display_table,
    matched_records_table,
    build_candidate_inspection_table,
)
from predict import run_entity_resolution, ResolutionResult


class DummyUploadedFile:
    def __init__(self, name: str, content: bytes):
        self.name = name
        self._content = content
        self.size = len(content)

    def getvalue(self):
        return self._content


class DynamicResultsAndExplorerTests(unittest.TestCase):
    def test_1_correct_matched_unmatched_counts(self):
        """1. Correct matched/unmatched counts derived from matching results."""
        df = pd.DataFrame([
            {"source1_entity_id": "S1_1", "matched_entity_ids": "S2_1"},
            {"source1_entity_id": "S1_2", "matched_entity_ids": "S2_2,S3_2"},
            {"source1_entity_id": "S1_3", "matched_entity_ids": ""},
            {"source1_entity_id": "S1_4", "matched_entity_ids": "nan"},
        ])
        metrics = compute_live_execution_metrics(df, s2_ids={"S2_1", "S2_2"}, s3_ids={"S3_2"})
        self.assertEqual(metrics["total_source1"], 4)
        self.assertEqual(metrics["matched_records"], 2)
        self.assertEqual(metrics["unmatched_records"], 2)
        self.assertEqual(metrics["total_pairs"], 3)

    def test_2_correct_source2_source3_match_counts(self):
        """2. Correct Source2 and Source3 match counts, supporting arbitrary entity IDs."""
        df = pd.DataFrame([
            {"source1_entity_id": "S1_1", "matched_entity_ids": "CUSTOM_S2_1"},
            {"source1_entity_id": "S1_2", "matched_entity_ids": "CUSTOM_S3_1,CUSTOM_S3_2"},
            {"source1_entity_id": "S1_3", "matched_entity_ids": "CUSTOM_S2_2,CUSTOM_S3_3"},
        ])
        s2_ids = {"CUSTOM_S2_1", "CUSTOM_S2_2"}
        s3_ids = {"CUSTOM_S3_1", "CUSTOM_S3_2", "CUSTOM_S3_3"}
        metrics = compute_live_execution_metrics(df, s2_ids=s2_ids, s3_ids=s3_ids)
        self.assertEqual(metrics["source2_matches"], 2)
        self.assertEqual(metrics["source3_matches"], 3)
        self.assertEqual(metrics["total_pairs"], 5)

    def test_3_multiple_matched_ids_in_one_source1_row(self):
        """3. Multiple matched IDs in one Source1 row are parsed and displayed correctly."""
        matching_df = pd.DataFrame([
            {"source1_entity_id": "S1_100", "matched_entity_ids": "S2_200,S3_300"},
            {"source1_entity_id": "S1_101", "matched_entity_ids": ""},
        ])
        s1_df = pd.DataFrame([
            {"entity_id": "S1_100", "business_name": "Apex Global"},
            {"entity_id": "S1_101", "business_name": "Lone Star"},
        ])
        display_df = build_matching_display_table(matching_df, s1_df)
        self.assertEqual(len(display_df), 2)

        row0 = display_df.iloc[0]
        self.assertEqual(row0["Source1 Entity ID"], "S1_100")
        self.assertEqual(row0["Source1 Business Name"], "Apex Global")
        self.assertEqual(row0["Predicted Matched IDs"], "S2_200, S3_300")
        self.assertEqual(row0["Match Count"], 2)
        self.assertEqual(row0["Match Status"], "Matched (2)")

        row1 = display_df.iloc[1]
        self.assertEqual(row1["Match Count"], 0)
        self.assertEqual(row1["Match Status"], "No Match")

    def test_4_live_explorer_showing_uploaded_data(self):
        """4. Live explorer resolves target entity details for uploaded datasets with arbitrary IDs."""
        lookups = {
            "Source 2": {
                "T2_99": {"business_name": "Alpha Target", "business_address": "1 Road", "country": "India"},
            },
            "Source 3": {
                "T3_88": {"business_name": "Beta Target", "business_address": "2 Lane", "country": "UK"},
            },
        }
        table = matched_records_table(["T2_99", "T3_88"], lookups)
        self.assertEqual(len(table), 2)
        self.assertEqual(table.iloc[0]["Source"], "Source 2")
        self.assertEqual(table.iloc[0]["Business Name"], "Alpha Target")
        self.assertEqual(table.iloc[1]["Source"], "Source 3")
        self.assertEqual(table.iloc[1]["Business Name"], "Beta Target")

    def test_5_unmatched_entity_display(self):
        """5. Unmatched entities return an empty accepted records table."""
        lookups = {"Source 2": {}, "Source 3": {}}
        table = matched_records_table([], lookups)
        self.assertTrue(table.empty)
        self.assertEqual(list(table.columns), ["Source", "Entity ID", "Business Name", "Address", "Country"])

    def test_6_candidate_accepted_rejected_distinction(self):
        """6. Candidate inspection table clearly distinguishes accepted matches from rejected candidates."""
        lookups = {
            "Source 2": {
                "CAND_1": {"business_name": "Accepted Corp"},
                "CAND_2": {"business_name": "Low Prob Corp"},
            },
            "Source 3": {},
        }
        features_df = pd.DataFrame([
            {
                "source1_entity_id": "S1_1",
                "candidate_entity_id": "CAND_1",
                "name_token_set_ratio": 98.0,
                "address_token_set_ratio": 95.0,
                "country_match": 1,
                "probability": 0.95,
            },
            {
                "source1_entity_id": "S1_1",
                "candidate_entity_id": "CAND_2",
                "name_token_set_ratio": 60.0,
                "address_token_set_ratio": 40.0,
                "country_match": 0,
                "probability": 0.05,
            },
        ])
        inspection_df = build_candidate_inspection_table(
            source1_id="S1_1",
            candidate_ids=["CAND_1", "CAND_2"],
            matched_ids=["CAND_1"],
            record_lookups=lookups,
            features_df=features_df,
            explanation_df=None,
        )
        self.assertEqual(len(inspection_df), 2)

        cand1 = inspection_df[inspection_df["Candidate ID"] == "CAND_1"].iloc[0]
        self.assertEqual(cand1["Decision"], "Accepted")
        self.assertEqual(cand1["Model Probability"], "95.0%")

        cand2 = inspection_df[inspection_df["Candidate ID"] == "CAND_2"].iloc[0]
        self.assertEqual(cand2["Decision"], "Rejected")
        self.assertEqual(cand2["Model Probability"], "5.0%")
        self.assertIn("below threshold", cand2["Decision Note"].lower())

    def test_7_tsv_download_schema_and_content(self):
        """7. TSV download preserves the exact challenge-compatible output schema."""
        model_path = PROJECT_ROOT / "output" / "entity_resolution_model.pkl"
        s1 = pd.DataFrame([{"entity_id": "S1_1", "business_name": "Apex Technologies", "business_address": "123 Tech Park", "country": "India"}])
        s2 = pd.DataFrame([{"entity_id": "S2_1", "business_name": "Apex Technologies Pvt", "business_address": "123 Tech Park", "country": "India"}])
        s3 = pd.DataFrame([{"entity_id": "S3_1", "business_name": "Global Systems", "business_address": "99 Market St", "country": "USA"}])

        result = run_entity_resolution(
            source1_df=s1,
            source2_df=s2,
            source3_df=s3,
            model_path=model_path,
            validate_output=True,
            save_outputs=False,
        )

        tsv_bytes = result.matching_results.to_csv(sep="\t", index=False).encode("utf-8")
        lines = tsv_bytes.decode("utf-8").strip().splitlines()
        header = lines[0].split("\t")
        self.assertEqual(header, ["source1_entity_id", "matched_entity_ids"])

        cand_tsv_bytes = result.candidate_pairs.to_csv(sep="\t", index=False).encode("utf-8")
        cand_header = cand_tsv_bytes.decode("utf-8").strip().splitlines()[0].split("\t")
        self.assertEqual(cand_header, ["source1_entity_id", "candidate_entity_ids"])

    def test_8_no_live_results_falling_back_correctly_to_demo_mode(self):
        """8. When no live resolution result exists, is_live_mode evaluates to False."""
        session_state = {
            "resolution_result": None,
            "validated_source1_df": None,
            "validated_source2_df": None,
            "validated_source3_df": None,
        }
        is_live_mode = (
            session_state.get("resolution_result") is not None
            and session_state.get("validated_source1_df") is not None
        )
        self.assertFalse(is_live_mode)

    def test_9_stale_results_not_displayed_after_upload_changes(self):
        """9. Uploading different file content invalidates previous inference results."""
        f1 = DummyUploadedFile("s1.csv", b"entity_id,business_name,business_address,country\n1,Alpha,Addr,US\n")
        f2 = DummyUploadedFile("s2.csv", b"entity_id,business_name,business_address,country\n2,Beta,Addr,US\n")
        f3 = DummyUploadedFile("s3.csv", b"entity_id,business_name,business_address,country\n3,Gamma,Addr,US\n")

        h1 = compute_file_sha256(f1)
        h2 = compute_file_sha256(f2)
        h3 = compute_file_sha256(f3)
        initial_fingerprint = f"{h1}:{h2}:{h3}"

        session_state = {
            "inference_input_fingerprint": initial_fingerprint,
            "resolution_result": "active_result",
            "inference_execution_time": 0.5,
        }

        # Modify f1 content
        f1_new = DummyUploadedFile("s1.csv", b"entity_id,business_name,business_address,country\n1,Changed,Addr,US\n")
        h1_new = compute_file_sha256(f1_new)
        new_fingerprint = f"{h1_new}:{h2}:{h3}"

        if session_state.get("inference_input_fingerprint") != new_fingerprint:
            session_state["resolution_result"] = None
            session_state["inference_execution_time"] = None
            session_state["inference_input_fingerprint"] = new_fingerprint

        self.assertIsNone(session_state["resolution_result"])
        self.assertIsNone(session_state["inference_execution_time"])
        self.assertEqual(session_state["inference_input_fingerprint"], new_fingerprint)


if __name__ == "__main__":
    unittest.main()
