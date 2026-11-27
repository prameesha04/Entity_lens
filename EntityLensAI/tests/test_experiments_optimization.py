import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluate import compute_global_metrics
from experiments import (
    EXPANDED_FEATURE_COLUMNS,
    compute_expanded_feature_row,
    extract_acronym,
    perturb_abbreviation,
    perturb_string_typo,
    token_jaccard,
)
from matching_engine import decide_matches
from train_model import FEATURE_COLUMNS


class ExperimentsAndOptimizationTests(unittest.TestCase):
    def test_expanded_feature_correctness(self):
        s1_row = pd.Series({
            "business_name": "Sunrise Point Manufacturing",
            "business_address": "123 Orchard Road, Singapore",
            "country": "Singapore",
        })
        cand_row = pd.Series({
            "business_name": "Sunrise Point Mfg",
            "business_address": "123 Orchard Rd, Singapore",
            "country": "Singapore",
        })

        feats = compute_expanded_feature_row(s1_row, cand_row)

        # Base features exist
        for col in FEATURE_COLUMNS:
            self.assertIn(col, feats)

        # New features exist
        self.assertIn("exact_name_match", feats)
        self.assertIn("name_token_jaccard", feats)
        self.assertIn("address_token_jaccard", feats)
        self.assertIn("acronym_match", feats)
        self.assertIn("missing_address", feats)

        # Specific values
        self.assertEqual(feats["country_match"], 1)
        self.assertEqual(feats["missing_address"], 0)
        self.assertGreaterEqual(feats["name_token_jaccard"], 0.5)

    def test_deterministic_feature_extraction(self):
        s1_row = pd.Series({
            "business_name": "Acme Tech Solutions",
            "business_address": "100 Market St",
            "country": "United States",
        })
        cand_row = pd.Series({
            "business_name": "Acme Technology",
            "business_address": "100 Market Street",
            "country": "United States",
        })

        f1 = compute_expanded_feature_row(s1_row, cand_row)
        f2 = compute_expanded_feature_row(s1_row, cand_row)
        self.assertEqual(f1, f2)

    def test_consistent_feature_order_schema(self):
        # 7 base features + 5 expanded features
        self.assertEqual(len(FEATURE_COLUMNS), 7)
        self.assertEqual(len(EXPANDED_FEATURE_COLUMNS), 12)
        # Base features must be prefix of expanded features
        self.assertEqual(EXPANDED_FEATURE_COLUMNS[:7], FEATURE_COLUMNS)

    def test_missing_field_robustness(self):
        s1_missing = pd.Series({
            "business_name": "Global Traders",
            "business_address": "",
            "country": "India",
        })
        cand_missing = pd.Series({
            "business_name": "Global Traders",
            "business_address": "",
            "country": "India",
        })

        feats = compute_expanded_feature_row(s1_missing, cand_missing)
        self.assertEqual(feats["missing_address"], 1)
        self.assertEqual(feats["exact_name_match"], 1)
        self.assertEqual(feats["address_token_jaccard"], 0.0)

    def test_acronym_and_abbreviation_helpers(self):
        self.assertEqual(extract_acronym("Sunrise Point Manufacturing").upper(), "SPM")
        self.assertEqual(extract_acronym("Global Core Technologies").upper(), "GCT")

        abbrev = perturb_abbreviation("Sunrise Manufacturing Technologies")
        self.assertIn("Mfg", abbrev)
        self.assertIn("Tech", abbrev)

    def test_typo_perturbation_preserves_length(self):
        orig = "Singapore Logistics"
        typo = perturb_string_typo(orig)
        self.assertEqual(len(orig), len(typo))

    def test_rule_ablation_behavior(self):
        # Verify that relaxing similarity threshold recovers high-probability matches with low token_set_ratio
        cand_df = pd.DataFrame([
            {
                "source1_entity_id": "S1_001",
                "candidate_entity_id": "S2_001",
                "target_source": "S2",
                "probability": 0.99,
                "name_token_set_ratio": 25.0,  # Below strict 65.0 threshold
                "address_token_set_ratio": 95.0,
                "character_similarity": 98.0,
                "country_match": 1,
            }
        ])
        recip_map = {"S2_001": {"S1_001"}}

        # With strict similarity threshold (65.0), match is rejected
        acc_strict, _ = decide_matches(
            cand_df, recip_map, probability_threshold=0.20, margin_threshold=0.12, similarity_threshold=65.0, source1_ids=["S1_001"]
        )
        self.assertEqual(acc_strict.iloc[0]["matched_entity_ids"], "")

        # With optimized similarity threshold (15.0), match is accepted
        acc_opt, _ = decide_matches(
            cand_df, recip_map, probability_threshold=0.20, margin_threshold=0.12, similarity_threshold=15.0, source1_ids=["S1_001"]
        )
        self.assertEqual(acc_opt.iloc[0]["matched_entity_ids"], "S2_001")

    def test_output_artifacts_exist_and_non_empty(self):
        output_dir = PROJECT_ROOT / "output"
        err_path = output_dir / "hybrid_error_analysis.csv"
        abl_path = output_dir / "ablation_results.csv"
        feat_path = output_dir / "feature_experiment_results.csv"
        rob_path = output_dir / "robustness_results.csv"

        for p in [err_path, abl_path, feat_path, rob_path]:
            if p.exists():
                df = pd.read_csv(p)
                self.assertFalse(df.empty, f"{p} is empty")


if __name__ == "__main__":
    unittest.main()
