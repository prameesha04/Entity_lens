"""
src/experiments.py — Reproducible ML Error Analysis, Ablation Study,
Feature Engineering Experiments, and Robustness Evaluation for EntityLens AI.

Strictly preserves the production model and inference outputs.
All experiment outputs are saved in the output/ directory.
"""

import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from candidate_generation import generate_candidate_pairs
from evaluate import compute_global_metrics, compute_precision_recall_f05, load_ground_truth
from feature_engineering import (
    build_record_lookup,
    compute_feature_row,
    generate_features_for_candidates,
    normalize_character_text,
    normalize_text,
)
from matching_engine import (
    MARGIN_THRESHOLD,
    PROBABILITY_THRESHOLD,
    SIMILARITY_THRESHOLD,
    build_candidate_predictions,
    build_reciprocal_map,
    decide_matches,
    load_model,
)
from run_pipeline import split_source1_entities
from train_model import FEATURE_COLUMNS, build_training_frame, train_model

RANDOM_SEED = 42

EXPANDED_FEATURE_COLUMNS = FEATURE_COLUMNS + [
    "exact_name_match",
    "name_token_jaccard",
    "address_token_jaccard",
    "acronym_match",
    "missing_address",
]


def token_jaccard(tokens1: List[str], tokens2: List[str]) -> float:
    set1, set2 = set(tokens1), set(tokens2)
    if not set1 or not set2:
        return 0.0
    return float(len(set1 & set2) / len(set1 | set2))


def extract_acronym(text: str) -> str:
    words = text.split()
    return "".join(w[0] for w in words if w)


def compute_expanded_feature_row(source1_record: pd.Series, candidate_record: pd.Series) -> Dict[str, Any]:
    """Compute base 7 features + 5 targeted features deterministically."""
    base_features = compute_feature_row(source1_record, candidate_record)

    name1 = str(source1_record["business_name"])
    name2 = str(candidate_record["business_name"])
    addr1 = str(source1_record["business_address"])
    addr2 = str(candidate_record["business_address"])

    norm_name1 = normalize_text(name1)
    norm_name2 = normalize_text(name2)
    norm_addr1 = normalize_text(addr1)
    norm_addr2 = normalize_text(addr2)

    tokens_n1 = norm_name1.split()
    tokens_n2 = norm_name2.split()
    tokens_a1 = norm_addr1.split()
    tokens_a2 = norm_addr2.split()

    exact_name_match = int(norm_name1 == norm_name2 and len(norm_name1) > 0)
    name_token_jaccard = round(token_jaccard(tokens_n1, tokens_n2), 4)
    address_token_jaccard = round(token_jaccard(tokens_a1, tokens_a2), 4)

    acr1 = extract_acronym(norm_name1)
    acr2 = extract_acronym(norm_name2)
    # Acronym match: either full acronym matches or one name is the acronym of the other
    acronym_match = int(
        (len(acr1) >= 2 and acr1 == acr2)
        or (len(norm_name1) <= 5 and norm_name1 == acr2)
        or (len(norm_name2) <= 5 and norm_name2 == acr1)
    )

    missing_address = int(len(norm_addr1) == 0 or len(norm_addr2) == 0)

    return {
        **base_features,
        "exact_name_match": exact_name_match,
        "name_token_jaccard": name_token_jaccard,
        "address_token_jaccard": address_token_jaccard,
        "acronym_match": acronym_match,
        "missing_address": missing_address,
    }


def compute_macro_f05(ground_truth: Dict[str, Set[str]], predictions: Dict[str, Set[str]]) -> float:
    macro_scores = []
    for s1_id in ground_truth:
        actual = ground_truth.get(s1_id, set())
        pred = predictions.get(s1_id, set())
        if not actual and not pred:
            macro_scores.append(1.0)
        elif not actual and pred:
            macro_scores.append(0.0)
        elif actual and not pred:
            macro_scores.append(0.0)
        else:
            _, _, f05_val = compute_precision_recall_f05(pred, actual)
            macro_scores.append(f05_val)
    return float(np.mean(macro_scores)) if macro_scores else 0.0


# =============================================================================
# TASK 2: False Negative Error Analysis
# =============================================================================
def run_hybrid_error_analysis(
    cand_features: pd.DataFrame,
    reciprocal_map: Dict[str, Set[str]],
    ground_truth: Dict[str, Set[str]],
    cand_lookup: Dict[str, Set[str]],
    output_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, int]]:
    """
    Identify every true match rejected by the Hybrid framework.
    Classify failures into candidate miss, probability, margin, similarity, and reciprocal checks.
    """
    records = []
    individual_counts = {
        "candidate_generation_miss": 0,
        "probability_threshold": 0,
        "margin_threshold": 0,
        "similarity_threshold": 0,
        "reciprocal_restriction": 0,
        "not_top_candidate": 0,
    }
    primary_counts = {
        "candidate_generation_miss": 0,
        "similarity_threshold": 0,
        "margin_threshold": 0,
        "probability_threshold": 0,
        "reciprocal_restriction": 0,
        "not_top_candidate": 0,
    }

    grouped_features = {
        s1_id: group for s1_id, group in cand_features.groupby("source1_entity_id")
    }

    for s1_id, true_cids in ground_truth.items():
        s1_cands = cand_lookup.get(s1_id, set())
        s1_df = grouped_features.get(s1_id, pd.DataFrame())

        for true_cid in true_cids:
            if true_cid not in s1_cands:
                individual_counts["candidate_generation_miss"] += 1
                primary_counts["candidate_generation_miss"] += 1
                records.append({
                    "source1_entity_id": s1_id,
                    "target_entity_id": true_cid,
                    "target_source": "S2" if "S2" in true_cid else "S3",
                    "model_probability": "",
                    "name_token_set_ratio": "",
                    "margin": "",
                    "reciprocal_ok": 0,
                    "rejection_reasons": "candidate_generation_miss",
                    "primary_rejection_reason": "candidate_generation_miss",
                })
                continue

            c_row = s1_df[s1_df["candidate_entity_id"] == true_cid] if not s1_df.empty else pd.DataFrame()
            if c_row.empty:
                continue

            row = c_row.iloc[0]
            prob = float(row["probability"])
            sim = float(row["name_token_set_ratio"])
            target_src = "S2" if ("target_source" in row and str(row["target_source"]) == "S2") or str(true_cid).startswith("S2_") else "S3"

            # Group candidates for this source
            if "target_source" in s1_df.columns:
                src_cands = s1_df[s1_df["target_source"].astype(str) == target_src].sort_values("probability", ascending=False)
            else:
                src_cands = s1_df[s1_df["candidate_entity_id"].astype(str).str.startswith(f"{target_src}_")].sort_values("probability", ascending=False)

            cand_id_list = list(src_cands["candidate_entity_id"])
            rank = cand_id_list.index(true_cid) + 1 if true_cid in cand_id_list else 999

            top_prob = float(src_cands.iloc[0]["probability"]) if not src_cands.empty else 0.0
            second_prob = float(src_cands.iloc[1]["probability"]) if len(src_cands) > 1 else 0.0
            margin = top_prob - second_prob

            recip_ok = s1_id in reciprocal_map.get(true_cid, set())

            # Evaluate thresholds
            fail_prob = prob < PROBABILITY_THRESHOLD
            fail_sim = sim < SIMILARITY_THRESHOLD
            fail_rank = rank > 1
            fail_margin = margin < MARGIN_THRESHOLD if rank == 1 else True
            fail_recip = not recip_ok

            # Update individual counts
            if fail_prob:
                individual_counts["probability_threshold"] += 1
            if fail_sim:
                individual_counts["similarity_threshold"] += 1
            if fail_rank:
                individual_counts["not_top_candidate"] += 1
            if fail_margin:
                individual_counts["margin_threshold"] += 1
            if fail_recip:
                individual_counts["reciprocal_restriction"] += 1

            all_reasons = []
            if fail_sim:
                all_reasons.append("similarity_threshold")
            if fail_margin:
                all_reasons.append("margin_threshold")
            if fail_prob:
                all_reasons.append("probability_threshold")
            if fail_recip:
                all_reasons.append("reciprocal_restriction")
            if fail_rank:
                all_reasons.append("not_top_candidate")

            if all_reasons:
                primary = all_reasons[0]
                primary_counts[primary] += 1
                records.append({
                    "source1_entity_id": s1_id,
                    "target_entity_id": true_cid,
                    "target_source": target_src,
                    "model_probability": round(prob, 4),
                    "name_token_set_ratio": round(sim, 2),
                    "margin": round(margin, 4),
                    "reciprocal_ok": int(recip_ok),
                    "rejection_reasons": "|".join(all_reasons),
                    "primary_rejection_reason": primary,
                })

    err_df = pd.DataFrame(records)
    output_path.parent.mkdir(exist_ok=True)
    err_df.to_csv(output_path, index=False)
    return err_df, individual_counts, primary_counts


# =============================================================================
# TASK 3: Decision Rule Ablation Study
# =============================================================================
def run_ablation_study(
    cand_features: pd.DataFrame,
    reciprocal_map: Dict[str, Set[str]],
    val_s1_ids: List[str],
    ground_truth: Dict[str, Set[str]],
    output_path: Path,
) -> pd.DataFrame:
    """
    Run controlled decision rule ablations on validation data:
    1. Prob only
    2. Prob + Margin
    3. Prob + Sim
    4. Prob + Recip
    5. Full Existing Hybrid
    6. Validation-Optimized Hybrid (Prob + Margin + Reciprocal + relaxed similarity floor)
    """
    all_recip = {cid: set(val_s1_ids) for cid in cand_features["candidate_entity_id"].unique()}

    def evaluate_configuration(
        p_thresh: float,
        m_thresh: float,
        s_thresh: float,
        use_recip: bool,
    ) -> Dict[str, Any]:
        rmap = reciprocal_map if use_recip else all_recip
        acc, _ = decide_matches(
            cand_features,
            rmap,
            probability_threshold=p_thresh,
            margin_threshold=m_thresh,
            similarity_threshold=s_thresh,
            source1_ids=val_s1_ids,
        )
        preds = {}
        for _, row in acc.iterrows():
            sid = str(row["source1_entity_id"])
            m_str = str(row["matched_entity_ids"]).strip()
            preds[sid] = set(x.strip() for x in m_str.split(",") if x.strip()) if m_str and m_str != "nan" else set()

        m = compute_global_metrics(ground_truth, preds)
        macro_f05 = compute_macro_f05(ground_truth, preds)
        return {
            "true_positives": m["true_positives"],
            "false_positives": m["false_positives"],
            "false_negatives": m["false_negatives"],
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f05": round(m["f05"], 4),
            "macro_f05": round(macro_f05, 4),
        }

    ablation_configs = [
        ("1. Probability Threshold Only", 0.20, 0.0, 0.0, False),
        ("2. Probability + Margin", 0.20, MARGIN_THRESHOLD, 0.0, False),
        ("3. Probability + Similarity Floor", 0.20, 0.0, SIMILARITY_THRESHOLD, False),
        ("4. Probability + Reciprocal Check", 0.20, 0.0, 0.0, True),
        ("5. Full Existing Hybrid", 0.20, MARGIN_THRESHOLD, SIMILARITY_THRESHOLD, True),
        ("6. Validation-Optimized Hybrid (relaxed sim floor=15.0)", 0.20, MARGIN_THRESHOLD, 15.0, True),
    ]

    rows = []
    for name, p, m, s, r in ablation_configs:
        t0 = time.perf_counter()
        res = evaluate_configuration(p, m, s, r)
        elapsed = time.perf_counter() - t0
        rows.append({
            "Configuration": name,
            "Probability Thresh": p,
            "Margin Thresh": m,
            "Similarity Thresh": s,
            "Reciprocal Check": r,
            "Time (s)": round(elapsed, 4),
            **res,
        })

    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(output_path, index=False)
    return ablation_df


# =============================================================================
# TASK 4 & 5: Feature Engineering & Controlled Model Comparison
# =============================================================================
def generate_expanded_features(
    pairs_df: pd.DataFrame,
    s1_df: pd.DataFrame,
    s2_df: pd.DataFrame,
    s3_df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate expanded 12 features for candidate pairs deterministically."""
    lookup1 = build_record_lookup(s1_df)
    lookup2 = build_record_lookup(s2_df)
    lookup3 = build_record_lookup(s3_df)

    rows = []
    for _, row in pairs_df.iterrows():
        s1_id = str(row["source1_entity_id"])
        cand_text = str(row["candidate_entity_ids"]).strip()
        if not cand_text or cand_text == "nan":
            continue

        c_ids = [c.strip() for c in cand_text.split(",") if c.strip()]
        r1 = lookup1.get(s1_id)
        if r1 is None:
            continue

        for cid in c_ids:
            if cid in lookup2:
                r2 = lookup2[cid]
                target_src = "S2"
            elif cid in lookup3:
                r2 = lookup3[cid]
                target_src = "S3"
            else:
                continue

            feats = compute_expanded_feature_row(r1, r2)
            rows.append({
                "source1_entity_id": s1_id,
                "candidate_entity_id": cid,
                "target_source": target_src,
                **feats,
            })

    return pd.DataFrame(rows)


def build_expanded_training_frame(expanded_features_df: pd.DataFrame, ground_truth: Dict[str, Set[str]]) -> pd.DataFrame:
    """Attach labels and preserve all 12 expanded feature columns."""
    df = expanded_features_df.copy()
    labels = []
    for _, row in df.iterrows():
        sid = str(row["source1_entity_id"])
        cid = str(row["candidate_entity_id"])
        matches = ground_truth.get(sid, set())
        labels.append(int(cid in matches))
    df["label"] = labels
    return df


def run_feature_experiments(
    train_fold_base: pd.DataFrame,
    train_fold_exp: pd.DataFrame,
    val_features_base: pd.DataFrame,
    val_features_exp: pd.DataFrame,
    test_features_base: pd.DataFrame,
    test_features_exp: pd.DataFrame,
    val_truth: Dict[str, Set[str]],
    test_truth: Dict[str, Set[str]],
    val_s1: pd.DataFrame,
    test_s1: pd.DataFrame,
    s2_train: pd.DataFrame,
    s3_train: pd.DataFrame,
    s2_test: pd.DataFrame,
    s3_test: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    """
    Controlled comparison:
    1. Existing 7-feature LightGBM (Raw)
    2. Expanded 12-feature LightGBM (Raw)
    3. Existing Hybrid (7 features, p=0.20, m=0.12, s=65.0, recip=True)
    4. Optimized Hybrid (7 features, p=0.20, m=0.12, s=15.0, recip=True)
    5. Optimized Hybrid + Expanded Features (12 features, p=0.20, m=0.12, s=15.0, recip=True)
    """
    y_train = train_fold_base["label"]

    # 1. Fit Base LightGBM
    lgb_base = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, random_state=RANDOM_SEED, verbose=-1)
    lgb_base.fit(train_fold_base[FEATURE_COLUMNS], y_train)

    # 2. Fit Expanded LightGBM
    lgb_exp = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, random_state=RANDOM_SEED, verbose=-1)
    lgb_exp.fit(train_fold_exp[EXPANDED_FEATURE_COLUMNS], y_train)

    # Predictions for test
    test_base = test_features_base.copy()
    test_base["probability"] = lgb_base.predict_proba(test_base[FEATURE_COLUMNS])[:, 1]

    test_exp = test_features_exp.copy()
    test_exp["probability"] = lgb_exp.predict_proba(test_exp[EXPANDED_FEATURE_COLUMNS])[:, 1]

    recip_test = build_reciprocal_map(test_s1, s2_test, s3_test)
    test_s1_ids = test_s1["entity_id"].astype(str).tolist()

    # Model evaluation helper
    def eval_model(
        feat_df: pd.DataFrame,
        use_rules: bool,
        p_thresh: float,
        m_thresh: float,
        s_thresh: float,
        use_recip: bool,
    ) -> Tuple[Dict[str, Any], float]:
        t0 = time.perf_counter()
        if not use_rules:
            # Raw probability match
            preds = {sid: set() for sid in test_s1_ids}
            for sid, grp in feat_df.groupby("source1_entity_id"):
                for src_tag in ("S2", "S3"):
                    if "target_source" in grp.columns:
                        sub = grp[grp["target_source"].astype(str) == src_tag].sort_values("probability", ascending=False)
                    else:
                        sub = grp[grp["candidate_entity_id"].astype(str).str.startswith(f"{src_tag}_")].sort_values("probability", ascending=False)
                    if not sub.empty and float(sub.iloc[0]["probability"]) >= p_thresh:
                        preds[sid].add(str(sub.iloc[0]["candidate_entity_id"]))
        else:
            acc, _ = decide_matches(
                feat_df,
                recip_test if use_recip else {},
                probability_threshold=p_thresh,
                margin_threshold=m_thresh,
                similarity_threshold=s_thresh,
                source1_ids=test_s1_ids,
            )
            preds = {}
            for _, row in acc.iterrows():
                sid = str(row["source1_entity_id"])
                m_str = str(row["matched_entity_ids"]).strip()
                preds[sid] = set(x.strip() for x in m_str.split(",") if x.strip()) if m_str and m_str != "nan" else set()

        elapsed = time.perf_counter() - t0
        m = compute_global_metrics(test_truth, preds)
        macro_f05 = compute_macro_f05(test_truth, preds)
        return {
            "true_positives": m["true_positives"],
            "false_positives": m["false_positives"],
            "false_negatives": m["false_negatives"],
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f05": round(m["f05"], 4),
            "macro_f05": round(macro_f05, 4),
        }, elapsed

    experiments = [
        ("LightGBM 7-feat (Raw Prob)", test_base, False, 0.10, 0.0, 0.0, False),
        ("LightGBM 12-feat (Raw Prob)", test_exp, False, 0.10, 0.0, 0.0, False),
        ("Existing Hybrid (7-feat)", test_base, True, 0.20, MARGIN_THRESHOLD, SIMILARITY_THRESHOLD, True),
        ("Optimized Hybrid (7-feat, sim=15.0)", test_base, True, 0.20, MARGIN_THRESHOLD, 15.0, True),
        ("Optimized Hybrid (12-feat, sim=15.0)", test_exp, True, 0.20, MARGIN_THRESHOLD, 15.0, True),
    ]

    res_rows = []
    for name, df, rules, p, m, s, r in experiments:
        metrics, el = eval_model(df, rules, p, m, s, r)
        res_rows.append({
            "Experiment": name,
            "Feature Count": 12 if "12-feat" in name else 7,
            "Probability Thresh": p,
            "Margin Thresh": m,
            "Similarity Thresh": s,
            "Reciprocal Check": r,
            "Time (s)": round(el, 4),
            **metrics,
        })

    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(output_path, index=False)
    return res_df


# =============================================================================
# TASK 6: Generalization and Robustness Testing
# =============================================================================
def perturb_string_typo(text: str) -> str:
    if len(text) < 4:
        return text
    idx = random.randint(1, len(text) - 2)
    # Swap two adjacent characters
    chars = list(text)
    chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def perturb_abbreviation(text: str) -> str:
    replacements = {
        "Manufacturing": "Mfg",
        "Technologies": "Tech",
        "Solutions": "Soln",
        "Corporation": "Corp",
        "Limited": "Ltd",
        "International": "Intl",
    }
    res = text
    for k, v in replacements.items():
        res = re.sub(rf"\b{k}\b", v, res, flags=re.IGNORECASE)
    return res


def perturb_word_order(text: str) -> str:
    words = text.split()
    if len(words) >= 3:
        words[0], words[1] = words[1], words[0]
        return " ".join(words)
    return text


def evaluate_robustness_perturbations(
    base_s1: pd.DataFrame,
    base_s2: pd.DataFrame,
    base_s3: pd.DataFrame,
    base_truth: Dict[str, Set[str]],
    model: Any,
    feature_cols: List[str],
    output_path: Path,
) -> pd.DataFrame:
    """
    Evaluate robustness on 6 controlled perturbations:
    1. Unperturbed baseline
    2. Business name abbreviations (e.g. Mfg, Tech, Soln)
    3. Typographical errors (transposition/swap)
    4. Missing business addresses (empty string)
    5. Word order permutations
    6. Country variations (altered country field)
    """
    perturbation_scenarios = [
        "Unperturbed Baseline",
        "Name Abbreviations",
        "Typographical Errors",
        "Missing Addresses",
        "Word Order Inversion",
        "Country Variation",
    ]

    rows = []

    for scenario in perturbation_scenarios:
        # Create perturbed copies of S2 and S3
        pert_s2 = base_s2.copy()
        pert_s3 = base_s3.copy()

        random.seed(RANDOM_SEED)

        if scenario == "Name Abbreviations":
            pert_s2["business_name"] = pert_s2["business_name"].astype(str).apply(perturb_abbreviation)
            pert_s3["business_name"] = pert_s3["business_name"].astype(str).apply(perturb_abbreviation)
        elif scenario == "Typographical Errors":
            pert_s2["business_name"] = pert_s2["business_name"].astype(str).apply(perturb_string_typo)
            pert_s3["business_name"] = pert_s3["business_name"].astype(str).apply(perturb_string_typo)
        elif scenario == "Missing Addresses":
            # 50% missing addresses
            pert_s2["business_address"] = pert_s2["business_address"].astype(str).apply(
                lambda x: "" if random.random() < 0.5 else x
            )
            pert_s3["business_address"] = pert_s3["business_address"].astype(str).apply(
                lambda x: "" if random.random() < 0.5 else x
            )
        elif scenario == "Word Order Inversion":
            pert_s2["business_name"] = pert_s2["business_name"].astype(str).apply(perturb_word_order)
            pert_s3["business_name"] = pert_s3["business_name"].astype(str).apply(perturb_word_order)
        elif scenario == "Country Variation":
            pert_s2["country"] = pert_s2["country"].astype(str).apply(
                lambda x: "Global" if random.random() < 0.3 else x
            )
            pert_s3["country"] = pert_s3["country"].astype(str).apply(
                lambda x: "Global" if random.random() < 0.3 else x
            )

        # Build candidate predictions and evaluate both Raw LightGBM and Optimized Hybrid
        cand_map, cand_features = build_candidate_predictions(
            base_s1, pert_s2, pert_s3, model, feature_cols
        )
        recip_map = build_reciprocal_map(base_s1, pert_s2, pert_s3)
        s1_ids = base_s1["entity_id"].astype(str).tolist()

        # 1. Existing Hybrid (sim=65.0)
        acc_exist, _ = decide_matches(
            cand_features, recip_map, probability_threshold=0.20, margin_threshold=0.12, similarity_threshold=65.0, source1_ids=s1_ids
        )
        preds_exist = {}
        for _, r in acc_exist.iterrows():
            sid = str(r["source1_entity_id"])
            m_s = str(r["matched_entity_ids"]).strip()
            preds_exist[sid] = set(x.strip() for x in m_s.split(",") if x.strip()) if m_s and m_s != "nan" else set()
        m_exist = compute_global_metrics(base_truth, preds_exist)

        # 2. Optimized Hybrid (sim=15.0)
        acc_opt, _ = decide_matches(
            cand_features, recip_map, probability_threshold=0.20, margin_threshold=0.12, similarity_threshold=15.0, source1_ids=s1_ids
        )
        preds_opt = {}
        for _, r in acc_opt.iterrows():
            sid = str(r["source1_entity_id"])
            m_s = str(r["matched_entity_ids"]).strip()
            preds_opt[sid] = set(x.strip() for x in m_s.split(",") if x.strip()) if m_s and m_s != "nan" else set()
        m_opt = compute_global_metrics(base_truth, preds_opt)

        rows.append({
            "Perturbation Scenario": scenario,
            "Existing Hybrid Precision": round(m_exist["precision"], 4),
            "Existing Hybrid Recall": round(m_exist["recall"], 4),
            "Existing Hybrid F0.5": round(m_exist["f05"], 4),
            "Optimized Hybrid Precision": round(m_opt["precision"], 4),
            "Optimized Hybrid Recall": round(m_opt["recall"], 4),
            "Optimized Hybrid F0.5": round(m_opt["f05"], 4),
        })

    rob_df = pd.DataFrame(rows)
    rob_df.to_csv(output_path, index=False)
    return rob_df


# =============================================================================
# Main Orchestration
# =============================================================================
def main():
    print("=" * 70)
    print("ENTITYLENS AI — PROMPT 8 EXPERIMENTS & ERROR ANALYSIS")
    print("=" * 70)

    output_dir = PROJECT_ROOT / "output"
    output_dir.mkdir(exist_ok=True)

    # Load data
    train_dir = PROJECT_ROOT / "dataset" / "train"
    test_dir = PROJECT_ROOT / "dataset" / "test"

    train_s1 = pd.read_csv(train_dir / "train_source1.tsv", sep="\t")
    train_s2 = pd.read_csv(train_dir / "train_source2.tsv", sep="\t")
    train_s3 = pd.read_csv(train_dir / "train_source3.tsv", sep="\t")
    train_truth = load_ground_truth(train_dir / "train_ground_truth.tsv")

    test_s1 = pd.read_csv(test_dir / "test_source1.tsv", sep="\t")
    test_s2 = pd.read_csv(test_dir / "test_source2.tsv", sep="\t")
    test_s3 = pd.read_csv(test_dir / "test_source3.tsv", sep="\t")
    test_truth = load_ground_truth(test_dir / "test_ground_truth.tsv")

    print(f"Loaded train ({len(train_s1)} entities) and test ({len(test_s1)} entities)")

    # Entity-level split on train
    train_ids, val_ids = split_source1_entities(train_s1, train_truth, validation_fraction=0.2, random_state=RANDOM_SEED)
    val_s1 = train_s1[train_s1["entity_id"].astype(str).isin(val_ids)].reset_index(drop=True)
    val_truth = {eid: train_truth.get(eid, set()) for eid in val_ids}
    val_s1_ids = val_s1["entity_id"].astype(str).tolist()

    # Generate candidate pairs and base features
    print("\n[Step 1/4] Generating pairs and features...")
    train_pairs = generate_candidate_pairs(train_s1, train_s2, train_s3)
    train_features_base = generate_features_for_candidates(train_pairs, train_s1, train_s2, train_s3)
    train_df_base = build_training_frame(train_features_base, train_truth)

    test_pairs = generate_candidate_pairs(test_s1, test_s2, test_s3)
    test_features_base = generate_features_for_candidates(test_pairs, test_s1, test_s2, test_s3)

    train_fold_base = train_df_base[train_df_base["source1_entity_id"].isin(train_ids)].reset_index(drop=True)
    val_features_base = train_features_base[train_features_base["source1_entity_id"].isin(val_ids)].reset_index(drop=True)

    # Model on train fold
    lgb_base = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, random_state=RANDOM_SEED, verbose=-1)
    lgb_base.fit(train_fold_base[FEATURE_COLUMNS], train_fold_base["label"])

    val_features_base["probability"] = lgb_base.predict_proba(val_features_base[FEATURE_COLUMNS])[:, 1]
    test_features_base["probability"] = lgb_base.predict_proba(test_features_base[FEATURE_COLUMNS])[:, 1]

    val_recip = build_reciprocal_map(val_s1, train_s2, train_s3)
    test_recip = build_reciprocal_map(test_s1, test_s2, test_s3)

    test_cand_lookup = {
        str(row["source1_entity_id"]): {
            c.strip() for c in str(row["candidate_entity_ids"]).split(",") if c.strip() and str(row["candidate_entity_ids"]) != "nan"
        }
        for _, row in test_pairs.iterrows()
    }

    # 1. Error Analysis on Test Set
    print("\n[Step 2/4] Running False Negative Error Analysis on Hybrid model...")
    err_path = output_dir / "hybrid_error_analysis.csv"
    err_df, ind_counts, pri_counts = run_hybrid_error_analysis(
        test_features_base, test_recip, test_truth, test_cand_lookup, err_path
    )
    print(f"Saved {len(err_df)} false-negative error records to {err_path}")
    print("Primary Rejection Breakdown:")
    for k, v in pri_counts.items():
        if v > 0:
            print(f"  {k}: {v}")

    # 2. Decision Rule Ablation Study on Validation Set
    print("\n[Step 3/4] Running Decision Rule Ablation Study on Validation Fold...")
    abl_path = output_dir / "ablation_results.csv"
    abl_df = run_ablation_study(val_features_base, val_recip, val_s1_ids, val_truth, abl_path)
    disp_abl = abl_df[["Configuration", "precision", "recall", "f05", "macro_f05", "false_positives"]].copy()
    disp_abl.columns = ["Configuration", "Precision", "Recall", "F0.5", "Macro F0.5", "False Positives"]
    print(disp_abl.to_string(index=False))

    # 3. Expanded Feature Engineering
    print("\n[Step 4/4] Evaluating Expanded Features & Robustness...")
    train_features_exp = generate_expanded_features(train_pairs, train_s1, train_s2, train_s3)
    train_df_exp = build_expanded_training_frame(train_features_exp, train_truth)
    train_fold_exp = train_df_exp[train_df_exp["source1_entity_id"].isin(train_ids)].reset_index(drop=True)
    val_features_exp = train_features_exp[train_features_exp["source1_entity_id"].isin(val_ids)].reset_index(drop=True)

    test_features_exp = generate_expanded_features(test_pairs, test_s1, test_s2, test_s3)

    feat_path = output_dir / "feature_experiment_results.csv"
    feat_df = run_feature_experiments(
        train_fold_base,
        train_fold_exp,
        val_features_base,
        val_features_exp,
        test_features_base,
        test_features_exp,
        val_truth,
        test_truth,
        val_s1,
        test_s1,
        train_s2,
        train_s3,
        test_s2,
        test_s3,
        feat_path,
    )
    print("\nFeature Experiment Results:")
    disp_feat = feat_df[["Experiment", "precision", "recall", "f05", "macro_f05"]].copy()
    disp_feat.columns = ["Experiment", "Precision", "Recall", "F0.5", "Macro F0.5"]
    print(disp_feat.to_string(index=False))

    # Robustness on Held-Out Test Set
    rob_path = output_dir / "robustness_results.csv"
    rob_df = evaluate_robustness_perturbations(
        test_s1, test_s2, test_s3, test_truth, lgb_base, FEATURE_COLUMNS, rob_path
    )
    print("\nRobustness Results across Perturbations:")
    print(rob_df.to_string(index=False))

    print("\nAll experiment artifacts successfully saved to output/")


if __name__ == "__main__":
    main()
