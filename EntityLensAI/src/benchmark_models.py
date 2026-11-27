import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

from candidate_generation import generate_candidate_pairs
from evaluate import compute_global_metrics, compute_precision_recall_f05, load_ground_truth
from feature_engineering import generate_features_for_candidates
from matching_engine import (
    MARGIN_THRESHOLD,
    PROBABILITY_THRESHOLD,
    SIMILARITY_THRESHOLD,
    build_reciprocal_map,
    decide_matches,
)
from run_pipeline import split_source1_entities
from train_model import FEATURE_COLUMNS, build_training_frame, train_model

RANDOM_SEED = 42


def compute_comprehensive_metrics(
    ground_truth: Dict[str, Set[str]],
    predictions: Dict[str, Set[str]],
    candidate_lookup: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, Any]:
    """Compute global pair-level metrics, candidate recall, and per-Source1 macro F0.5."""
    global_metrics = compute_global_metrics(ground_truth, predictions)

    # Candidate recall
    candidate_recall = 0.0
    actual_match_count = sum(len(ids) for ids in ground_truth.values())
    if candidate_lookup and actual_match_count > 0:
        candidate_match_count = sum(
            len(candidate_lookup.get(s1_id, set()) & actual_ids)
            for s1_id, actual_ids in ground_truth.items()
        )
        candidate_recall = candidate_match_count / actual_match_count

    # Per-Source1 Macro F0.5
    macro_f05_scores = []
    for s1_id in ground_truth:
        actual = ground_truth.get(s1_id, set())
        pred = predictions.get(s1_id, set())
        if not actual and not pred:
            macro_f05_scores.append(1.0)
        elif not actual and pred:
            macro_f05_scores.append(0.0)
        elif actual and not pred:
            macro_f05_scores.append(0.0)
        else:
            _, _, f05_val = compute_precision_recall_f05(pred, actual)
            macro_f05_scores.append(f05_val)

    macro_f05 = float(np.mean(macro_f05_scores)) if macro_f05_scores else 0.0

    return {
        "true_positives": int(global_metrics["true_positives"]),
        "false_positives": int(global_metrics["false_positives"]),
        "false_negatives": int(global_metrics["false_negatives"]),
        "precision": float(global_metrics["precision"]),
        "recall": float(global_metrics["recall"]),
        "f05": float(global_metrics["f05"]),
        "macro_f05": round(macro_f05, 4),
        "candidate_recall": round(candidate_recall, 4),
    }


def predict_rapidfuzz_rules(
    features_df: pd.DataFrame,
    source1_ids: List[str],
    threshold: float,
) -> Dict[str, Set[str]]:
    """Predict matches using rule-based RapidFuzz similarity score."""
    # Composite similarity: 70% name token similarity + 30% address token similarity
    # with country agreement multiplier
    df = features_df.copy()
    country_mult = np.where(df["country_match"] == 1, 1.0, 0.8)
    composite_score = (
        0.7 * df["name_token_set_ratio"] + 0.3 * df["address_token_set_ratio"]
    ) * country_mult
    df["score"] = composite_score

    predictions: Dict[str, Set[str]] = {s1_id: set() for s1_id in source1_ids}
    grouped = df.groupby("source1_entity_id")

    for s1_id in source1_ids:
        if s1_id not in grouped.groups:
            continue
        group = grouped.get_group(s1_id)
        # Separate by target source tag
        for source_tag in ("S2", "S3"):
            if "target_source" in group.columns:
                sub = group[group["target_source"].astype(str) == source_tag]
            else:
                sub = group[group["candidate_entity_id"].astype(str).str.startswith(f"{source_tag}_")]

            if sub.empty:
                continue
            best_cand = sub.sort_values("score", ascending=False).iloc[0]
            if float(best_cand["score"]) >= threshold:
                predictions[s1_id].add(str(best_cand["candidate_entity_id"]))

    return predictions


def predict_raw_probabilities(
    features_df: pd.DataFrame,
    source1_ids: List[str],
    threshold: float,
) -> Dict[str, Set[str]]:
    """Predict matches using raw model probability without additional margin/reciprocal filtering."""
    predictions: Dict[str, Set[str]] = {s1_id: set() for s1_id in source1_ids}
    if "probability" not in features_df.columns:
        return predictions

    grouped = features_df.groupby("source1_entity_id")

    for s1_id in source1_ids:
        if s1_id not in grouped.groups:
            continue
        group = grouped.get_group(s1_id)
        for source_tag in ("S2", "S3"):
            if "target_source" in group.columns:
                sub = group[group["target_source"].astype(str) == source_tag]
            else:
                sub = group[group["candidate_entity_id"].astype(str).str.startswith(f"{source_tag}_")]

            if sub.empty:
                continue
            best_cand = sub.sort_values("probability", ascending=False).iloc[0]
            if float(best_cand["probability"]) >= threshold:
                predictions[s1_id].add(str(best_cand["candidate_entity_id"]))

    return predictions


def predict_hybrid_decision_rules(
    features_df: pd.DataFrame,
    source1_df: pd.DataFrame,
    source2_df: pd.DataFrame,
    source3_df: pd.DataFrame,
    prob_threshold: float,
    margin_threshold: float = MARGIN_THRESHOLD,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
) -> Dict[str, Set[str]]:
    """Predict matches using the full EntityLens hybrid decision rule framework."""
    reciprocal_map = build_reciprocal_map(source1_df, source2_df, source3_df)
    s1_ids = source1_df["entity_id"].astype(str).tolist()

    accepted_df, _ = decide_matches(
        features_df,
        reciprocal_map,
        probability_threshold=prob_threshold,
        margin_threshold=margin_threshold,
        similarity_threshold=similarity_threshold,
        source1_ids=s1_ids,
    )

    predictions: Dict[str, Set[str]] = {}
    for _, row in accepted_df.iterrows():
        sid = str(row["source1_entity_id"])
        raw = str(row["matched_entity_ids"]).strip()
        if raw and raw != "nan":
            predictions[sid] = set(x.strip() for x in raw.split(",") if x.strip())
        else:
            predictions[sid] = set()

    return predictions


def run_benchmark(root_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Run reproducible benchmarking across all 4 models:
    1. RapidFuzz rule-based
    2. Logistic Regression
    3. LightGBM (Raw Probability)
    4. EntityLens Hybrid (LightGBM + Decision Rules)
    """
    if root_dir is None:
        root_dir = Path(__file__).resolve().parents[1]

    output_dir = root_dir / "output"
    output_dir.mkdir(exist_ok=True)

    print("=" * 70)
    print("ENTITYLENS AI — REPRODUCIBLE ML MODEL BENCHMARKING")
    print(f"Project root: {root_dir}")
    print(f"Random seed: {RANDOM_SEED}")
    print("=" * 70)

    # 1. Load Datasets
    train_dir = root_dir / "dataset" / "train"
    test_dir = root_dir / "dataset" / "test"

    train_s1 = pd.read_csv(train_dir / "train_source1.tsv", sep="\t")
    train_s2 = pd.read_csv(train_dir / "train_source2.tsv", sep="\t")
    train_s3 = pd.read_csv(train_dir / "train_source3.tsv", sep="\t")
    train_truth = load_ground_truth(train_dir / "train_ground_truth.tsv")

    test_s1 = pd.read_csv(test_dir / "test_source1.tsv", sep="\t")
    test_s2 = pd.read_csv(test_dir / "test_source2.tsv", sep="\t")
    test_s3 = pd.read_csv(test_dir / "test_source3.tsv", sep="\t")
    test_truth = load_ground_truth(test_dir / "test_ground_truth.tsv")

    print(f"\n[1/5] Datasets Loaded:")
    print(f"  Training: Reference S1={len(train_s1):,}, Target S2={len(train_s2):,}, Target S3={len(train_s3):,}")
    print(f"  Test:     Reference S1={len(test_s1):,}, Target S2={len(test_s2):,}, Target S3={len(test_s3):,}")

    # 2. Candidate Generation & Feature Extraction
    print("\n[2/5] Generating candidate pairs and extracting pairwise features...")
    # Training pairs
    train_pairs = generate_candidate_pairs(train_s1, train_s2, train_s3)
    train_features = generate_features_for_candidates(train_pairs, train_s1, train_s2, train_s3)
    train_df = build_training_frame(train_features, train_truth)

    # Test pairs
    test_pairs = generate_candidate_pairs(test_s1, test_s2, test_s3)
    test_features = generate_features_for_candidates(test_pairs, test_s1, test_s2, test_s3)

    # Candidate lookups for recall calculation
    test_candidate_lookup = {
        str(row["source1_entity_id"]): {
            c.strip() for c in str(row["candidate_entity_ids"]).split(",") if c.strip() and str(row["candidate_entity_ids"]) != "nan"
        }
        for _, row in test_pairs.iterrows()
    }

    # Entity-level split on training set (1600 train / 400 validation)
    train_ids, val_ids = split_source1_entities(train_s1, train_truth, validation_fraction=0.2, random_state=RANDOM_SEED)
    train_fold = train_df[train_df["source1_entity_id"].isin(train_ids)].reset_index(drop=True)
    val_s1 = train_s1[train_s1["entity_id"].astype(str).isin(val_ids)].reset_index(drop=True)
    val_truth = {eid: train_truth.get(eid, set()) for eid in val_ids}
    val_features = train_features[train_features["source1_entity_id"].isin(val_ids)].reset_index(drop=True)
    val_s1_ids = val_s1["entity_id"].astype(str).tolist()
    test_s1_ids = test_s1["entity_id"].astype(str).tolist()

    X_train = train_fold[FEATURE_COLUMNS]
    y_train = train_fold["label"]

    print(f"  Training fold: {len(train_ids)} entities ({len(train_fold):,} pairs)")
    print(f"  Validation fold: {len(val_ids)} entities ({len(val_features):,} pairs)")
    print(f"  Test set: {len(test_s1)} entities ({len(test_features):,} pairs)")

    benchmark_rows = []

    # -------------------------------------------------------------------------
    # MODEL 1: RapidFuzz Rule-Based
    # -------------------------------------------------------------------------
    print("\n[3/5] Evaluating Model 1: RapidFuzz Rule-Based...")
    # Tune similarity threshold on validation fold only
    best_sim_thresh = 65.0
    best_sim_f05 = -1.0
    for sim_cand in range(50, 95, 5):
        val_preds = predict_rapidfuzz_rules(val_features, val_s1_ids, threshold=float(sim_cand))
        val_m = compute_global_metrics(val_truth, val_preds)
        if val_m["f05"] > best_sim_f05:
            best_sim_f05 = val_m["f05"]
            best_sim_thresh = float(sim_cand)

    # Test evaluation
    t0 = time.perf_counter()
    rf_test_preds = predict_rapidfuzz_rules(test_features, test_s1_ids, threshold=best_sim_thresh)
    rf_time = time.perf_counter() - t0

    rf_metrics = compute_comprehensive_metrics(test_truth, rf_test_preds, test_candidate_lookup)
    benchmark_rows.append({
        "Model": "RapidFuzz Rule-Based",
        "Threshold Config": f"similarity_threshold={best_sim_thresh:.1f}",
        "Inference Time (s)": round(rf_time, 4),
        **rf_metrics,
    })
    print(f"  Tuned threshold on validation: {best_sim_thresh:.1f} (Val F0.5: {best_sim_f05:.4f})")
    print(f"  Test: Precision={rf_metrics['precision']:.4f}, Recall={rf_metrics['recall']:.4f}, F0.5={rf_metrics['f05']:.4f}, Macro F0.5={rf_metrics['macro_f05']:.4f}")

    # -------------------------------------------------------------------------
    # MODEL 2: Logistic Regression
    # -------------------------------------------------------------------------
    print("\n[4/5] Evaluating Model 2: Logistic Regression...")
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000)),
    ])
    lr_pipeline.fit(X_train, y_train)

    # Predict validation probabilities
    val_features_lr = val_features.copy()
    val_features_lr["probability"] = lr_pipeline.predict_proba(val_features_lr[FEATURE_COLUMNS])[:, 1]

    # Tune probability threshold on validation fold only
    best_lr_thresh = 0.50
    best_lr_f05 = -1.0
    for p_step in range(10, 95, 5):
        p_val = round(p_step / 100.0, 2)
        val_preds = predict_raw_probabilities(val_features_lr, val_s1_ids, threshold=p_val)
        val_m = compute_global_metrics(val_truth, val_preds)
        if val_m["f05"] > best_lr_f05:
            best_lr_f05 = val_m["f05"]
            best_lr_thresh = p_val

    # Test evaluation
    t0 = time.perf_counter()
    test_features_lr = test_features.copy()
    test_features_lr["probability"] = lr_pipeline.predict_proba(test_features_lr[FEATURE_COLUMNS])[:, 1]
    lr_test_preds = predict_raw_probabilities(test_features_lr, test_s1_ids, threshold=best_lr_thresh)
    lr_time = time.perf_counter() - t0

    lr_metrics = compute_comprehensive_metrics(test_truth, lr_test_preds, test_candidate_lookup)
    benchmark_rows.append({
        "Model": "Logistic Regression",
        "Threshold Config": f"prob_threshold={best_lr_thresh:.2f}",
        "Inference Time (s)": round(lr_time, 4),
        **lr_metrics,
    })
    print(f"  Tuned threshold on validation: {best_lr_thresh:.2f} (Val F0.5: {best_lr_f05:.4f})")
    print(f"  Test: Precision={lr_metrics['precision']:.4f}, Recall={lr_metrics['recall']:.4f}, F0.5={lr_metrics['f05']:.4f}, Macro F0.5={lr_metrics['macro_f05']:.4f}")

    # -------------------------------------------------------------------------
    # MODEL 3: LightGBM (Raw Probability Only)
    # -------------------------------------------------------------------------
    print("\n[5/5] Evaluating Model 3: LightGBM (Raw Probability)...")
    lgbm_model = LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    lgbm_model.fit(X_train, y_train)

    val_features_lgb = val_features.copy()
    val_features_lgb["probability"] = lgbm_model.predict_proba(val_features_lgb[FEATURE_COLUMNS])[:, 1]

    # Tune probability threshold on validation fold only
    best_lgb_raw_thresh = 0.50
    best_lgb_raw_f05 = -1.0
    for p_step in range(10, 95, 5):
        p_val = round(p_step / 100.0, 2)
        val_preds = predict_raw_probabilities(val_features_lgb, val_s1_ids, threshold=p_val)
        val_m = compute_global_metrics(val_truth, val_preds)
        if val_m["f05"] > best_lgb_raw_f05:
            best_lgb_raw_f05 = val_m["f05"]
            best_lgb_raw_thresh = p_val

    # Test evaluation
    t0 = time.perf_counter()
    test_features_lgb = test_features.copy()
    test_features_lgb["probability"] = lgbm_model.predict_proba(test_features_lgb[FEATURE_COLUMNS])[:, 1]
    lgb_raw_test_preds = predict_raw_probabilities(test_features_lgb, test_s1_ids, threshold=best_lgb_raw_thresh)
    lgb_raw_time = time.perf_counter() - t0

    lgb_raw_metrics = compute_comprehensive_metrics(test_truth, lgb_raw_test_preds, test_candidate_lookup)
    benchmark_rows.append({
        "Model": "LightGBM (Raw Prob)",
        "Threshold Config": f"prob_threshold={best_lgb_raw_thresh:.2f}",
        "Inference Time (s)": round(lgb_raw_time, 4),
        **lgb_raw_metrics,
    })
    print(f"  Tuned threshold on validation: {best_lgb_raw_thresh:.2f} (Val F0.5: {best_lgb_raw_f05:.4f})")
    print(f"  Test: Precision={lgb_raw_metrics['precision']:.4f}, Recall={lgb_raw_metrics['recall']:.4f}, F0.5={lgb_raw_metrics['f05']:.4f}, Macro F0.5={lgb_raw_metrics['macro_f05']:.4f}")

    # -------------------------------------------------------------------------
    # MODEL 4: EntityLens Hybrid (LightGBM + Decision Filtering)
    # -------------------------------------------------------------------------
    print("\nEvaluating Model 4: EntityLens Hybrid (LightGBM + Decision Rules)...")
    # Tune probability threshold on validation fold with margin, similarity, and reciprocal checks
    best_hybrid_thresh = 0.20
    best_hybrid_f05 = -1.0
    for p_step in range(10, 95, 5):
        p_val = round(p_step / 100.0, 2)
        val_preds = predict_hybrid_decision_rules(
            val_features_lgb,
            val_s1,
            train_s2,
            train_s3,
            prob_threshold=p_val,
            margin_threshold=MARGIN_THRESHOLD,
            similarity_threshold=SIMILARITY_THRESHOLD,
        )
        val_m = compute_global_metrics(val_truth, val_preds)
        if val_m["f05"] > best_hybrid_f05:
            best_hybrid_f05 = val_m["f05"]
            best_hybrid_thresh = p_val

    # Test evaluation
    t0 = time.perf_counter()
    hybrid_test_preds = predict_hybrid_decision_rules(
        test_features_lgb,
        test_s1,
        test_s2,
        test_s3,
        prob_threshold=best_hybrid_thresh,
        margin_threshold=MARGIN_THRESHOLD,
        similarity_threshold=SIMILARITY_THRESHOLD,
    )
    hybrid_time = time.perf_counter() - t0

    hybrid_metrics = compute_comprehensive_metrics(test_truth, hybrid_test_preds, test_candidate_lookup)
    benchmark_rows.append({
        "Model": "EntityLens Hybrid",
        "Threshold Config": f"prob={best_hybrid_thresh:.2f}, margin={MARGIN_THRESHOLD:.2f}, sim={SIMILARITY_THRESHOLD:.1f}, reciprocal=True",
        "Inference Time (s)": round(hybrid_time, 4),
        **hybrid_metrics,
    })
    print(f"  Tuned threshold on validation: {best_hybrid_thresh:.2f} (Val F0.5: {best_hybrid_f05:.4f})")
    print(f"  Test: Precision={hybrid_metrics['precision']:.4f}, Recall={hybrid_metrics['recall']:.4f}, F0.5={hybrid_metrics['f05']:.4f}, Macro F0.5={hybrid_metrics['macro_f05']:.4f}")

    # Build DataFrame
    results_df = pd.DataFrame(benchmark_rows)

    # Save artifacts
    csv_path = output_dir / "benchmark_results.csv"
    results_df.to_csv(csv_path, index=False)

    summary_payload = {
        "benchmark_date": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "evaluated_test_entities": len(test_s1),
        "evaluated_candidate_pairs": len(test_features),
        "feature_set": FEATURE_COLUMNS,
        "results": benchmark_rows,
        "best_model_by_f05": str(results_df.sort_values("f05", ascending=False).iloc[0]["Model"]),
    }

    json_path = output_dir / "benchmark_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 70)
    print("FINAL BENCHMARK COMPARISON TABLE (HELD-OUT TEST SPLIT)")
    print("=" * 70)
    display_df = results_df[["Model", "precision", "recall", "f05", "macro_f05", "candidate_recall", "Inference Time (s)"]].copy()
    display_df.columns = ["Model", "Precision", "Recall", "F0.5", "Macro F0.5", "Candidate Recall", "Time (s)"]
    print(display_df.to_string(index=False))
    print(f"\nSaved benchmark CSV: {csv_path}")
    print(f"Saved benchmark JSON: {json_path}")

    return results_df, summary_payload


if __name__ == "__main__":
    run_benchmark()
