from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import pandas as pd

from candidate_generation import generate_candidate_pairs
from evaluate import compute_global_metrics, load_ground_truth
from feature_engineering import generate_features_for_candidates
from matching_engine import (
    MARGIN_THRESHOLD,
    PROBABILITY_THRESHOLD,
    SIMILARITY_THRESHOLD,
    build_candidate_predictions,
    build_reciprocal_map,
    decide_matches,
    load_model,
    validate_matches,
)


@dataclass
class ResolutionResult:
    """Structured container returned by the inference pipeline."""
    matching_results: pd.DataFrame
    candidate_pairs: pd.DataFrame
    match_explanations: pd.DataFrame
    candidate_features: Optional[pd.DataFrame] = None
    metrics: Optional[Dict[str, Any]] = None
    processing_info: Dict[str, Any] = field(default_factory=dict)


def run_entity_resolution(
    source1_df: pd.DataFrame,
    source2_df: pd.DataFrame,
    source3_df: pd.DataFrame,
    model_path: Optional[Union[str, Path]] = None,
    ground_truth: Optional[Union[pd.DataFrame, Dict[str, set], str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    probability_threshold: float = PROBABILITY_THRESHOLD,
    margin_threshold: float = MARGIN_THRESHOLD,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    validate_output: bool = True,
    save_outputs: bool = False,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> ResolutionResult:
    """
    Reusable, production-style inference pipeline for EntityLens AI.

    Executes:
      1. Candidate generation (TF-IDF character n-gram blocking)
      2. Feature engineering (pairwise RapidFuzz string & token comparisons)
      3. Model inference using an already trained & serialized model (LightGBM)
      4. Decision rules (probability threshold, margin check, similarity check, reciprocal check)
      5. Output validation and optional persistence & evaluation metrics calculation.

    Does NOT retrain the model.
    """
    # Stage 1: Validating input datasets
    if progress_callback:
        progress_callback(1, "Validating input datasets")

    if source1_df is None or source1_df.empty:
        raise ValueError("source1_df must be provided and non-empty.")
    if source2_df is None or source2_df.empty:
        raise ValueError("source2_df must be provided and non-empty.")
    if source3_df is None or source3_df.empty:
        raise ValueError("source3_df must be provided and non-empty.")

    # 1. Resolve model path
    if model_path is None:
        default_model = Path(__file__).resolve().parents[1] / "output" / "entity_resolution_model.pkl"
        if not default_model.is_file():
            raise FileNotFoundError(
                f"Model file not found at default location '{default_model}'. "
                "Train the model first via `run_training_pipeline()` or supply an explicit `model_path`."
            )
        model_path = default_model
    else:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Specified model file does not exist: '{model_path}'")

    model, feature_columns = load_model(model_path)

    # Stage 2: Generating candidate pairs
    if progress_callback:
        progress_callback(2, "Generating candidate pairs")
    candidate_pairs = generate_candidate_pairs(source1_df, source2_df, source3_df)

    # Stage 3: Extracting similarity features
    if progress_callback:
        progress_callback(3, "Extracting similarity features")
    feature_df = generate_features_for_candidates(candidate_pairs, source1_df, source2_df, source3_df)

    # Stage 4: Running LightGBM inference
    if progress_callback:
        progress_callback(4, "Running LightGBM inference")
    candidate_map, candidate_probabilities_df = build_candidate_predictions(
        source1_df,
        source2_df,
        source3_df,
        model,
        feature_columns,
    )

    # Stage 5: Applying matching decisions
    if progress_callback:
        progress_callback(5, "Applying matching decisions")
    reciprocal_map = build_reciprocal_map(source1_df, source2_df, source3_df)
    final_matches, explanations = decide_matches(
        candidate_probabilities_df,
        reciprocal_map,
        probability_threshold=probability_threshold,
        margin_threshold=margin_threshold,
        similarity_threshold=similarity_threshold,
        source1_ids=source1_df["entity_id"].astype(str).tolist(),
    )

    # 6. Integrity validation
    if validate_output:
        valid_targets = set(source2_df["entity_id"].astype(str)).union(set(source3_df["entity_id"].astype(str)))
        validate_matches(final_matches, candidate_map, source1_df["entity_id"].tolist(), valid_target_ids=valid_targets)

    # 7. Optional evaluation if ground truth is supplied
    metrics = None
    if ground_truth is not None:
        if isinstance(ground_truth, (str, Path)):
            truth_dict = load_ground_truth(ground_truth)
        elif isinstance(ground_truth, pd.DataFrame):
            truth_dict = {}
            for _, row in ground_truth.iterrows():
                sid = str(row["source1_entity_id"])
                m_str = str(row["matched_entity_ids"]).strip()
                if m_str in {"", "nan"}:
                    truth_dict[sid] = set()
                else:
                    truth_dict[sid] = {x.strip() for x in m_str.split(",") if x.strip()}
        elif isinstance(ground_truth, dict):
            truth_dict = ground_truth
        else:
            raise TypeError(f"Unsupported ground_truth format: {type(ground_truth)}")

        predicted = {
            str(row["source1_entity_id"]): {
                item.strip()
                for item in str(row["matched_entity_ids"]).split(",")
                if item.strip() and str(row["matched_entity_ids"]) != "nan"
            }
            for _, row in final_matches.iterrows()
        }
        metrics = compute_global_metrics(truth_dict, predicted)

        actual_match_count = sum(len(ids) for ids in truth_dict.values())
        candidate_lookup = {
            str(row["source1_entity_id"]): {
                candidate_id.strip()
                for candidate_id in str(row["candidate_entity_ids"]).split(",")
                if candidate_id.strip() and str(row["candidate_entity_ids"]) != "nan"
            }
            for _, row in candidate_pairs.iterrows()
        }
        candidate_match_count = sum(
            len(candidate_lookup.get(source1_id, set()) & actual_ids)
            for source1_id, actual_ids in truth_dict.items()
        )
        metrics["candidate_recall"] = (
            candidate_match_count / actual_match_count
            if actual_match_count
            else 0.0
        )
        metrics.update({
            "probability_threshold": probability_threshold,
            "margin_threshold": margin_threshold,
            "similarity_threshold": similarity_threshold,
        })

    # 8. Optional output saving
    if save_outputs:
        if output_dir is None:
            output_dir = Path(__file__).resolve().parents[1] / "output"
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        candidate_pairs.to_csv(output_dir / "candidate_pairs.tsv", sep="\t", index=False)
        feature_df.to_csv(output_dir / "candidate_features.tsv", sep="\t", index=False)
        final_matches.to_csv(output_dir / "matching_results.tsv", sep="\t", index=False)
        explanations.to_csv(output_dir / "match_explanations.tsv", sep="\t", index=False)

        if metrics is not None:
            pd.DataFrame([metrics]).to_csv(output_dir / "test_metrics.tsv", sep="\t", index=False)

    processing_info = {
        "source1_records": len(source1_df),
        "source2_records": len(source2_df),
        "source3_records": len(source3_df),
        "candidate_pairs_count": len(feature_df),
        "matches_found": int(final_matches["matched_entity_ids"].astype(str).str.contains(r"[^\s,]", regex=True).sum()),
        "model_path": str(model_path),
        "probability_threshold": probability_threshold,
        "margin_threshold": margin_threshold,
        "similarity_threshold": similarity_threshold,
    }

    # Stage 6: Preparing results
    if progress_callback:
        progress_callback(6, "Preparing results")

    return ResolutionResult(
        matching_results=final_matches,
        candidate_pairs=candidate_pairs,
        match_explanations=explanations,
        candidate_features=candidate_probabilities_df if candidate_probabilities_df is not None else feature_df,
        metrics=metrics,
        processing_info=processing_info,
    )
