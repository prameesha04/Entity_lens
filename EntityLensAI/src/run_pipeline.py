from pathlib import Path
from math import ceil

import pandas as pd
from sklearn.model_selection import train_test_split

from candidate_generation import generate_candidate_pairs
from evaluate import compute_global_metrics, evaluate_thresholds, load_ground_truth
from feature_engineering import generate_features_for_candidates
from matching_engine import (
    build_candidate_predictions,
    build_reciprocal_map,
    decide_matches,
    load_model,
    validate_matches,
)
from predict import run_entity_resolution
from train_model import FEATURE_COLUMNS, build_training_frame, load_ground_truth, train_model


def split_source1_entities(source1, ground_truth, validation_fraction=0.2, random_state=42):
    """Split reference entities before fitting so pairs for one entity cannot cross folds."""
    source1_ids = source1["entity_id"].astype(str).tolist()
    match_counts = [min(len(ground_truth.get(entity_id, set())), 2) for entity_id in source1_ids]
    counts = pd.Series(match_counts).value_counts()
    validation_size = ceil(len(source1_ids) * validation_fraction)
    training_size = len(source1_ids) - validation_size
    can_stratify = (
        not counts.empty
        and counts.min() >= 2
        and validation_size >= len(counts)
        and training_size >= len(counts)
    )
    stratify = match_counts if can_stratify else None

    train_ids, validation_ids = train_test_split(
        source1_ids,
        test_size=validation_fraction,
        random_state=random_state,
        stratify=stratify,
    )
    return set(train_ids), set(validation_ids)


def run_training_pipeline(root_dir):
    output_dir = root_dir / "output"
    output_dir.mkdir(exist_ok=True)

    train_dir = root_dir / "dataset" / "train"
    source1 = pd.read_csv(train_dir / "train_source1.tsv", sep="\t")
    source2 = pd.read_csv(train_dir / "train_source2.tsv", sep="\t")
    source3 = pd.read_csv(train_dir / "train_source3.tsv", sep="\t")
    ground_truth = load_ground_truth(train_dir / "train_ground_truth.tsv")

    print("\nPHASE 1: CANDIDATE GENERATION")
    candidate_pairs = generate_candidate_pairs(source1, source2, source3)
    candidate_pairs.to_csv(output_dir / "candidate_pairs.tsv", sep="\t", index=False)

    print("\nPHASE 2: FEATURE ENGINEERING")
    feature_df = generate_features_for_candidates(candidate_pairs, source1, source2, source3)
    feature_df.to_csv(output_dir / "candidate_features.tsv", sep="\t", index=False)

    print("\nPHASE 3: ENTITY-LEVEL VALIDATION SPLIT")
    training_df = build_training_frame(feature_df, ground_truth)
    train_ids, validation_ids = split_source1_entities(source1, ground_truth)
    training_fold = training_df[training_df["source1_entity_id"].isin(train_ids)]
    validation_source1 = source1[source1["entity_id"].astype(str).isin(validation_ids)]
    validation_truth = {entity_id: ground_truth.get(entity_id, set()) for entity_id in validation_ids}

    print("Training entities:", len(train_ids))
    print("Validation entities:", len(validation_ids))

    print("\nPHASE 4: MODEL TRAINING")
    validation_model = train_model(training_fold, output_dir, save_model=False)

    print("\nPHASE 5: HELD-OUT THRESHOLD SELECTION")
    threshold_result = evaluate_thresholds(
        validation_source1,
        source2,
        source3,
        validation_model,
        FEATURE_COLUMNS,
        validation_truth,
        output_dir=output_dir,
    )

    print("\nPHASE 6: FINAL MODEL FIT")
    model = train_model(training_df, output_dir)
    return threshold_result, model



def run_final_matching_pipeline(root_dir, threshold_result):
    output_dir = root_dir / "output"
    test_dir = root_dir / "dataset" / "test"

    source1 = pd.read_csv(test_dir / "test_source1.tsv", sep="\t")
    source2 = pd.read_csv(test_dir / "test_source2.tsv", sep="\t")
    source3 = pd.read_csv(test_dir / "test_source3.tsv", sep="\t")
    test_truth_path = test_dir / "test_ground_truth.tsv"

    print("\nPHASE 7: FINAL MATCHING")
    resolution_result = run_entity_resolution(
        source1_df=source1,
        source2_df=source2,
        source3_df=source3,
        model_path=output_dir / "entity_resolution_model.pkl",
        ground_truth=test_truth_path if test_truth_path.is_file() else None,
        output_dir=output_dir,
        probability_threshold=float(threshold_result["probability_threshold"]),
        margin_threshold=float(threshold_result["margin_threshold"]),
        similarity_threshold=float(threshold_result["similarity_threshold"]),
        validate_output=True,
        save_outputs=True,
    )

    final_matches = resolution_result.matching_results
    explanations = resolution_result.match_explanations
    test_metrics = resolution_result.metrics

    print("\nFinal matching complete.")
    print("Candidate pairs saved:", output_dir / "candidate_pairs.tsv")
    print("Matching results saved:", output_dir / "matching_results.tsv")
    print("Match explanations saved:", output_dir / "match_explanations.tsv")
    print("Final synthetic test metrics:", test_metrics)

    return final_matches, explanations



def main():
    root_dir = Path(__file__).resolve().parents[1]
    print("\nENTITYLENS AI - PIPELINE RUNNER")
    print("Project root:", root_dir)

    threshold_result, _ = run_training_pipeline(root_dir)
    run_final_matching_pipeline(root_dir, threshold_result)

    print("\nPIPELINE SUMMARY")
    print("Selected threshold:", threshold_result.to_dict())


if __name__ == "__main__":
    main()
