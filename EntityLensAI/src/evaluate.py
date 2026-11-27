import pandas as pd

from matching_engine import (
    MARGIN_THRESHOLD,
    SIMILARITY_THRESHOLD,
    build_candidate_predictions,
    build_reciprocal_map,
    decide_matches,
)


def compute_precision_recall_f05(predicted_ids, actual_ids):
    predicted = set(predicted_ids)
    actual = set(actual_ids)

    true_positives = len(predicted & actual)
    false_positives = len(predicted - actual)
    false_negatives = len(actual - predicted)

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives > 0
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives > 0
        else 0.0
    )

    beta = 0.5
    f05 = (
        ((1 + beta ** 2) * precision * recall) / (beta ** 2 * precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return precision, recall, f05


def compute_global_metrics(ground_truth, predicted):
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for source1_id in set(ground_truth) | set(predicted):
        actual_ids = ground_truth.get(source1_id, set())
        predicted_ids = predicted.get(source1_id, set())
        true_positives += len(predicted_ids & actual_ids)
        false_positives += len(predicted_ids - actual_ids)
        false_negatives += len(actual_ids - predicted_ids)

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f05 = (
        1.25 * precision * recall / (0.25 * precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f05": f05,
    }


def load_ground_truth(path):
    truth = {}
    df = pd.read_csv(path, sep="\t")

    for _, row in df.iterrows():
        source1_id = str(row["source1_entity_id"])
        matched_text = str(row["matched_entity_ids"]).strip()

        if matched_text in {"", "nan"}:
            truth[source1_id] = set()
        else:
            truth[source1_id] = set(item.strip() for item in matched_text.split(",") if item.strip())

    return truth


def evaluate_thresholds(
    source1_df,
    source2_df,
    source3_df,
    model,
    feature_columns,
    ground_truth,
    output_dir=None,
):
    candidate_map, candidate_probabilities_df = build_candidate_predictions(
        source1_df,
        source2_df,
        source3_df,
        model,
        feature_columns,
    )

    reciprocal_map = build_reciprocal_map(source1_df, source2_df, source3_df)

    thresholds = [round(step / 20, 2) for step in range(2, 20)]
    candidate_lookup = {
        str(row["source1_entity_id"]): {
            candidate_id.strip()
            for candidate_id in str(row["candidate_entity_ids"]).split(",")
            if candidate_id.strip()
        }
        for _, row in candidate_map.iterrows()
    }
    actual_match_count = sum(len(ids) for ids in ground_truth.values())
    candidate_match_count = sum(
        len(candidate_lookup.get(source1_id, set()) & actual_ids)
        for source1_id, actual_ids in ground_truth.items()
    )
    candidate_recall = (
        candidate_match_count / actual_match_count
        if actual_match_count
        else 0.0
    )
    results = []

    for probability_threshold in thresholds:
        local_probability = probability_threshold
        local_margin = MARGIN_THRESHOLD
        local_similarity = SIMILARITY_THRESHOLD

        accepted_df, _ = decide_matches(
            candidate_probabilities_df,
            reciprocal_map,
            probability_threshold=local_probability,
            margin_threshold=local_margin,
            similarity_threshold=local_similarity,
            source1_ids=source1_df["entity_id"].astype(str).tolist(),
        )
        predicted = {}

        for _, row in accepted_df.iterrows():
            source1_id = str(row["source1_entity_id"])
            matched_text = str(row["matched_entity_ids"]).strip()
            if matched_text:
                predicted[source1_id] = set(item.strip() for item in matched_text.split(",") if item.strip())
            else:
                predicted[source1_id] = set()

        metrics = compute_global_metrics(ground_truth, predicted)

        results.append({
            "probability_threshold": local_probability,
            "margin_threshold": local_margin,
            "similarity_threshold": local_similarity,
            "candidate_recall": candidate_recall,
            **metrics,
        })

    result_df = pd.DataFrame(results)
    best = result_df.sort_values(
        ["f05", "precision", "probability_threshold"],
        ascending=[False, False, True],
    ).iloc[0]

    if output_dir is None:
        from pathlib import Path

        output_dir = Path(__file__).resolve().parents[1] / "output"
    output_dir.mkdir(exist_ok=True)
    result_df.to_csv(output_dir / "validation_metrics.tsv", sep="\t", index=False)

    print("\nTHRESHOLD EVALUATION (VALIDATION DATA)")
    print(result_df.to_string(index=False))
    print("\nSelected threshold:")
    print(best.to_dict())

    return best


