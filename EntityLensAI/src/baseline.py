import pandas as pd
from rapidfuzz import fuzz
import os


THRESHOLD = 70


def load_data():
    source1 = pd.read_csv(
        "dataset/train/train_source1.tsv",
        sep="\t"
    )

    source2 = pd.read_csv(
        "dataset/train/train_source2.tsv",
        sep="\t"
    )

    source3 = pd.read_csv(
        "dataset/train/train_source3.tsv",
        sep="\t"
    )

    ground_truth = pd.read_csv(
        "dataset/train/train_ground_truth.tsv",
        sep="\t"
    )

    return source1, source2, source3, ground_truth


def find_best_match(source1_name, candidates):
    best_id = ""
    best_score = 0

    for _, row in candidates.iterrows():

        score = fuzz.token_set_ratio(
            str(source1_name),
            str(row["business_name"])
        )

        if score > best_score:
            best_score = score
            best_id = row["entity_id"]

    if best_score >= THRESHOLD:
        return best_id, best_score

    return "", best_score


def create_baseline_results(source1, source2, source3):

    results = []

    for _, row in source1.iterrows():

        s1_id = row["entity_id"]
        s1_name = row["business_name"]

        s2_id, s2_score = find_best_match(
            s1_name,
            source2
        )

        s3_id, s3_score = find_best_match(
            s1_name,
            source3
        )

        matched_ids = []

        if s2_id:
            matched_ids.append(s2_id)

        if s3_id:
            matched_ids.append(s3_id)

        results.append({
            "source1_entity_id": s1_id,
            "matched_entity_ids": ",".join(matched_ids),
            "best_s2_score": round(s2_score, 2),
            "best_s3_score": round(s3_score, 2)
        })

    return pd.DataFrame(results)


def evaluate_results(results, ground_truth):

    truth = {}

    for _, row in ground_truth.iterrows():

        ids = str(row["matched_entity_ids"]).strip()

        if ids == "nan":
            ids = ""

        if ids:
            truth[row["source1_entity_id"]] = set(
                ids.split(",")
            )
        else:
            truth[row["source1_entity_id"]] = set()

    true_positive = 0
    false_positive = 0
    false_negative = 0

    for _, row in results.iterrows():

        predicted_text = str(
            row["matched_entity_ids"]
        ).strip()

        if predicted_text:
            predicted = set(
                predicted_text.split(",")
            )
        else:
            predicted = set()

        actual = truth.get(
            row["source1_entity_id"],
            set()
        )

        true_positive += len(predicted & actual)
        false_positive += len(predicted - actual)
        false_negative += len(actual - predicted)

    precision = (
        true_positive /
        (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0
    )

    recall = (
        true_positive /
        (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0
    )

    beta = 0.5

    f05 = (
        (1 + beta ** 2)
        * precision
        * recall
        /
        (
            beta ** 2 * precision + recall
        )
        if precision + recall > 0
        else 0
    )

    print("\n" + "=" * 60)
    print("BASELINE EVALUATION")
    print("=" * 60)

    print("Threshold:", THRESHOLD)
    print("True Positives:", true_positive)
    print("False Positives:", false_positive)
    print("False Negatives:", false_negative)

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F0.5:", round(f05, 4))

    return precision, recall, f05


def main():

    print("\nENTITYLENS AI - BASELINE MATCHER")
    print("Loading training data...")

    source1, source2, source3, ground_truth = load_data()

    print("Source 1 records:", len(source1))
    print("Source 2 records:", len(source2))
    print("Source 3 records:", len(source3))

    print("\nRunning baseline matching...")

    results = create_baseline_results(
        source1,
        source2,
        source3
    )

    os.makedirs("output", exist_ok=True)

    results.to_csv(
        "output/baseline_results.tsv",
        sep="\t",
        index=False
    )

    print("Baseline results saved to:")
    print("output/baseline_results.tsv")

    evaluate_results(
        results,
        ground_truth
    )

    print("\nBaseline matching completed.")


if __name__ == "__main__":
    main()