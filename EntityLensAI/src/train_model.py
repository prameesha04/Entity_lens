import pickle
from pathlib import Path

import pandas as pd

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

FEATURE_COLUMNS = [
    "name_ratio",
    "name_token_set_ratio",
    "name_token_sort_ratio",
    "address_ratio",
    "address_token_set_ratio",
    "character_similarity",
    "country_match",
]


def load_ground_truth(path):
    df = pd.read_csv(path, sep="\t")
    truth = {}

    for _, row in df.iterrows():
        source1_id = str(row["source1_entity_id"])
        matched_text = str(row["matched_entity_ids"]).strip()

        if matched_text == "nan" or matched_text == "":
            truth[source1_id] = set()
        else:
            truth[source1_id] = set(item.strip() for item in matched_text.split(",") if item.strip())

    return truth


def build_training_frame(candidate_features_df, ground_truth):
    """Create positive and negative examples from real candidate pairs."""
    rows = []

    for _, row in candidate_features_df.iterrows():
        source1_id = str(row["source1_entity_id"])
        candidate_id = str(row["candidate_entity_id"])

        matches = ground_truth.get(source1_id, set())
        label = int(candidate_id in matches)

        record = {
            "source1_entity_id": source1_id,
            "candidate_entity_id": candidate_id,
            "label": label,
        }

        for feature in FEATURE_COLUMNS:
            record[feature] = row[feature]

        rows.append(record)

    training_df = pd.DataFrame(rows)
    return training_df


def train_lightgbm_model(X_train, y_train):
    model = LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_samples=10,
        random_state=42,
        verbose=-1,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    return model


def train_logistic_model(X_train, y_train):
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_model(feature_df, output_dir, save_model=True):
    """Fit a classifier using only the examples provided by the caller."""
    if feature_df.empty or feature_df["label"].nunique() < 2:
        raise ValueError("Training requires non-empty examples from both classes.")

    X = feature_df[FEATURE_COLUMNS]
    y = feature_df["label"]

    if LGBMClassifier is not None:
        model = train_lightgbm_model(X, y)
        model_name = "lightgbm"
    else:
        model = train_logistic_model(X, y)
        model_name = "logistic_regression"

    print("Model type:", model_name)

    if save_model:
        model_payload = {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "model_name": model_name,
        }
        model_path = output_dir / "entity_resolution_model.pkl"
        with open(model_path, "wb") as file:
            pickle.dump(model_payload, file)
        print("Model saved to:")
        print(model_path)

    return model


def main():
    root_dir = Path(__file__).resolve().parents[1]
    output_dir = root_dir / "output"
    output_dir.mkdir(exist_ok=True)
    train_dir = root_dir / "dataset" / "train"
    source1 = pd.read_csv(train_dir / "train_source1.tsv", sep="\t")
    source2 = pd.read_csv(train_dir / "train_source2.tsv", sep="\t")
    source3 = pd.read_csv(train_dir / "train_source3.tsv", sep="\t")
    ground_truth = load_ground_truth(train_dir / "train_ground_truth.tsv")

    from candidate_generation import generate_candidate_pairs
    from feature_engineering import generate_features_for_candidates

    candidate_pairs = generate_candidate_pairs(source1, source2, source3)
    candidate_features = generate_features_for_candidates(
        candidate_pairs,
        source1,
        source2,
        source3,
    )
    candidate_pairs.to_csv(output_dir / "candidate_pairs.tsv", sep="\t", index=False)
    candidate_features.to_csv(output_dir / "candidate_features.tsv", sep="\t", index=False)

    print("\nENTITYLENS AI - MODEL TRAINING")
    print("Candidate feature rows:", len(candidate_features))
    print("Ground truth rows:", len(ground_truth))

    training_df = build_training_frame(candidate_features, ground_truth)
    print("Training rows:", len(training_df))
    print("Positive samples:", int(training_df["label"].sum()))
    print("Negative samples:", int((1 - training_df["label"]).sum()))

    train_model(training_df, output_dir)


if __name__ == "__main__":
    main()
