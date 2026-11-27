import re
from pathlib import Path

import pandas as pd
# pyrefly: ignore [missing-import]
from rapidfuzz import fuzz


FEATURE_COLUMNS = [
    "source1_entity_id",
    "candidate_entity_id",
    "name_ratio",
    "name_token_set_ratio",
    "name_token_sort_ratio",
    "address_ratio",
    "address_token_set_ratio",
    "character_similarity",
    "country_match",
]


def normalize_text(value):
    """Lowercase text and remove punctuation while keeping important separators."""
    text = str(value or "")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_character_text(value):
    """Remove spaces and punctuation for a stricter character-level check."""
    text = normalize_text(value)
    return re.sub(r"\s+", "", text)


def load_source_data(root_dir):
    source1 = pd.read_csv(root_dir / "dataset" / "train" / "train_source1.tsv", sep="\t")
    source2 = pd.read_csv(root_dir / "dataset" / "train" / "train_source2.tsv", sep="\t")
    source3 = pd.read_csv(root_dir / "dataset" / "train" / "train_source3.tsv", sep="\t")

    return source1, source2, source3


def load_candidate_pairs(path):
    return pd.read_csv(path, sep="\t")


def build_record_lookup(df):
    records = {}
    for _, row in df.iterrows():
        records[str(row["entity_id"])] = row
    return records


def expand_candidate_pairs(candidate_df):
    """Convert the compact candidate list into one row per candidate ID."""
    rows = []

    for _, row in candidate_df.iterrows():
        source1_id = str(row["source1_entity_id"]) 
        candidate_text = str(row["candidate_entity_ids"]).strip()

        if not candidate_text:
            continue

        candidate_ids = [item.strip() for item in candidate_text.split(",") if item.strip()]

        for candidate_id in candidate_ids:
            rows.append({
                "source1_entity_id": source1_id,
                "candidate_entity_id": candidate_id,
            })

    return pd.DataFrame(rows)


def compute_feature_row(source1_record, candidate_record):
    name1 = str(source1_record["business_name"])
    name2 = str(candidate_record["business_name"])
    address1 = str(source1_record["business_address"])
    address2 = str(candidate_record["business_address"])
    country1 = str(source1_record["country"])
    country2 = str(candidate_record["country"])

    normalized_name1 = normalize_text(name1)
    normalized_name2 = normalize_text(name2)
    normalized_address1 = normalize_text(address1)
    normalized_address2 = normalize_text(address2)
    char_name1 = normalize_character_text(name1)
    char_name2 = normalize_character_text(name2)

    feature_row = {
        "name_ratio": fuzz.ratio(normalized_name1, normalized_name2),
        "name_token_set_ratio": fuzz.token_set_ratio(name1, name2),
        "name_token_sort_ratio": fuzz.token_sort_ratio(name1, name2),
        "address_ratio": fuzz.ratio(normalized_address1, normalized_address2),
        "address_token_set_ratio": fuzz.token_set_ratio(address1, address2),
        "character_similarity": fuzz.ratio(char_name1, char_name2),
        "country_match": int(country1.lower() == country2.lower()),
    }

    return feature_row


def generate_features_for_candidates(candidate_df, source1_df, source2_df, source3_df):
    """Create explainable features for each Source 1 vs candidate pair."""
    source1_lookup = build_record_lookup(source1_df)
    source2_lookup = build_record_lookup(source2_df)
    source3_lookup = build_record_lookup(source3_df)

    candidate_rows = expand_candidate_pairs(candidate_df)
    feature_rows = []

    for _, pair in candidate_rows.iterrows():
        source1_id = str(pair["source1_entity_id"])
        candidate_id = str(pair["candidate_entity_id"])

        if source1_id in source1_lookup:
            source1_record = source1_lookup[source1_id]
        else:
            continue

        if candidate_id in source2_lookup:
            candidate_record = source2_lookup[candidate_id]
        elif candidate_id in source3_lookup:
            candidate_record = source3_lookup[candidate_id]
        else:
            continue

        feature_dict = compute_feature_row(source1_record, candidate_record)
        row = {
            "source1_entity_id": source1_id,
            "candidate_entity_id": candidate_id,
            **feature_dict,
        }
        feature_rows.append(row)

    feature_df = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
    return feature_df


def main():
    root_dir = Path(__file__).resolve().parents[1]
    candidate_path = root_dir / "output" / "candidate_pairs.tsv"
    output_path = root_dir / "output" / "candidate_features.tsv"

    print("\nENTITYLENS AI - FEATURE ENGINEERING")
    print("Loading data...")

    source1, source2, source3 = load_source_data(root_dir)
    candidate_df = load_candidate_pairs(candidate_path)

    print("Source 1 rows:", len(source1))
    print("Source 2 rows:", len(source2))
    print("Source 3 rows:", len(source3))
    print("Candidate rows:", len(candidate_df))

    feature_df = generate_features_for_candidates(candidate_df, source1, source2, source3)

    output_path.parent.mkdir(exist_ok=True)
    feature_df.to_csv(output_path, sep="\t", index=False)

    print("Feature rows created:", len(feature_df))
    print("Feature columns:", list(feature_df.columns))
    print("Feature file saved to:")
    print(output_path)
    print(feature_df.head().to_string(index=False))


if __name__ == "__main__":
    main()
