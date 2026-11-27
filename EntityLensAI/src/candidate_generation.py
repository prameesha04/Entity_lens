import re
from pathlib import Path

# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


NGRAM_RANGE = (2, 3)
TOP_K = 20


def normalize_name(value):
    """Clean business names so text comparison is more stable."""
    text = str(value or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = " ".join(text.split())
    return text


def load_data(source1_path, source2_path, source3_path):
    source1 = pd.read_csv(source1_path, sep="\t")
    source2 = pd.read_csv(source2_path, sep="\t")
    source3 = pd.read_csv(source3_path, sep="\t")
    return source1, source2, source3


def get_top_candidate_ids(similarity_row, candidate_ids, top_k):
    """Return the strongest candidate IDs for one Source 1 record."""
    ranked_positions = np.argsort(similarity_row)[::-1][:top_k]
    selected_ids = []

    for position in ranked_positions:
        score = float(similarity_row[position])
        if score <= 0:
            continue
        selected_ids.append(candidate_ids[position])

    return selected_ids


def build_candidate_map(source1_df, target_df, top_k=TOP_K, ngram_range=NGRAM_RANGE):
    """Build candidate IDs for each Source 1 row against a target source."""
    source1_names = source1_df["business_name"].map(normalize_name).tolist()
    target_names = target_df["business_name"].map(normalize_name).tolist()

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=ngram_range,
        lowercase=False,
    )

    all_names = source1_names + target_names
    try:
        transformed = vectorizer.fit_transform(all_names)
        source_matrix = transformed[: len(source1_names)]
        target_matrix = transformed[len(source1_names) :]
        similarity = cosine_similarity(source_matrix, target_matrix)
    except ValueError:
        return {entity_id: [] for entity_id in source1_df["entity_id"].tolist()}

    candidate_map = {}
    for row_index, entity_id in enumerate(source1_df["entity_id"].tolist()):
        ranked_ids = get_top_candidate_ids(
            similarity[row_index],
            target_df["entity_id"].tolist(),
            top_k,
        )
        candidate_map[entity_id] = ranked_ids

    return candidate_map


def merge_candidate_maps(source1_ids, source2_map, source3_map):
    """Combine Source 2 and Source 3 candidates into one candidate list per Source 1 row."""
    merged = []

    for source1_id in source1_ids:
        combined = []
        seen = set()

        for candidate_id in source2_map.get(source1_id, []) + source3_map.get(source1_id, []):
            if candidate_id and candidate_id not in seen:
                combined.append(candidate_id)
                seen.add(candidate_id)

        merged.append({
            "source1_entity_id": source1_id,
            "candidate_entity_ids": ",".join(combined),
        })

    return pd.DataFrame(merged)


def validate_candidates(candidate_df, source1_ids, valid_target_ids=None):
    """Basic validation for the generated candidate TSV."""
    expected = set(str(sid) for sid in source1_ids)
    actual = set(candidate_df["source1_entity_id"].astype(str).tolist())

    missing = sorted(expected - actual)
    duplicates = candidate_df["source1_entity_id"].duplicated().sum()

    invalid = []
    if valid_target_ids is not None:
        target_id_set = set(str(tid) for tid in valid_target_ids)
        for value in candidate_df["candidate_entity_ids"].fillna("").tolist():
            for candidate in str(value).split(","):
                cand_str = candidate.strip()
                if cand_str and cand_str not in target_id_set:
                    invalid.append(cand_str)

    if missing:
        print("Validation warning: missing Source 1 IDs:", missing[:10])
    if duplicates:
        print("Validation warning: duplicate Source 1 IDs found:", duplicates)
    if invalid:
        print("Validation warning: invalid candidate IDs found:", invalid[:10])

    if not missing and duplicates == 0 and not invalid:
        print("Candidate validation passed.")


def generate_candidate_pairs(source1_df, source2_df, source3_df):
    """Generate candidate pairs for Source 1 to both noisy sources."""
    source2_map = build_candidate_map(source1_df, source2_df, TOP_K)
    source3_map = build_candidate_map(source1_df, source3_df, TOP_K)

    candidate_df = merge_candidate_maps(
        source1_df["entity_id"].tolist(),
        source2_map,
        source3_map,
    )

    valid_targets = set(source2_df["entity_id"].astype(str)).union(set(source3_df["entity_id"].astype(str)))
    validate_candidates(candidate_df, source1_df["entity_id"].tolist(), valid_target_ids=valid_targets)
    return candidate_df



def main():
    root = Path(__file__).resolve().parents[1]
    train_dir = root / "dataset" / "train"
    output_dir = root / "output"
    output_dir.mkdir(exist_ok=True)

    source1, source2, source3 = load_data(
        train_dir / "train_source1.tsv",
        train_dir / "train_source2.tsv",
        train_dir / "train_source3.tsv",
    )

    print("\nENTITYLENS AI - CANDIDATE GENERATION")
    print("Loading source data...")
    print("Source 1 rows:", len(source1))
    print("Source 2 rows:", len(source2))
    print("Source 3 rows:", len(source3))
    print("NGRAM_RANGE:", NGRAM_RANGE)
    print("TOP_K:", TOP_K)

    candidate_pairs = generate_candidate_pairs(source1, source2, source3)

    output_path = output_dir / "candidate_pairs.tsv"
    candidate_pairs.to_csv(output_path, sep="\t", index=False)

    print("Candidate pairs saved to:")
    print(output_path)
    print("Rows created:", len(candidate_pairs))
    print("Sample rows:")
    print(candidate_pairs.head().to_string(index=False))


if __name__ == "__main__":
    main()
