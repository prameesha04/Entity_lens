import pickle
from pathlib import Path

import pandas as pd

from candidate_generation import build_candidate_map, merge_candidate_maps
from feature_engineering import build_record_lookup, compute_feature_row


PROBABILITY_THRESHOLD = 0.60
MARGIN_THRESHOLD = 0.12
SIMILARITY_THRESHOLD = 65.0
TOP_K = 20
RECIPROCAL_TOP_K = 5


def load_model(model_path):
    with open(model_path, "rb") as handle:
        payload = pickle.load(handle)

    return payload["model"], payload["feature_columns"]


def build_candidate_predictions(source1_df, source2_df, source3_df, model, feature_columns):
    """Generate candidate features and probabilities for every Source 1 record."""
    source2_map = build_candidate_map(source1_df, source2_df, top_k=TOP_K)
    source3_map = build_candidate_map(source1_df, source3_df, top_k=TOP_K)
    candidate_map = merge_candidate_maps(
        source1_df["entity_id"].tolist(),
        source2_map,
        source3_map,
    )

    source1_lookup = build_record_lookup(source1_df)
    source2_lookup = build_record_lookup(source2_df)
    source3_lookup = build_record_lookup(source3_df)

    all_rows = []

    # Map candidate_id -> target_source to preserve explicit origin metadata
    candidate_source_map = {}
    for s1_id, c_ids in source2_map.items():
        for cid in c_ids:
            candidate_source_map[(str(s1_id), str(cid))] = "S2"
    for s1_id, c_ids in source3_map.items():
        for cid in c_ids:
            # If a candidate appears in both, keep S2 or source tag
            if (str(s1_id), str(cid)) not in candidate_source_map:
                candidate_source_map[(str(s1_id), str(cid))] = "S3"

    for _, row in candidate_map.iterrows():
        source1_id = str(row["source1_entity_id"])
        candidate_text = str(row["candidate_entity_ids"]).strip()

        if not candidate_text:
            continue

        for candidate_id in [item.strip() for item in candidate_text.split(",") if item.strip()]:
            target_source = candidate_source_map.get((source1_id, candidate_id))
            if target_source == "S2":
                candidate_record = source2_lookup.get(candidate_id)
            elif target_source == "S3":
                candidate_record = source3_lookup.get(candidate_id)
            else:
                # Fallback to direct lookup in tables if not found in map
                if candidate_id in source2_lookup:
                    candidate_record = source2_lookup.get(candidate_id)
                    target_source = "S2"
                elif candidate_id in source3_lookup:
                    candidate_record = source3_lookup.get(candidate_id)
                    target_source = "S3"
                else:
                    candidate_record = None

            if candidate_record is None:
                continue

            source1_record = source1_lookup.get(source1_id)
            if source1_record is None:
                continue

            feature_values = compute_feature_row(source1_record, candidate_record)
            feature_row = {
                "source1_entity_id": source1_id,
                "candidate_entity_id": candidate_id,
                "target_source": target_source,
                **feature_values,
            }
            all_rows.append(feature_row)

    feature_df = pd.DataFrame(all_rows)
    if feature_df.empty:
        return candidate_map, pd.DataFrame(columns=["source1_entity_id", "candidate_entity_id", "target_source", "probability"])

    X = feature_df[feature_columns]
    probabilities = model.predict_proba(X)[:, 1]

    feature_df["probability"] = probabilities
    return candidate_map, feature_df



def build_reciprocal_map(source1_df, source2_df, source3_df):
    """Build lookup showing which source1 IDs are near the top for each candidate row."""
    reciprocal_map = {}

    s2_rev = build_candidate_map(source2_df, source1_df, top_k=RECIPROCAL_TOP_K)
    s3_rev = build_candidate_map(source3_df, source1_df, top_k=RECIPROCAL_TOP_K)

    for entity_id, candidate_ids in s2_rev.items():
        reciprocal_map[entity_id] = set(candidate_ids)

    for entity_id, candidate_ids in s3_rev.items():
        reciprocal_map.setdefault(entity_id, set()).update(candidate_ids)

    return reciprocal_map


def reciprocal_check(source1_id, candidate_id, reciprocal_map):
    """Simple reciprocal verification: candidate should also regard Source 1 as a strong candidate."""
    if candidate_id not in reciprocal_map:
        return False
    return source1_id in reciprocal_map[candidate_id]


def decide_matches(
    candidate_probabilities_df,
    reciprocal_map,
    probability_threshold=PROBABILITY_THRESHOLD,
    margin_threshold=MARGIN_THRESHOLD,
    similarity_threshold=SIMILARITY_THRESHOLD,
    source1_ids=None,
):
    """Apply the decision checks independently to candidates from each target source."""
    accepted = []
    explanations = []
    grouped = {
        str(source1_id): group
        for source1_id, group in candidate_probabilities_df.groupby("source1_entity_id", sort=False)
    }
    ordered_ids = list(source1_ids) if source1_ids is not None else list(grouped)

    for source1_id in ordered_ids:
        source1_id = str(source1_id)
        group = grouped.get(source1_id, candidate_probabilities_df.iloc[0:0])
        accepted_ids = []

        # Partition candidates by target_source metadata ("S2", "S3")
        # If target_source column exists, use it directly; fallback to prefix only if column is absent
        for source_tag in ("S2", "S3"):
            if "target_source" in group.columns:
                source_candidates = group[
                    group["target_source"].astype(str) == source_tag
                ].sort_values("probability", ascending=False).reset_index(drop=True)
            else:
                source_prefix = f"{source_tag}_"
                source_candidates = group[
                    group["candidate_entity_id"].astype(str).str.startswith(source_prefix)
                ].sort_values("probability", ascending=False).reset_index(drop=True)

            final_decision = "NO MATCH"
            matched_id = ""
            name_similarity = ""
            address_similarity = ""
            token_similarity = ""
            character_similarity = ""
            country_match = ""
            best_probability = ""
            margin = ""
            reciprocal_ok = False

            if not source_candidates.empty:
                best_row = source_candidates.iloc[0]
                best_probability = float(best_row["probability"])
                second_probability = (
                    float(source_candidates.iloc[1]["probability"])
                    if len(source_candidates) > 1
                    else 0.0
                )
                margin = best_probability - second_probability
                name_similarity = float(best_row["name_token_set_ratio"])
                address_similarity = float(best_row["address_token_set_ratio"])
                token_similarity = name_similarity
                character_similarity = float(best_row["character_similarity"])
                country_match = int(best_row["country_match"])
                candidate_id = str(best_row["candidate_entity_id"])
                reciprocal_ok = reciprocal_check(source1_id, candidate_id, reciprocal_map)

                if (
                    best_probability >= probability_threshold
                    and margin >= margin_threshold
                    and name_similarity >= similarity_threshold
                    and reciprocal_ok
                ):
                    final_decision = "MATCH"
                    matched_id = candidate_id
                    accepted_ids.append(candidate_id)

            explanations.append({
                "source1_entity_id": source1_id,
                "matched_entity_id": matched_id,
                "matched_source": source_tag,
                "name_similarity": round(name_similarity, 4) if matched_id else "",
                "address_similarity": round(address_similarity, 4) if matched_id else "",
                "token_similarity": round(token_similarity, 4) if matched_id else "",
                "character_similarity": round(character_similarity, 4) if matched_id else "",
                "country_match": country_match if matched_id else "",
                "model_probability": round(best_probability, 4) if matched_id else "",
                "margin": round(margin, 4) if matched_id else "",
                "reciprocal_check": int(reciprocal_ok) if matched_id else "",
                "final_decision": final_decision,
            })

        accepted.append({
            "source1_entity_id": source1_id,
            "matched_entity_ids": ",".join(accepted_ids),
        })

    return pd.DataFrame(accepted), pd.DataFrame(explanations)


def validate_matches(matching_df, candidate_df, source1_ids, valid_target_ids=None):
    """Raise when output IDs are missing, invalid, or not candidates for that row."""
    expected = {str(entity_id) for entity_id in source1_ids}
    actual_ids = matching_df["source1_entity_id"].astype(str)
    missing = sorted(expected - set(actual_ids))
    unexpected = sorted(set(actual_ids) - expected)
    duplicate_source1_ids = actual_ids[actual_ids.duplicated()].tolist()
    candidate_lookup = {}
    for _, row in candidate_df.iterrows():
        candidate_text = row["candidate_entity_ids"]
        if pd.isna(candidate_text):
            candidate_text = ""
        candidate_lookup[str(row["source1_entity_id"])] = {
            candidate.strip()
            for candidate in str(candidate_text).split(",")
            if candidate.strip()
        }

    target_id_set = {str(tid) for tid in valid_target_ids} if valid_target_ids is not None else None

    invalid = []
    duplicate_matches = []
    for _, row in matching_df.iterrows():
        source1_id = str(row["source1_entity_id"])
        matched_text = row["matched_entity_ids"]
        if pd.isna(matched_text):
            matched_text = ""
        matched_ids = [
            candidate.strip()
            for candidate in str(matched_text).split(",")
            if candidate.strip()
        ]
        if len(matched_ids) != len(set(matched_ids)):
            duplicate_matches.append(source1_id)
        for candidate_id in matched_ids:
            not_in_candidate_pairs = candidate_id not in candidate_lookup.get(source1_id, set())
            not_in_valid_targets = (target_id_set is not None and candidate_id not in target_id_set)
            if not_in_candidate_pairs or not_in_valid_targets:
                invalid.append((source1_id, candidate_id))

    problems = []
    if missing:
        problems.append(f"missing Source 1 IDs: {missing[:10]}")
    if unexpected:
        problems.append(f"unexpected Source 1 IDs: {unexpected[:10]}")
    if duplicate_source1_ids:
        problems.append(f"duplicate Source 1 rows: {duplicate_source1_ids[:10]}")
    if invalid:
        problems.append(f"invalid or non-candidate matches: {invalid[:10]}")
    if duplicate_matches:
        problems.append(f"duplicate matches within rows: {duplicate_matches[:10]}")
    if problems:
        raise ValueError("Matching output validation failed: " + "; ".join(problems))

    print("Matching output validation passed.")
    return True



def main():
    root_dir = Path(__file__).resolve().parents[1]
    data_dir = root_dir / "dataset" / "train"
    output_dir = root_dir / "output"
    output_dir.mkdir(exist_ok=True)

    source1_df = pd.read_csv(data_dir / "train_source1.tsv", sep="\t")
    source2_df = pd.read_csv(data_dir / "train_source2.tsv", sep="\t")
    source3_df = pd.read_csv(data_dir / "train_source3.tsv", sep="\t")

    model, feature_columns = load_model(output_dir / "entity_resolution_model.pkl")
    candidate_map, candidate_probabilities_df = build_candidate_predictions(
        source1_df,
        source2_df,
        source3_df,
        model,
        feature_columns,
    )

    reciprocal_map = build_reciprocal_map(source1_df, source2_df, source3_df)
    final_matches, explanations = decide_matches(candidate_probabilities_df, reciprocal_map)

    final_output = output_dir / "matching_results.tsv"
    final_matches.to_csv(final_output, sep="\t", index=False)

    explanation_output = output_dir / "match_explanations.tsv"
    explanations.to_csv(explanation_output, sep="\t", index=False)

    valid_targets = set(source2_df["entity_id"].astype(str)).union(set(source3_df["entity_id"].astype(str)))
    validate_matches(final_matches, candidate_map, source1_df["entity_id"].tolist(), valid_target_ids=valid_targets)

    print("\nMatching results saved to:")
    print(final_output)
    print("Match explanations saved to:")
    print(explanation_output)

    print("\nFinal matches preview:")
    print(final_matches.head().to_string(index=False))


if __name__ == "__main__":
    main()
