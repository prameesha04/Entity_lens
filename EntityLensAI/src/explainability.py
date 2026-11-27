"""
src/explainability.py — Reusable Explainability and Decision Transparency Module.

Provides:
- Detailed decision breakdowns for each candidate pair against saved thresholds.
- Plain-English explanations distinguishing model probability from hybrid heuristic rules.
- Review-worthy candidate identification (high probability >= 50% but rejected by rules).
- Detailed explanation DataFrame generation for display and download.
- Safe reading of saved threshold configurations from model metadata or pipeline outputs.
"""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd

from matching_engine import (
    MARGIN_THRESHOLD,
    PROBABILITY_THRESHOLD,
    SIMILARITY_THRESHOLD,
)


def get_saved_model_thresholds(
    project_root: Optional[Path] = None,
    processing_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Safely retrieve threshold values from processing_info or saved pipeline output artifacts.
    Never invents or hardcodes new values. Fallback to matching_engine constants if artifacts are absent.
    """
    if processing_info:
        p = processing_info.get("probability_threshold")
        m = processing_info.get("margin_threshold")
        s = processing_info.get("similarity_threshold")
        if p is not None and m is not None and s is not None:
            return {
                "probability_threshold": float(p),
                "margin_threshold": float(m),
                "similarity_threshold": float(s),
            }

    if project_root is None:
        project_root = Path(__file__).resolve().parents[1]

    # Check test_metrics.tsv or validation_metrics.tsv
    test_metrics_path = project_root / "output" / "test_metrics.tsv"
    if test_metrics_path.is_file():
        try:
            df = pd.read_csv(test_metrics_path, sep="\t")
            if not df.empty and "probability_threshold" in df.columns:
                row = df.iloc[0]
                return {
                    "probability_threshold": float(row.get("probability_threshold", PROBABILITY_THRESHOLD)),
                    "margin_threshold": float(row.get("margin_threshold", MARGIN_THRESHOLD)),
                    "similarity_threshold": float(row.get("similarity_threshold", SIMILARITY_THRESHOLD)),
                }
        except Exception:
            pass

    val_metrics_path = project_root / "output" / "validation_metrics.tsv"
    if val_metrics_path.is_file():
        try:
            df = pd.read_csv(val_metrics_path, sep="\t")
            if not df.empty and "probability_threshold" in df.columns:
                row = df.iloc[0]
                return {
                    "probability_threshold": float(row.get("probability_threshold", PROBABILITY_THRESHOLD)),
                    "margin_threshold": float(row.get("margin_threshold", MARGIN_THRESHOLD)),
                    "similarity_threshold": float(row.get("similarity_threshold", SIMILARITY_THRESHOLD)),
                }
        except Exception:
            pass

    return {
        "probability_threshold": float(PROBABILITY_THRESHOLD),
        "margin_threshold": float(MARGIN_THRESHOLD),
        "similarity_threshold": float(SIMILARITY_THRESHOLD),
    }


def explain_candidate_pair(
    source1_id: str,
    candidate_id: str,
    target_source: str,
    is_accepted: bool,
    probability: Optional[float],
    name_similarity: Optional[float],
    address_similarity: Optional[float],
    country_match: Optional[int],
    margin: Optional[float] = None,
    reciprocal_ok: Optional[bool] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Produce an understandable, transparent breakdown of a single candidate's evaluation.
    """
    if thresholds is None:
        thresholds = {
            "probability_threshold": PROBABILITY_THRESHOLD,
            "margin_threshold": MARGIN_THRESHOLD,
            "similarity_threshold": SIMILARITY_THRESHOLD,
        }

    p_thresh = thresholds["probability_threshold"]
    m_thresh = thresholds["margin_threshold"]
    s_thresh = thresholds["similarity_threshold"]

    # Condition checks: "PASS", "FAIL", or "Not available"
    prob_check = "Not available"
    if probability is not None:
        prob_check = "PASS" if probability >= p_thresh else "FAIL"

    sim_check = "Not available"
    if name_similarity is not None:
        sim_check = "PASS" if name_similarity >= s_thresh else "FAIL"

    margin_check = "Not available"
    if margin is not None:
        margin_check = "PASS" if margin >= m_thresh else "FAIL"

    recip_check = "Not available"
    if reciprocal_ok is not None:
        recip_check = "PASS" if reciprocal_ok else "FAIL"

    # Determine whether high probability was rejected by rules (review-worthy)
    high_prob_rejected = False
    if not is_accepted and probability is not None and probability >= 0.50:
        high_prob_rejected = True

    # Build readable explanation note
    if is_accepted:
        explanation_note = (
            f"Accepted: Model probability ({probability:.1%}) passed threshold ({p_thresh:.1%}), "
            f"margin ({margin:.2f} >= {m_thresh:.2f}), name similarity ({name_similarity:.1f}% >= {s_thresh:.1f}%), "
            "and candidate reciprocated Source 1."
            if (probability is not None and margin is not None and name_similarity is not None)
            else "Accepted: Candidate met all configured matching conditions."
        )
        rejection_reason = "None (Accepted)"
    else:
        # Construct specific rejection reason based strictly on recorded evidence
        failures = []
        if prob_check == "FAIL":
            failures.append(f"Model probability ({probability:.1%}) was below threshold ({p_thresh:.1%})")
        if sim_check == "FAIL":
            failures.append(f"Name similarity ({name_similarity:.1f}%) was below minimum floor ({s_thresh:.1f}%)")
        if margin_check == "FAIL":
            failures.append(f"Probability margin ({margin:.3f}) was below required gap ({m_thresh:.2f})")
        if recip_check == "FAIL":
            failures.append("Candidate did not include Source 1 in its reciprocal top candidate list")

        if failures:
            rejection_reason = "; ".join(failures)
            if high_prob_rejected:
                explanation_note = (
                    f"⚠️ REVIEW-WORTHY: Model probability is high ({probability:.1%}), but the candidate was rejected "
                    f"because: {'; '.join(failures)}."
                )
            else:
                explanation_note = f"Rejected: {'; '.join(failures)}."
        elif probability is not None:
            rejection_reason = "Outranked by higher-probability candidate in same target source"
            explanation_note = f"Rejected: Outranked by a higher-probability candidate from {target_source}."
        else:
            rejection_reason = "Did not meet match criteria"
            explanation_note = "Rejected: Candidate did not meet configured match criteria."

    return {
        "source1_entity_id": str(source1_id),
        "candidate_entity_id": str(candidate_id),
        "target_source": str(target_source),
        "is_accepted": bool(is_accepted),
        "final_decision": "Accepted" if is_accepted else "Rejected",
        "model_probability": probability,
        "name_similarity": name_similarity,
        "address_similarity": address_similarity,
        "country_match": country_match,
        "margin": margin,
        "reciprocal_ok": reciprocal_ok,
        "probability_check": prob_check,
        "margin_check": margin_check,
        "similarity_check": sim_check,
        "reciprocal_check": recip_check,
        "high_prob_rejected": high_prob_rejected,
        "rejection_reason": rejection_reason,
        "explanation_note": explanation_note,
    }


def build_detailed_explanation_table(
    source1_id: str,
    candidate_ids: Sequence[str],
    matched_ids: Sequence[str],
    record_lookups: Mapping[str, Mapping[str, Mapping[str, Any]]],
    features_df: Optional[pd.DataFrame],
    explanation_df: Optional[pd.DataFrame],
    thresholds: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Build a rich, transparent inspection and download table for a Source 1 entity's candidates.
    Supports arbitrary entity IDs without relying on S2_/S3_ prefixes.
    """
    if thresholds is None:
        thresholds = get_saved_model_thresholds()

    matched_set = {str(mid) for mid in matched_ids}
    s1_id_str = str(source1_id)

    # Fast row lookup from features_df
    feat_lookup = {}
    if features_df is not None and not features_df.empty:
        s1_feats = features_df[features_df["source1_entity_id"].astype(str) == s1_id_str]
        for _, frow in s1_feats.iterrows():
            feat_lookup[str(frow["candidate_entity_id"])] = frow

    # Fast row lookup from explanation_df
    exp_lookup = {}
    if explanation_df is not None and not explanation_df.empty:
        s1_exps = explanation_df[explanation_df["source1_entity_id"].astype(str) == s1_id_str]
        for _, erow in s1_exps.iterrows():
            m_id = str(erow.get("matched_entity_id", "")).strip()
            if m_id:
                exp_lookup[m_id] = erow

    rows = []
    for cid in candidate_ids:
        cid_str = str(cid)
        is_accepted = cid_str in matched_set

        # Determine target source safely
        if cid_str in record_lookups.get("Source 2", {}):
            tsource = "Source 2"
        elif cid_str in record_lookups.get("Source 3", {}):
            tsource = "Source 3"
        elif cid_str.startswith("S2_"):
            tsource = "Source 2"
        elif cid_str.startswith("S3_"):
            tsource = "Source 3"
        else:
            tsource = "Target"

        frow = feat_lookup.get(cid_str)
        erow = exp_lookup.get(cid_str)

        # Retrieve numeric values
        prob_val = None
        if frow is not None and "probability" in frow and pd.notna(frow["probability"]):
            prob_val = float(frow["probability"])
        elif erow is not None and "model_probability" in erow and pd.notna(erow["model_probability"]) and str(erow["model_probability"]).strip():
            prob_val = float(erow["model_probability"])

        name_sim_val = None
        if frow is not None and "name_token_set_ratio" in frow and pd.notna(frow["name_token_set_ratio"]):
            name_sim_val = float(frow["name_token_set_ratio"])
        elif erow is not None and "name_similarity" in erow and pd.notna(erow["name_similarity"]) and str(erow["name_similarity"]).strip():
            name_sim_val = float(erow["name_similarity"])

        addr_sim_val = None
        if frow is not None and "address_token_set_ratio" in frow and pd.notna(frow["address_token_set_ratio"]):
            addr_sim_val = float(frow["address_token_set_ratio"])
        elif erow is not None and "address_similarity" in erow and pd.notna(erow["address_similarity"]) and str(erow["address_similarity"]).strip():
            addr_sim_val = float(erow["address_similarity"])

        country_match_val = None
        if frow is not None and "country_match" in frow and pd.notna(frow["country_match"]):
            country_match_val = int(frow["country_match"])
        elif erow is not None and "country_match" in erow and pd.notna(erow["country_match"]) and str(erow["country_match"]).strip():
            country_match_val = int(erow["country_match"])

        margin_val = None
        if erow is not None and "margin" in erow and pd.notna(erow["margin"]) and str(erow["margin"]).strip():
            margin_val = float(erow["margin"])

        recip_val = None
        if erow is not None and "reciprocal_check" in erow and pd.notna(erow["reciprocal_check"]) and str(erow["reciprocal_check"]).strip():
            recip_val = bool(int(erow["reciprocal_check"]) == 1)

        crecord = record_lookups.get(tsource, {}).get(cid_str, {})
        cname = crecord.get("business_name", "—")
        caddr = crecord.get("business_address", "—")
        ccountry = crecord.get("country", "—")

        eval_dict = explain_candidate_pair(
            source1_id=s1_id_str,
            candidate_id=cid_str,
            target_source=tsource,
            is_accepted=is_accepted,
            probability=prob_val,
            name_similarity=name_sim_val,
            address_similarity=addr_sim_val,
            country_match=country_match_val,
            margin=margin_val,
            reciprocal_ok=recip_val,
            thresholds=thresholds,
        )

        rows.append({
            "Candidate ID": cid_str,
            "Target Source": tsource,
            "Business Name": cname,
            "Business Address": caddr,
            "Country": ccountry,
            "Model Probability": f"{prob_val:.1%}" if prob_val is not None else "—",
            "Name Sim": f"{name_sim_val:.1f}%" if name_sim_val is not None else "—",
            "Address Sim": f"{addr_sim_val:.1f}%" if addr_sim_val is not None else "—",
            "Country Match": "Yes" if country_match_val == 1 else "No" if country_match_val == 0 else "—",
            "Prob Check": eval_dict["probability_check"],
            "Margin Check": eval_dict["margin_check"],
            "Sim Check": eval_dict["similarity_check"],
            "Recip Check": eval_dict["reciprocal_check"],
            "Decision": eval_dict["final_decision"],
            "Review Worthy": "⚠️ Yes" if eval_dict["high_prob_rejected"] else "No",
            "Rejection Reason": eval_dict["rejection_reason"],
            "Explanation Note": eval_dict["explanation_note"],
            # Raw fields for filtering/sorting
            "_prob_numeric": prob_val if prob_val is not None else -1.0,
            "_is_accepted": is_accepted,
            "_high_prob_rejected": eval_dict["high_prob_rejected"],
        })

    return pd.DataFrame(rows)


def build_full_export_explanations(
    matching_results: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
    candidate_features: Optional[pd.DataFrame],
    match_explanations: Optional[pd.DataFrame],
    record_lookups: Mapping[str, Mapping[str, Mapping[str, Any]]],
    thresholds: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Produce a complete, exportable explanations DataFrame covering all evaluated candidate pairs.
    Includes source/target IDs, model probabilities, similarity features, decisions, and rejection reasons.
    """
    if thresholds is None:
        thresholds = get_saved_model_thresholds()

    all_rows = []
    # Index matching results
    match_map = {}
    for _, row in matching_results.iterrows():
        sid = str(row["source1_entity_id"])
        m_str = str(row["matched_entity_ids"]).strip()
        match_map[sid] = {x.strip() for x in m_str.split(",") if x.strip() and m_str != "nan"}

    for _, row in candidate_pairs.iterrows():
        sid = str(row["source1_entity_id"])
        c_text = str(row["candidate_entity_ids"]).strip()
        if not c_text or c_text == "nan":
            continue

        cids = [c.strip() for c in c_text.split(",") if c.strip()]
        s1_accepted = match_map.get(sid, set())

        tbl = build_detailed_explanation_table(
            source1_id=sid,
            candidate_ids=cids,
            matched_ids=list(s1_accepted),
            record_lookups=record_lookups,
            features_df=candidate_features,
            explanation_df=match_explanations,
            thresholds=thresholds,
        )
        if not tbl.empty:
            tbl.insert(0, "Source1 Entity ID", sid)
            all_rows.append(tbl)

    if not all_rows:
        return pd.DataFrame(columns=[
            "Source1 Entity ID", "Candidate ID", "Target Source", "Business Name",
            "Model Probability", "Name Sim", "Address Sim", "Country Match",
            "Decision", "Rejection Reason", "Explanation Note"
        ])

    full_df = pd.concat(all_rows, ignore_index=True)
    # Drop internal sorting columns
    full_df = full_df.drop(columns=["_prob_numeric", "_is_accepted", "_high_prob_rejected"], errors="ignore")
    return full_df
