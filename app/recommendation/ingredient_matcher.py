from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

import pandas as pd

CRITERIA = ("oil_control", "hydration", "gentleness")


def normalize_ingredient(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    text = re.sub(r"\([^)]*\)", " ", text.lower().strip())
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_category(value: Any) -> str:
    return re.sub(r"\s+", "_", normalize_ingredient(value))


def split_ingredients(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    # INCI names may contain slash, so only comma separates ingredients.
    return [part.strip() for part in str(value).split(",") if part.strip()]


def split_aliases(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return [part.strip() for part in re.split(r"[|;\n]+", str(value)) if part.strip()]


def build_ingredient_lookup(scores_df: pd.DataFrame) -> tuple[dict[str, dict], list[str]]:
    required = {"ingredient", *CRITERIA}
    missing = required - set(scores_df.columns)
    if missing:
        raise ValueError(f"Kolom ingredient_scores tidak lengkap: {sorted(missing)}")

    lookup: dict[str, dict] = {}
    collisions: list[str] = []
    for _, row in scores_df.iterrows():
        canonical = str(row["ingredient"]).strip()
        canonical_key = normalize_ingredient(canonical)
        if not canonical_key:
            continue
        record = {
            "ingredient": canonical,
            "canonical_key": canonical_key,
            **{key: float(row[key]) for key in CRITERIA},
            "attention": int(float(row.get("attention", 0) or 0)),
        }
        for term in [canonical, *split_aliases(row.get("aliases", ""))]:
            key = normalize_ingredient(term)
            if not key:
                continue
            if key in lookup:
                if lookup[key]["canonical_key"] != canonical_key:
                    collisions.append(
                        f"{key}: {lookup[key]['ingredient']} <> {canonical}"
                    )
                # Deterministic policy: first valid canonical record wins.
                continue
            lookup[key] = record
    return lookup, sorted(set(collisions))


def score_product_ingredients(ingredients_full: Any, lookup: dict[str, dict]) -> dict:
    tokens = split_ingredients(ingredients_full)
    matched_records, matched_names, unmatched_names, attention_names = [], [], [], []
    for token in tokens:
        record = lookup.get(normalize_ingredient(token))
        if record is None:
            unmatched_names.append(token)
            continue
        matched_records.append(record)
        matched_names.append(record["ingredient"])
        if record["attention"] == 1:
            attention_names.append(record["ingredient"])

    count = len(matched_records)
    total = len(tokens)
    result = {
        key: (sum(record[key] for record in matched_records) / count if count else None)
        for key in CRITERIA
    }
    result.update({
        "ingredient_coverage": count / total if total else 0.0,
        "matched_ingredients": json.dumps(list(dict.fromkeys(matched_names)), ensure_ascii=False),
        "total_ingredients": total,
        "attention_ingredients": json.dumps(list(dict.fromkeys(attention_names)), ensure_ascii=False),
        "unmatched_ingredients": json.dumps(list(dict.fromkeys(unmatched_names)), ensure_ascii=False),
    })
    return result


def find_avoided_ingredients(ingredients_full: Any, terms: list[str], lookup: dict[str, dict]) -> list[str]:
    """Return actual ingredient tokens matching user terms, including known aliases."""
    avoid_keys = set()
    for term in terms:
        key = normalize_ingredient(term)
        if not key:
            continue
        record = lookup.get(key)
        avoid_keys.add(record["canonical_key"] if record else key)

    matches = []
    for token in split_ingredients(ingredients_full):
        key = normalize_ingredient(token)
        record = lookup.get(key)
        canonical_key = record["canonical_key"] if record else key
        if key in avoid_keys or canonical_key in avoid_keys:
            matches.append(token)
    return list(dict.fromkeys(matches))


def parse_json_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    except (json.JSONDecodeError, TypeError):
        pass
    return [text]
