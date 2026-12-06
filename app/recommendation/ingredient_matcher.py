import re
import unicodedata
import pandas as pd

def normalize_ingredient(value: str) -> str:
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    value = value.lower().strip()
    value = re.sub(r"\([^)]*\)", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()

def split_ingredients(value: str) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    # Dataset menggunakan pemisah koma; jangan memecah berdasarkan spasi.
    return [x.strip() for x in value.split(",") if x.strip()]

def _split_aliases(value) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    # Mendukung pemisah | ; dan baris baru.
    return [x.strip() for x in re.split(r"[|;\n]", value) if x.strip()]

def build_ingredient_lookup(scores_df: pd.DataFrame) -> dict:
    lookup = {}
    required = {"ingredient", "oil_control", "hydration", "gentleness"}
    missing = required - set(scores_df.columns)
    if missing:
        raise ValueError(f"Kolom ingredient_scores.csv tidak lengkap: {sorted(missing)}")
    for _, row in scores_df.iterrows():
        canonical = str(row["ingredient"]).strip()
        record = {
            "ingredient": canonical,
            "oil_control": float(row["oil_control"]),
            "hydration": float(row["hydration"]),
            "gentleness": float(row["gentleness"]),
            "attention": int(float(row.get("attention", 0) or 0)),
        }
        for name in [canonical] + _split_aliases(row.get("aliases", "")):
            key = normalize_ingredient(name)
            if key:
                lookup[key] = record
    return lookup

def score_product_ingredients(ingredients_full: str, lookup: dict) -> dict:
    tokens = split_ingredients(ingredients_full)
    matched, unmatched = [], []
    for token in tokens:
        key = normalize_ingredient(token)
        record = lookup.get(key)
        if record:
            matched.append(record)
        else:
            unmatched.append(token)

    if not matched:
        return {
            "oil_control_score": None, "hydration_score": None,
            "gentleness_score": None, "ingredient_coverage": 0.0,
            "matched_ingredients": 0, "total_ingredients": len(tokens),
            "unmatched_ingredients": unmatched,
            "attention_ingredients": [],
        }

    n = len(matched)
    return {
        "oil_control_score": sum(x["oil_control"] for x in matched)/n,
        "hydration_score": sum(x["hydration"] for x in matched)/n,
        "gentleness_score": sum(x["gentleness"] for x in matched)/n,
        "ingredient_coverage": len(matched)/len(tokens) if tokens else 0.0,
        "matched_ingredients": n,
        "total_ingredients": len(tokens),
        "unmatched_ingredients": unmatched,
        "attention_ingredients": [x["ingredient"] for x in matched if x["attention"] == 1],
    }
