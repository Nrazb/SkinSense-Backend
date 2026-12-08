
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "dataset" / "raw"
OUT = ROOT / "dataset" / "processed"

CRITERIA = [
    "oil_control",
    "hydration",
    "gentleness",
]

PRODUCT_REQUIRED = [
    "product_id",
    "name",
    "brand",
    "category",
    "ingredients_full",
]

TREATMENT_REQUIRED = [
    "treatment_id",
    "name",
    "category",
    "description",
    *CRITERIA,
]


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip()

    if text.lower() in {
        "nan",
        "none",
        "null",
        "n/a",
        "na",
    }:
        return ""

    return re.sub(r"\s+", " ", text)


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize(
        "NFKD",
        clean_text(value).lower(),
    )

    text = "".join(
        char
        for char in text
        if not unicodedata.combining(char)
    )

    text = re.sub(
        r"[^a-z0-9]+",
        " ",
        text,
    )

    return re.sub(r"\s+", " ", text).strip()


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"File input tidak ditemukan: {path}"
        )

    try:
        frame = pd.read_csv(
            path,
            encoding="utf-8-sig",
            low_memory=False,
        )
    except UnicodeDecodeError:
        frame = pd.read_csv(
            path,
            encoding="latin-1",
            low_memory=False,
        )

    frame = frame.loc[
        :,
        ~frame.columns.astype(str).str.match(
            r"^Unnamed:"
        ),
    ].copy()

    frame.columns = [
        str(column).strip().lower()
        for column in frame.columns
    ]

    return frame


def require_columns(
    df: pd.DataFrame,
    columns: list[str],
    label: str,
) -> None:
    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Kolom {label} tidak lengkap: "
            f"{sorted(missing)}"
        )


def clean_ingredients(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    required = [
        "ingredient",
        *CRITERIA,
    ]

    require_columns(
        raw,
        required,
        "ingredient_scores.csv",
    )

    df = raw.copy()

    df["ingredient"] = df["ingredient"].map(
        clean_text
    )

    for column in CRITERIA:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df["attention"] = pd.to_numeric(
        df.get("attention", 0),
        errors="coerce",
    )

    if "aliases" not in df.columns:
        df["aliases"] = ""

    df["aliases"] = df["aliases"].map(
        clean_text
    )

    df = df.dropna(
        subset=[
            "ingredient",
            *CRITERIA,
            "attention",
        ]
    )

    df = df[df["ingredient"] != ""].copy()

    valid_scores = df[CRITERIA].apply(
        lambda column: column.between(0, 1)
    ).all(axis=1)

    df = df[valid_scores]
    df = df[df["attention"].isin([0, 1])].copy()

    df["attention"] = df["attention"].astype(int)

    df["_key"] = df["ingredient"].map(
        normalize_text
    )

    before = len(df)

    df = (
        df[df["_key"] != ""]
        .drop_duplicates("_key", keep="first")
    )

    cleaned = df[
        [
            "ingredient",
            *CRITERIA,
            "attention",
            "aliases",
        ]
    ].reset_index(drop=True)

    report = {
        "source_rows": len(raw),
        "clean_rows": len(cleaned),
        "duplicate_or_invalid_removed": (
            before - len(cleaned)
        ),
    }

    return cleaned, report


def clean_products(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    require_columns(
        raw,
        PRODUCT_REQUIRED,
        "products_raw.csv",
    )

    df = raw.copy()

    for column in PRODUCT_REQUIRED:
        df[column] = df[column].map(clean_text)

    df["category"] = df["category"].map(
        lambda value: normalize_text(value).replace(
            " ",
            "_",
        )
    )

    if "verified" in df.columns:
        df["verified"] = df["verified"].map(
            lambda value: str(value).strip().lower()
            in {
                "true",
                "1",
                "yes",
                "y",
                "verified",
                "ya",
            }
        )
    else:
        df["verified"] = False

    missing = {
        column: int((df[column] == "").sum())
        for column in PRODUCT_REQUIRED
    }

    valid_required = (
        df[PRODUCT_REQUIRED] != ""
    ).all(axis=1)

    df = df[valid_required].copy()

    after_required = len(df)

    duplicate_ids = int(
        df.duplicated("product_id").sum()
    )

    df = df.drop_duplicates(
        "product_id",
        keep="first",
    )

    df["_identity"] = (
        df["brand"].map(normalize_text)
        + "|"
        + df["name"].map(normalize_text)
    )

    duplicate_identity = int(
        df.duplicated("_identity").sum()
    )

    df = df.drop_duplicates(
        "_identity",
        keep="first",
    )

    cleaned = df[
        [
            "product_id",
            "name",
            "brand",
            "category",
            "ingredients_full",
            "verified",
        ]
    ].reset_index(drop=True)

    report = {
        "source_rows": len(raw),
        "missing_required_before": missing,
        "rows_after_required": after_required,
        "duplicate_product_id_removed": duplicate_ids,
        "duplicate_brand_name_removed": (
            duplicate_identity
        ),
        "clean_rows": len(cleaned),
    }

    return cleaned, report


def clean_treatments(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    require_columns(
        raw,
        TREATMENT_REQUIRED,
        "treatment_seed.csv",
    )

    df = raw.copy()

    text_columns = [
        "treatment_id",
        "name",
        "category",
        "description",
    ]

    for column in text_columns:
        df[column] = df[column].map(clean_text)

    df["category"] = df["category"].map(
        lambda value: normalize_text(value).replace(
            " ",
            "_",
        )
    )

    for column in CRITERIA:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    before = len(df)

    df = df.dropna(
        subset=TREATMENT_REQUIRED
    ).copy()

    valid_text = (
        df[text_columns] != ""
    ).all(axis=1)

    valid_scores = (
        df[CRITERIA].apply(
            lambda column: column.between(0, 1)
        ).all(axis=1)
    )

    df = df[valid_text & valid_scores].copy()

    duplicate_ids = int(
        df.duplicated("treatment_id").sum()
    )

    df = df.drop_duplicates(
        "treatment_id",
        keep="first",
    )

    cleaned = df[
        TREATMENT_REQUIRED
    ].reset_index(drop=True)

    report = {
        "source_rows": before,
        "clean_rows": len(cleaned),
        "removed_rows": before - len(cleaned),
        "duplicate_treatment_id_removed": (
            duplicate_ids
        ),
    }

    return cleaned, report


def main(min_coverage: float = 0.30) -> None:
    if not 0 <= min_coverage <= 1:
        raise ValueError(
            "min-coverage harus berada pada rentang 0..1"
        )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    products_raw = read_csv(
        RAW / "products_raw.csv"
    )

    ingredients_raw = read_csv(
        RAW / "ingredient_scores.csv"
    )

    treatments_raw = read_csv(
        RAW / "treatment_seed.csv"
    )

    ingredients, ingredient_report = (
        clean_ingredients(ingredients_raw)
    )

    products, product_report = clean_products(
        products_raw
    )

    treatments, treatment_report = (
        clean_treatments(treatments_raw)
    )

    sys.path.insert(0, str(ROOT))

    from app.recommendation.ingredient_matcher import (
        build_ingredient_lookup,
        score_product_ingredients,
    )

    lookup, collisions = build_ingredient_lookup(
        ingredients
    )

    score_rows = [
        score_product_ingredients(value, lookup)
        for value in products["ingredients_full"]
    ]

    scored = pd.concat(
        [
            products.reset_index(drop=True),
            pd.DataFrame(score_rows),
        ],
        axis=1,
    )

    valid_scores = (
        scored[CRITERIA].notna().all(axis=1)
        & scored["ingredient_coverage"].ge(
            min_coverage
        )
    )

    eligible = scored[valid_scores].copy()

    products.to_csv(
        OUT / "products_cleaned.csv",
        index=False,
        encoding="utf-8-sig",
    )

    eligible.to_csv(
        OUT / "products_scored.csv",
        index=False,
        encoding="utf-8-sig",
    )

    ingredients.to_csv(
        OUT / "ingredient_scores_cleaned.csv",
        index=False,
        encoding="utf-8-sig",
    )

    treatments.to_csv(
        OUT / "treatment_cleaned.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "min_coverage": min_coverage,
        "products": {
            **product_report,
            "eligible_for_api": len(eligible),
            "excluded_after_scoring": (
                len(products) - len(eligible)
            ),
        },
        "ingredients": {
            **ingredient_report,
            "alias_collisions": collisions,
        },
        "treatments": treatment_report,
        "output_directory": str(
            OUT.relative_to(ROOT)
        ),
        "notes": [
            "Skor produk adalah rata-rata skor "
            "ingredient yang terpetakan.",
            "Skor bukan validasi klinis atau "
            "jaminan keamanan produk.",
        ],
    }

    summary_path = OUT / "cleaning_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.30,
    )

    args = parser.parse_args()

    main(args.min_coverage)
