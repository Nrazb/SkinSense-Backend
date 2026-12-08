
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from app.recommendation.ingredient_matcher import (
    build_ingredient_lookup,
    score_product_ingredients,
)


def main():
    data_dir = ROOT / "data" / "processed"

    products_path = data_dir / "products_cleaned.csv"
    ingredients_path = data_dir / "ingredient_scores_cleaned.csv"

    if not products_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {products_path}")

    if not ingredients_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {ingredients_path}")

    products = pd.read_csv(products_path)
    ingredients = pd.read_csv(ingredients_path).fillna("")

    lookup = build_ingredient_lookup(ingredients)

    records = []

    for _, row in products.iterrows():
        score = score_product_ingredients(
            row.get("ingredients_full", ""),
            lookup
        )

        records.append({
            "product_id": row.get("product_id", ""),
            "name": row.get("name", ""),
            "brand": row.get("brand", ""),
            "category": row.get("category", ""),
            "verified": row.get("verified", False),
            **score,
        })

    output = pd.DataFrame(records)

    output_path = data_dir / "products_scored.csv"
    output.to_csv(output_path, index=False)

    summary = {
        "total_products": int(len(output)),
        "products_with_matched_ingredients": int(
            (output["matched_ingredients"] > 0).sum()
        ),
        "products_without_match": int(
            (output["matched_ingredients"] == 0).sum()
        ),
        "mean_ingredient_coverage": float(
            output["ingredient_coverage"].mean()
        ),
    }

    summary_path = data_dir / "preprocessing_summary.json"
    pd.Series(summary).to_json(summary_path, indent=2)

    print("=== PREPROCESSING BERHASIL ===")
    print(summary)
    print(f"\nHasil scoring: {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
