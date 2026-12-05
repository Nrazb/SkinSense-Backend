from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.recommendation.ingredient_matcher import build_ingredient_lookup, score_product_ingredients

def main():
    products = pd.read_csv(ROOT/"dataset/products_raw.csv").fillna("")
    ingredients = pd.read_csv(ROOT/"dataset/ingredient_scores.csv").fillna("")
    lookup = build_ingredient_lookup(ingredients)

    records = []
    for _, row in products.iterrows():
        score = score_product_ingredients(row.get("ingredients_full", ""), lookup)
        records.append({
            "product_id": row.get("product_id", ""),
            "name": row.get("name", ""),
            "brand": row.get("brand", ""),
            "category": row.get("category", ""),
            "verified": row.get("verified", False),
            **score,
        })
    output = pd.DataFrame(records)
    out_dir = ROOT/"training/outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(out_dir/"products_scored.csv", index=False)
    summary = {
        "total_products": int(len(output)),
        "products_with_matched_ingredients": int((output["matched_ingredients"] > 0).sum()),
        "products_without_match": int((output["matched_ingredients"] == 0).sum()),
        "mean_ingredient_coverage": float(output["ingredient_coverage"].mean()),
    }
    pd.Series(summary).to_json(out_dir/"preprocessing_summary.json", indent=2)
    print(summary)

if __name__ == "__main__":
    main()
