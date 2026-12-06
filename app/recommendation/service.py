from pathlib import Path
import pandas as pd
from .fuzzy_sugeno import calculate_fuzzy_weights
from .ingredient_matcher import build_ingredient_lookup, score_product_ingredients
from .saw import rank_saw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRODUCTS_PATH = PROJECT_ROOT / "dataset" / "products_raw.csv"
INGREDIENTS_PATH = PROJECT_ROOT / "dataset" / "ingredient_scores.csv"
TREATMENTS_PATH = PROJECT_ROOT / "dataset" / "treatment_seed.csv"

class RecommendationService:
    def __init__(self):
        self.products = pd.read_csv(PRODUCTS_PATH).fillna("")
        self.ingredient_scores = pd.read_csv(INGREDIENTS_PATH).fillna("")
        self.lookup = build_ingredient_lookup(self.ingredient_scores)
        self.treatments = pd.read_csv(TREATMENTS_PATH).fillna("") if TREATMENTS_PATH.exists() else pd.DataFrame()

    @staticmethod
    def _contains_any_avoidance(ingredients: str, terms: list[str]) -> list[str]:
        text = str(ingredients).lower()
        return [term for term in terms if term and term.lower() in text]

    def recommend_products(
        self, skin_probabilities: dict, sensitivity: float,
        allergies: list[str] | None = None,
        avoided_ingredients: list[str] | None = None,
        categories: list[str] | None = None,
        top_n: int = 10, min_coverage: float = 0.30,
    ) -> dict:
        fuzzy = calculate_fuzzy_weights(skin_probabilities, sensitivity)
        allergies = allergies or []
        avoided_ingredients = avoided_ingredients or []
        categories = [x.lower() for x in (categories or [])]

        candidates = []
        for _, row in self.products.iterrows():
            ingredients = str(row.get("ingredients_full", ""))
            if self._contains_any_avoidance(ingredients, allergies + avoided_ingredients):
                continue
            category = str(row.get("category", "")).lower()
            if categories and category not in categories:
                continue

            scored = score_product_ingredients(ingredients, self.lookup)
            if scored["ingredient_coverage"] < min_coverage:
                continue
            if scored["oil_control_score"] is None:
                continue

            candidates.append({
                "product_id": str(row.get("product_id", "")),
                "name": str(row.get("name", "")),
                "brand": str(row.get("brand", "")),
                "category": str(row.get("category", "")),
                "verified": str(row.get("verified", "")).lower() == "true",
                "oil_control": scored["oil_control_score"],
                "hydration": scored["hydration_score"],
                "gentleness": scored["gentleness_score"],
                "ingredient_coverage": scored["ingredient_coverage"],
                "matched_ingredients": scored["matched_ingredients"],
                "total_ingredients": scored["total_ingredients"],
                "attention_ingredients": scored["attention_ingredients"],
            })

        ranked = rank_saw(candidates, fuzzy["weights"], top_n)
        return {
            "weights": fuzzy["weights"],
            "fuzzy": fuzzy,
            "total_candidates_after_filter": len(candidates),
            "recommendations": ranked,
        }

    def recommend_treatments(self, skin_probabilities: dict, sensitivity: float, top_n: int = 10) -> dict:
        fuzzy = calculate_fuzzy_weights(skin_probabilities, sensitivity)
        if self.treatments.empty:
            return {
                "weights": fuzzy["weights"],
                "fuzzy": fuzzy,
                "total_candidates": 0,
                "recommendations": [],
                "message": "Dataset treatment_seed.csv belum diisi.",
            }

        required = {"treatment_id", "name", "category", "oil_control", "hydration", "gentleness"}
        missing = required - set(self.treatments.columns)
        if missing:
            raise ValueError(f"Kolom treatment_seed.csv kurang: {sorted(missing)}")

        alternatives = []
        for _, row in self.treatments.iterrows():
            alternatives.append({
                "treatment_id": str(row["treatment_id"]),
                "name": str(row["name"]),
                "category": str(row["category"]),
                "description": str(row.get("description", "")),
                "oil_control": float(row["oil_control"]),
                "hydration": float(row["hydration"]),
                "gentleness": float(row["gentleness"]),
            })
        ranked = rank_saw(alternatives, fuzzy["weights"], top_n)
        return {
            "weights": fuzzy["weights"],
            "fuzzy": fuzzy,
            "total_candidates": len(alternatives),
            "recommendations": ranked,
        }
