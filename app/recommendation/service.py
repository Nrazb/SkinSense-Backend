
from pathlib import Path
import ast
import pandas as pd

from .fuzzy_sugeno import calculate_fuzzy_weights
from .saw import rank_saw


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

PRODUCTS_PATH = DATA_DIR / "products_cleaned.csv"
SCORED_PATH = DATA_DIR / "products_scored.csv"
TREATMENTS_PATH = DATA_DIR / "treatment_seed_cleaned.csv"


class RecommendationService:
    def __init__(self):
        # Pastikan file tersedia
        for path in [PRODUCTS_PATH, SCORED_PATH]:
            if not path.exists():
                raise FileNotFoundError(f"File tidak ditemukan: {path}")

        # Baca data produk hasil cleaning
        products = pd.read_csv(PRODUCTS_PATH).fillna("")

        # Baca hasil scoring ingredient
        scored = pd.read_csv(SCORED_PATH)

        # Validasi ID produk
        if products["product_id"].duplicated().any():
            raise ValueError("product_id duplikat pada products_cleaned.csv")

        if scored["product_id"].duplicated().any():
            raise ValueError("product_id duplikat pada products_scored.csv")

        # Kolom yang dibutuhkan dari hasil scoring
        score_columns = [
            "product_id",
            "oil_control_score",
            "hydration_score",
            "gentleness_score",
            "ingredient_coverage",
            "matched_ingredients",
            "total_ingredients",
            "attention_ingredients",
        ]

        missing = set(score_columns) - set(scored.columns)
        if missing:
            raise ValueError(
                f"Kolom products_scored.csv kurang: {sorted(missing)}"
            )

        # Gabungkan data produk dan hasil scoring
        self.products = products.merge(
            scored[score_columns],
            on="product_id",
            how="inner",
            validate="one_to_one",
        )

        if len(self.products) != len(products):
            raise ValueError(
                "Jumlah produk tidak cocok setelah penggabungan data."
            )

        # Pastikan kolom skor numerik
        numeric_columns = [
            "oil_control_score",
            "hydration_score",
            "gentleness_score",
            "ingredient_coverage",
            "matched_ingredients",
            "total_ingredients",
        ]

        for col in numeric_columns:
            self.products[col] = pd.to_numeric(
                self.products[col], errors="coerce"
            )

        # Baca dataset treatment hasil cleaning
        if TREATMENTS_PATH.exists():
            self.treatments = pd.read_csv(TREATMENTS_PATH).fillna("")
        else:
            self.treatments = pd.DataFrame()

    @staticmethod
    def _contains_any_avoidance(
        ingredients: str,
        terms: list[str]
    ) -> list[str]:
        text = str(ingredients).lower()
        return [
            term for term in terms
            if term and term.lower() in text
        ]

    @staticmethod
    def _parse_list(value) -> list:
        if isinstance(value, list):
            return value

        if not isinstance(value, str) or not value.strip():
            return []

        try:
            result = ast.literal_eval(value)
            return result if isinstance(result, list) else []
        except (ValueError, SyntaxError):
            return []

    def recommend_products(
        self,
        skin_probabilities: dict,
        sensitivity: float,
        allergies: list[str] | None = None,
        avoided_ingredients: list[str] | None = None,
        categories: list[str] | None = None,
        top_n: int = 10,
        min_coverage: float = 0.30,
    ) -> dict:

        fuzzy = calculate_fuzzy_weights(
            skin_probabilities, sensitivity
        )

        allergies = allergies or []
        avoided_ingredients = avoided_ingredients or []
        categories = [
            x.lower() for x in (categories or [])
        ]

        candidates = []

        for _, row in self.products.iterrows():
            ingredients = str(row.get("ingredients_full", ""))

            # Filter alergi dan ingredient yang dihindari
            if self._contains_any_avoidance(
                ingredients,
                allergies + avoided_ingredients
            ):
                continue

            category = str(row.get("category", "")).lower()

            if categories and category not in categories:
                continue

            coverage = row["ingredient_coverage"]

            if pd.isna(coverage) or coverage < min_coverage:
                continue

            oil = row["oil_control_score"]
            hydration = row["hydration_score"]
            gentleness = row["gentleness_score"]

            if any(pd.isna(x) for x in [oil, hydration, gentleness]):
                continue

            verified_value = row.get("verified", False)
            verified = (
                verified_value is True
                or str(verified_value).lower() == "true"
            )

            candidates.append({
                "product_id": str(row["product_id"]),
                "name": str(row["name"]),
                "brand": str(row["brand"]),
                "category": str(row["category"]),
                "verified": verified,
                "oil_control": float(oil),
                "hydration": float(hydration),
                "gentleness": float(gentleness),
                "ingredient_coverage": float(coverage),
                "matched_ingredients": int(row["matched_ingredients"]),
                "total_ingredients": int(row["total_ingredients"]),
                "attention_ingredients": self._parse_list(
                    row["attention_ingredients"]
                ),
            })

        ranked = rank_saw(
            candidates,
            fuzzy["weights"],
            top_n
        )

        return {
            "weights": fuzzy["weights"],
            "fuzzy": fuzzy,
            "total_candidates_after_filter": len(candidates),
            "recommendations": ranked,
        }

    def recommend_treatments(
        self,
        skin_probabilities: dict,
        sensitivity: float,
        top_n: int = 10,
    ) -> dict:

        fuzzy = calculate_fuzzy_weights(
            skin_probabilities, sensitivity
        )

        if self.treatments.empty:
            return {
                "weights": fuzzy["weights"],
                "fuzzy": fuzzy,
                "total_candidates": 0,
                "recommendations": [],
                "message": "Dataset treatment_seed.csv belum diisi.",
            }

        required = {
            "treatment_id",
            "name",
            "category",
            "oil_control",
            "hydration",
            "gentleness",
        }

        missing = required - set(self.treatments.columns)

        if missing:
            raise ValueError(
                f"Kolom treatment_seed.csv kurang: {sorted(missing)}"
            )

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

        ranked = rank_saw(
            alternatives,
            fuzzy["weights"],
            top_n
        )

        return {
            "weights": fuzzy["weights"],
            "fuzzy": fuzzy,
            "total_candidates": len(alternatives),
            "recommendations": ranked,
        }
