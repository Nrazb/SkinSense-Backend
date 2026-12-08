
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from .fuzzy_sugeno import calculate_fuzzy_weights
from .ingredient_matcher import (
    build_ingredient_lookup,
    find_avoided_ingredients,
    normalize_category,
    parse_json_list,
)
from .saw import rank_saw


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RECOMMENDATION_DATA_DIR = PROJECT_ROOT / "dataset" / "processed"

PRODUCTS_PATH = RECOMMENDATION_DATA_DIR / "products_scored.csv"
INGREDIENTS_PATH = RECOMMENDATION_DATA_DIR / "ingredient_scores_cleaned.csv"
TREATMENTS_PATH = RECOMMENDATION_DATA_DIR / "treatment_cleaned.csv"

SKIN_CLASSES = ("dry", "normal", "oily")
CRITERIA = ("oil_control", "hydration", "gentleness")

# Threshold berdasarkan hasil EDA dan product eligibility.
PRODUCT_RULES = {
    "dry": {"hydration": 0.40, "gentleness": 0.85},
    "normal": {"hydration": 0.35, "gentleness": 0.85},
    "oily": {"oil_control": 0.20, "gentleness": 0.85},
}

# Aturan kategori treatment berdasarkan dominant skin type.
TREATMENT_RULES = {
    "dry": {"cleansing", "hydration", "soothing"},
    "normal": {"cleansing", "hydration", "oil_control", "soothing"},
    "oily": {"cleansing", "oil_control", "soothing"},
}


class RecommendationService:
    def __init__(self):
        required_paths = [PRODUCTS_PATH, INGREDIENTS_PATH, TREATMENTS_PATH]

        for path in required_paths:
            if not path.exists():
                raise FileNotFoundError(
                    f"Dataset rekomendasi tidak ditemukan: {path}. "
                    "Jalankan cleaning.py terlebih dahulu."
                )

        self.products = pd.read_csv(PRODUCTS_PATH, keep_default_na=False)
        self.ingredients = pd.read_csv(INGREDIENTS_PATH, keep_default_na=False)
        self.treatments = pd.read_csv(TREATMENTS_PATH, keep_default_na=False)

        self._validate_datasets()
        self.ingredient_lookup, _ = build_ingredient_lookup(self.ingredients)

    def _validate_datasets(self) -> None:
        product_required = {
            "product_id", "name", "brand", "category",
            "ingredients_full", "attention_ingredients", *CRITERIA,
        }
        treatment_required = {
            "treatment_id", "name", "category",
            "description", *CRITERIA,
        }

        missing_products = product_required - set(self.products.columns)
        missing_treatments = treatment_required - set(self.treatments.columns)

        if missing_products:
            raise ValueError(
                f"Kolom products_scored.csv kurang: {sorted(missing_products)}"
            )

        if missing_treatments:
            raise ValueError(
                f"Kolom treatment_cleaned.csv kurang: {sorted(missing_treatments)}"
            )

        for dataset_name, frame in [
            ("products_scored.csv", self.products),
            ("treatment_cleaned.csv", self.treatments),
        ]:
            for column in CRITERIA:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")

            invalid = (
                frame[list(CRITERIA)].isna().any(axis=1)
                | ~frame[list(CRITERIA)].apply(
                    lambda column: column.between(0, 1)
                ).all(axis=1)
            )

            if invalid.any():
                raise ValueError(
                    f"{dataset_name} memiliki {int(invalid.sum())} "
                    "baris dengan skor tidak valid. "
                    "Pastikan semua skor berada pada rentang 0..1."
                )

    @staticmethod
    def _validate_probabilities(probabilities: dict) -> dict:
        if not isinstance(probabilities, dict):
            raise ValueError("skin_probabilities harus berupa dictionary.")

        normalized = {}

        for skin in SKIN_CLASSES:
            try:
                value = float(probabilities[skin])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Probabilitas {skin} tidak valid.")

            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"Probabilitas {skin} harus berupa angka pada rentang 0..1."
                )

            normalized[skin] = value

        total = sum(normalized.values())

        if total <= 0:
            raise ValueError("Total probabilitas harus lebih besar dari 0.")

        return {skin: value / total for skin, value in normalized.items()}

    @staticmethod
    def _get_dominant_skin(probabilities: dict) -> str:
        return max(probabilities, key=probabilities.get)

    @staticmethod
    def _validate_sensitivity(sensitivity: float) -> float:
        if (
            isinstance(sensitivity, bool)
            or not isinstance(sensitivity, (int, float))
            or not math.isfinite(sensitivity)
            or not 0 <= sensitivity <= 100
        ):
            raise ValueError("Sensitivity harus berupa angka pada rentang 0..100.")

        return float(sensitivity)

    @staticmethod
    def _normalize_string_list(values, field_name: str) -> list[str]:
        if values is None:
            return []

        if not isinstance(values, list):
            raise ValueError(f"{field_name} harus berupa list.")

        if any(not isinstance(value, str) for value in values):
            raise ValueError(f"Semua isi {field_name} harus berupa string.")

        return [value.strip() for value in values if value.strip()]

    @staticmethod
    def _validate_weights(weights: dict) -> dict:
        if not isinstance(weights, dict):
            raise ValueError("Bobot Fuzzy Sugeno harus berupa dictionary.")

        normalized = {}

        for criterion in CRITERIA:
            try:
                value = float(weights[criterion])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Bobot {criterion} tidak valid.")

            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"Bobot {criterion} harus berupa angka valid dan tidak negatif."
                )

            normalized[criterion] = value

        total = sum(normalized.values())

        if total <= 0:
            raise ValueError("Total bobot Fuzzy Sugeno harus lebih besar dari 0.")

        return {key: value / total for key, value in normalized.items()}

    def _filter_products(
        self,
        skin_type: str,
        allergies: list[str],
        avoided_ingredients: list[str],
        categories: list[str],
    ) -> list[dict]:
        rules = PRODUCT_RULES[skin_type]
        avoided_terms = [*allergies, *avoided_ingredients]

        normalized_categories = {
            normalize_category(category)
            for category in categories
            if normalize_category(category)
        }

        alternatives = []

        for _, row in self.products.iterrows():
            scores = {criterion: row[criterion] for criterion in CRITERIA}

            if any(pd.isna(value) for value in scores.values()):
                continue

            meets_rule = all(
                float(scores[criterion]) >= threshold
                for criterion, threshold in rules.items()
            )

            if not meets_rule:
                continue

            category = normalize_category(row["category"])

            if normalized_categories and category not in normalized_categories:
                continue

            if avoided_terms:
                actual_avoids = find_avoided_ingredients(
                    row["ingredients_full"],
                    avoided_terms,
                    self.ingredient_lookup,
                )

                if actual_avoids:
                    continue

            alternatives.append({
                "product_id": str(row["product_id"]),
                "name": str(row["name"]),
                "brand": str(row["brand"]),
                "category": str(row["category"]),
                **{
                    criterion: float(scores[criterion])
                    for criterion in CRITERIA
                },
                "attention_ingredients": parse_json_list(
                    row["attention_ingredients"]
                ),
            })

        return alternatives

    def _rank_products(
        self,
        skin_type: str,
        weights: dict,
        allergies: list[str],
        avoided_ingredients: list[str],
        categories: list[str],
        top_n: int,
    ) -> list[dict]:
        alternatives = self._filter_products(
            skin_type=skin_type,
            allergies=allergies,
            avoided_ingredients=avoided_ingredients,
            categories=categories,
        )

        if not alternatives:
            return []

        ranked = rank_saw(alternatives, weights, top_n=top_n)

        return [
            {
                "rank": item["rank"],
                "product_id": item["product_id"],
                "name": item["name"],
                "brand": item["brand"],
                "category": item["category"],
                "score": item["saw_score"],
                "attention_ingredients": item["attention_ingredients"],
            }
            for item in ranked
        ]

    def _filter_treatments(self, skin_type: str) -> list[dict]:
        allowed_categories = TREATMENT_RULES[skin_type]
        alternatives = []

        for _, row in self.treatments.iterrows():
            category = normalize_category(row["category"])

            if category not in allowed_categories:
                continue

            scores = {criterion: row[criterion] for criterion in CRITERIA}

            if any(pd.isna(value) for value in scores.values()):
                continue

            alternatives.append({
                "treatment_id": str(row["treatment_id"]),
                "name": str(row["name"]),
                "category": category,
                "description": str(row["description"]),
                **{
                    criterion: float(scores[criterion])
                    for criterion in CRITERIA
                },
            })

        return alternatives

    def _rank_treatment(self, skin_type: str, weights: dict) -> list[dict]:
        alternatives = self._filter_treatments(skin_type)

        if not alternatives:
            return []

        ranked = rank_saw(alternatives, weights, top_n=1)

        return [
            {
                "rank": item["rank"],
                "treatment_id": item["treatment_id"],
                "name": item["name"],
                "category": item["category"],
                "description": item["description"],
                "score": item["saw_score"],
            }
            for item in ranked[:1]
        ]

    def recommend_all(
        self,
        skin_probabilities: dict,
        sensitivity: float = 50,
        allergies: list[str] | None = None,
        avoided_ingredients: list[str] | None = None,
        categories: list[str] | None = None,
        top_n: int = 10,
    ) -> dict:
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n harus berupa bilangan bulat minimal 1.")

        probabilities = self._validate_probabilities(skin_probabilities)
        sensitivity = self._validate_sensitivity(sensitivity)

        allergies = self._normalize_string_list(allergies, "allergies")
        avoided_ingredients = self._normalize_string_list(
            avoided_ingredients, "avoided_ingredients"
        )
        categories = self._normalize_string_list(categories, "categories")

        skin_type = self._get_dominant_skin(probabilities)

        fuzzy = calculate_fuzzy_weights(probabilities, sensitivity)
        weights = self._validate_weights(fuzzy["weights"])

        products = self._rank_products(
            skin_type=skin_type,
            weights=weights,
            allergies=allergies,
            avoided_ingredients=avoided_ingredients,
            categories=categories,
            top_n=top_n,
        )

        treatments = self._rank_treatment(
            skin_type=skin_type,
            weights=weights,
        )

        return {
            "skin_type": skin_type,
            "skin_probabilities": probabilities,
            "weights": weights,
            "products": products,
            "treatments": treatments,
        }
