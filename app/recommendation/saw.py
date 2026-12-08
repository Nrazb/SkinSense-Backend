from __future__ import annotations
import math

CRITERIA = ("oil_control", "hydration", "gentleness")


def rank_saw(alternatives: list[dict], weights: dict, top_n: int = 10) -> list[dict]:
    if not isinstance(top_n, int) or not 1 <= top_n <= 100:
        raise ValueError("top_n harus berada pada rentang 1..100.")
    if not alternatives:
        return []

    weight_values = {}
    for key in CRITERIA:
        if key not in weights:
            raise ValueError(f"Bobot kriteria '{key}' tidak tersedia.")
        value = float(weights[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Bobot '{key}' harus berupa angka non-negatif yang valid.")
        weight_values[key] = value
    total_weight = sum(weight_values.values())
    if total_weight <= 0:
        raise ValueError("Total bobot SAW harus lebih besar dari nol.")
    weight_values = {key: value / total_weight for key, value in weight_values.items()}

    maxima = {key: 0.0 for key in CRITERIA}
    prepared = []
    for index, alternative in enumerate(alternatives):
        values = {}
        for key in CRITERIA:
            if key not in alternative or alternative[key] is None:
                raise ValueError(f"Alternatif ke-{index + 1} tidak memiliki skor '{key}'.")
            value = float(alternative[key])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Skor '{key}' harus berada pada rentang 0..1.")
            values[key] = value
            maxima[key] = max(maxima[key], value)
        prepared.append((alternative, values))

    ranked = []
    for alternative, values in prepared:
        normalized = {
            key: (values[key] / maxima[key] if maxima[key] > 0 else 0.0)
            for key in CRITERIA
        }
        score = sum(weight_values[key] * normalized[key] for key in CRITERIA)
        item = dict(alternative)
        item["saw_score"] = round(score, 8)
        ranked.append(item)

    ranked.sort(key=lambda item: item["saw_score"], reverse=True)
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    return ranked[:top_n]
