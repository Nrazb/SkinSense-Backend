from typing import Iterable

CRITERIA = ("oil_control", "hydration", "gentleness")

def rank_saw(alternatives: list[dict], weights: dict, top_n: int = 10) -> list[dict]:
    if not alternatives:
        return []
    weight_values = {k: float(weights[k]) for k in CRITERIA}
    total_w = sum(weight_values.values())
    if total_w <= 0:
        raise ValueError("Total bobot SAW harus lebih besar dari nol.")
    weight_values = {k: v/total_w for k, v in weight_values.items()}

    maxima = {}
    for criterion in CRITERIA:
        values = [float(a[criterion]) for a in alternatives if a.get(criterion) is not None]
        maxima[criterion] = max(values) if values else 0.0

    ranked = []
    for alternative in alternatives:
        normalized = {}
        score = 0.0
        valid = True
        for criterion in CRITERIA:
            value = alternative.get(criterion)
            maximum = maxima[criterion]
            if value is None or maximum <= 0:
                valid = False
                break
            normalized[criterion] = float(value)/maximum
            score += weight_values[criterion] * normalized[criterion]
        if not valid:
            continue
        item = dict(alternative)
        item["normalized_scores"] = normalized
        item["saw_score"] = score
        ranked.append(item)

    ranked.sort(key=lambda x: x["saw_score"], reverse=True)
    for index, item in enumerate(ranked, start=1):
        item["rank"] = index
    return ranked[:max(1, int(top_n))]
