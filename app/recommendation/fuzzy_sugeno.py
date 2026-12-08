from __future__ import annotations
import math

SKIN_CLASSES = ("dry", "normal", "oily")
CRITERIA = ("oil_control", "hydration", "gentleness")

CONSEQUENTS = {
    "dry": {"low": (0.25, 0.95, 0.55), "medium": (0.25, 0.90, 0.75), "high": (0.20, 0.80, 0.95)},
    "normal": {"low": (0.45, 0.35, 0.55), "medium": (0.40, 0.35, 0.75), "high": (0.30, 0.40, 0.95)},
    "oily": {"low": (0.95, 0.30, 0.55), "medium": (0.85, 0.35, 0.75), "high": (0.70, 0.40, 0.95)},
}


def _trimf(x: float, a: float, b: float, c: float) -> float:
    if x < a or x > c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return 1.0 if b == a else (x - a) / (b - a)
    return 1.0 if c == b else (c - x) / (c - b)


def sensitivity_memberships(value: float) -> dict[str, float]:
    x = float(value)
    if not math.isfinite(x) or not 0 <= x <= 100:
        raise ValueError("Sensitivitas harus berada pada rentang 0..100.")
    return {
        "low": max(0.0, min(1.0, (40.0 - x) / 40.0)) if x <= 40 else 0.0,
        "medium": _trimf(x, 25.0, 50.0, 75.0),
        "high": max(0.0, min(1.0, (x - 60.0) / 40.0)) if x >= 60 else 0.0,
    }


def calculate_fuzzy_weights(skin_probabilities: dict, sensitivity: float) -> dict:
    if not isinstance(skin_probabilities, dict):
        raise ValueError("Probabilitas kulit harus berupa dictionary.")
    unknown = set(skin_probabilities) - set(SKIN_CLASSES)
    if unknown:
        raise ValueError(f"Kelas kulit tidak dikenal: {sorted(unknown)}")

    probs = {}
    for name in SKIN_CLASSES:
        value = float(skin_probabilities.get(name, 0.0))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Probabilitas kelas CNN harus berada pada rentang 0..1.")
        probs[name] = value
    total = sum(probs.values())
    if total <= 0:
        raise ValueError("Minimal satu probabilitas kelas CNN harus lebih dari 0.")
    probs = {key: value / total for key, value in probs.items()}

    memberships = sensitivity_memberships(sensitivity)
    numerator = [0.0, 0.0, 0.0]
    denominator = 0.0
    activations = []
    for skin, skin_degree in probs.items():
        for level, sensitivity_degree in memberships.items():
            firing = skin_degree * sensitivity_degree
            if firing <= 0:
                continue
            consequent = CONSEQUENTS[skin][level]
            for index in range(3):
                numerator[index] += firing * consequent[index]
            denominator += firing
            activations.append({"skin": skin, "sensitivity": level, "firing_strength": round(firing, 6)})

    if denominator <= 0:
        raise ValueError("Tidak ada aturan fuzzy yang aktif.")
    outputs = [value / denominator for value in numerator]
    output_sum = sum(outputs)
    if output_sum <= 0:
        raise ValueError("Hasil fuzzy tidak dapat dinormalisasi.")
    weights = {name: value / output_sum for name, value in zip(CRITERIA, outputs)}
    return {
        "normalized_skin_probabilities": probs,
        "sensitivity_memberships": memberships,
        "fuzzy_outputs": dict(zip(CRITERIA, outputs)),
        "weights": weights,
        "active_rules": activations,
    }
