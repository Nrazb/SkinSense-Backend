from typing import Dict

SKIN_CLASSES = ("normal", "oily", "dry")

# Konsekuen Sugeno orde nol: [oil_control, hydration, gentleness].
# Baris jenis kulit, kolom tingkat sensitivitas (low, medium, high).
CONSEQUENTS = {
    "dry": {
        "low":    (0.25, 0.95, 0.55),
        "medium": (0.25, 0.90, 0.75),
        "high":   (0.20, 0.80, 0.95),
    },
    "normal": {
        "low":    (0.45, 0.35, 0.55),
        "medium": (0.40, 0.35, 0.75),
        "high":   (0.30, 0.40, 0.95),
    },
    "oily": {
        "low":    (0.95, 0.30, 0.55),
        "medium": (0.85, 0.35, 0.75),
        "high":   (0.70, 0.40, 0.95),
    },
}

def _trimf(x: float, a: float, b: float, c: float) -> float:
    if x < a or x > c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return 1.0 if b == a else (x-a)/(b-a)
    return 1.0 if c == b else (c-x)/(c-b)

def sensitivity_memberships(value: float) -> Dict[str, float]:
    """Membership sensitivitas rendah/sedang/tinggi; input 0..100."""
    x = max(0.0, min(100.0, float(value)))
    return {
        "low": max(0.0, min(1.0, (40.0-x)/40.0)) if x <= 40 else 0.0,
        "medium": _trimf(x, 25.0, 50.0, 75.0),
        "high": max(0.0, min(1.0, (x-60.0)/40.0)) if x >= 60 else 0.0,
    }

def calculate_fuzzy_weights(skin_probabilities: dict, sensitivity: float) -> dict:
    probs = {k: float(skin_probabilities.get(k, 0.0)) for k in SKIN_CLASSES}
    if any(v < 0 or v > 1 for v in probs.values()):
        raise ValueError("Probabilitas kelas CNN harus berada pada rentang 0..1.")
    total_p = sum(probs.values())
    if total_p <= 0:
        raise ValueError("Minimal satu probabilitas kelas CNN harus lebih dari 0.")
    probs = {k: v/total_p for k, v in probs.items()}

    sens = sensitivity_memberships(sensitivity)
    numerator = [0.0, 0.0, 0.0]
    denominator = 0.0
    rule_activations = []

    # 3 kelas kulit x 3 himpunan sensitivitas = 9 aturan Sugeno.
    for skin, skin_degree in probs.items():
        for level, sens_degree in sens.items():
            firing = skin_degree * sens_degree  # AND product
            if firing <= 0:
                continue
            z = CONSEQUENTS[skin][level]
            for i in range(3):
                numerator[i] += firing * z[i]
            denominator += firing
            rule_activations.append({
                "skin": skin, "sensitivity": level,
                "firing_strength": round(firing, 6),
                "consequent": list(z),
            })

    if denominator == 0:
        raise ValueError("Tidak ada aturan fuzzy yang aktif. Periksa input sensitivitas.")
    crisp = [v/denominator for v in numerator]
    names = ("oil_control", "hydration", "gentleness")
    raw = dict(zip(names, crisp))
    weight_sum = sum(crisp)
    weights = {k: v/weight_sum for k, v in raw.items()}

    return {
        "normalized_skin_probabilities": probs,
        "sensitivity_memberships": sens,
        "fuzzy_outputs": raw,
        "weights": weights,
        "active_rules": rule_activations,
    }
