
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "dataset" / "raw"
PROCESSED = ROOT / "dataset" / "processed"
OUT = ROOT / "training" / "outputs" / "recommendation"

CRITERIA = [
    "oil_control",
    "hydration",
    "gentleness",
]

PRODUCT_RULES = {
    "dry": {
        "hydration": 0.40,
        "gentleness": 0.85,
    },
    "normal": {
        "hydration": 0.35,
        "gentleness": 0.85,
    },
    "oily": {
        "oil_control": 0.20,
        "gentleness": 0.85,
    },
}


def analyze_product_eligibility(products):
    results = []

    for skin_type, rules in PRODUCT_RULES.items():
        mask = pd.Series(True, index=products.index)

        for criterion, threshold in rules.items():
            mask &= products[criterion] >= threshold

        eligible = products[mask]

        results.append({
            "skin_type": skin_type,
            "total_products": len(products),
            "eligible_products": len(eligible),
            "excluded_products": len(products) - len(eligible),
            "eligibility_percentage": round(
                len(eligible) / len(products) * 100, 2
            ) if len(products) else 0,
        })

    return pd.DataFrame(results)


def read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {path}. "
            "Jalankan cleaning.py terlebih dahulu."
        )

    return pd.read_csv(
        path,
        keep_default_na=False,
    )


def count_missing(series: pd.Series) -> int:
    values = series.astype(str).str.strip()

    missing_values = {
        "",
        "nan",
        "none",
        "null",
        "n/a",
        "na",
    }

    return int(
        values.str.lower().isin(
            missing_values
        ).sum()
    )


def save_bar_chart(
    frame: pd.DataFrame,
    category_column: str,
    count_column: str,
    title: str,
    output_path: Path,
) -> None:
    if frame.empty:
        return

    plt.figure(figsize=(9, 5))

    plt.bar(
        frame[category_column],
        frame[count_column],
    )

    plt.xticks(
        rotation=35,
        ha="right",
    )

    plt.title(title)
    plt.xlabel(category_column)
    plt.ylabel(count_column)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_files = {
        "products_raw": read(
            RAW / "products_raw.csv"
        ),
        "ingredient_scores_raw": read(
            RAW / "ingredient_scores.csv"
        ),
        "treatments_raw": read(
            RAW / "treatment_seed.csv"
        ),
    }

    products = read(
        PROCESSED / "products_scored.csv"
    )

    products_clean = read(
        PROCESSED / "products_cleaned.csv"
    )

    ingredients = read(
        PROCESSED / "ingredient_scores_cleaned.csv"
    )

    treatments = read(
        PROCESSED / "treatment_cleaned.csv"
    )

    # Konversi skor menjadi numerik
    for column in CRITERIA:
        products[column] = pd.to_numeric(
            products[column],
            errors="coerce",
        )

    # Analisis eligibility produk per jenis kulit
    eligibility = analyze_product_eligibility(
        products.dropna(subset=CRITERIA)
    )

    eligibility.to_csv(
        OUT / "product_eligibility_by_skin.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nProduct Eligibility:")
    print(eligibility.to_string(index=False))

    missing_rows = []

    for dataset_name, frame in raw_files.items():
        for column in frame.columns:
            missing_count = count_missing(
                frame[column]
            )

            missing_percent = (
                missing_count / len(frame) * 100
                if len(frame)
                else 0
            )

            missing_rows.append(
                {
                    "dataset": dataset_name,
                    "column": column,
                    "missing_count": missing_count,
                    "missing_percent": missing_percent,
                }
            )

    missing_summary = pd.DataFrame(
        missing_rows
    )

    missing_summary.to_csv(
        OUT / "missing_values_before.csv",
        index=False,
        encoding="utf-8-sig",
    )

    category_counts = (
        products["category"]
        .value_counts()
        .rename_axis("category")
        .reset_index(name="product_count")
    )

    category_counts.to_csv(
        OUT / "category_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_bar_chart(
        category_counts,
        "category",
        "product_count",
        "Distribusi Kategori Produk Siap Rekomendasi",
        OUT / "category_distribution.png",
    )

    coverage = pd.to_numeric(
        products["ingredient_coverage"],
        errors="coerce",
    )

    coverage_summary = {
        "products_cleaned": len(products_clean),
        "products_scored": len(products),
        "excluded_after_scoring": (
            len(products_clean) - len(products)
        ),
        "coverage_min": (
            float(coverage.min())
            if coverage.notna().any()
            else None
        ),
        "coverage_mean": (
            float(coverage.mean())
            if coverage.notna().any()
            else None
        ),
        "coverage_median": (
            float(coverage.median())
            if coverage.notna().any()
            else None
        ),
        "coverage_max": (
            float(coverage.max())
            if coverage.notna().any()
            else None
        ),
    }

    pd.DataFrame(
        [coverage_summary]
    ).to_csv(
        OUT / "ingredient_coverage_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for column in CRITERIA:
        products[column] = pd.to_numeric(
            products[column],
            errors="coerce",
        )

    score_summary = (
        products[CRITERIA]
        .describe()
        .T
        .reset_index()
        .rename(
            columns={"index": "criterion"}
        )
    )

    score_summary.to_csv(
        OUT / "score_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if len(products):
        score_data = [
            products[column].dropna()
            for column in CRITERIA
        ]

        plt.figure(figsize=(8, 5))

        plt.boxplot(
            score_data,
            labels=CRITERIA,
        )

        plt.title("Distribusi Skor Kriteria Produk")
        plt.ylabel("Skor (0-1)")

        plt.tight_layout()

        plt.savefig(
            OUT / "criteria_score_boxplot.png",
            dpi=160,
        )

        plt.close()

        plt.figure(figsize=(8, 5))

        plt.hist(
            coverage.dropna(),
            bins=20,
            edgecolor="black",
        )

        plt.title("Distribusi Ingredient Coverage")
        plt.xlabel("Coverage")
        plt.ylabel("Jumlah produk")

        plt.tight_layout()

        plt.savefig(
            OUT / "ingredient_coverage_distribution.png",
            dpi=160,
        )

        plt.close()

    duplicate_summary = pd.DataFrame(
        [
            {
                "dataset": "products_scored",
                "rows": len(products),
                "duplicate_id": int(
                    products.duplicated(
                        "product_id"
                    ).sum()
                ),
            },
            {
                "dataset": "ingredient_scores_cleaned",
                "rows": len(ingredients),
                "duplicate_name": int(
                    ingredients["ingredient"]
                    .astype(str)
                    .str.lower()
                    .duplicated()
                    .sum()
                ),
            },
            {
                "dataset": "treatment_cleaned",
                "rows": len(treatments),
                "duplicate_id": int(
                    treatments.duplicated(
                        "treatment_id"
                    ).sum()
                ),
            },
        ]
    )

    duplicate_summary.to_csv(
        OUT / "duplicate_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report = {
        "dataset_rows": {
            "products_cleaned": len(products_clean),
            "products_scored": len(products),
            "ingredient_scores_cleaned": len(ingredients),
            "treatment_cleaned": len(treatments),
        },
        "category_distribution": dict(
            zip(
                category_counts["category"],
                category_counts["product_count"].astype(int),
            )
        ),
        "coverage": {
            "mean": coverage_summary["coverage_mean"],
            "min": coverage_summary["coverage_min"],
            "max": coverage_summary["coverage_max"],
        },
        "score_summary": score_summary.to_dict(
            orient="records"
        ),
        "notes": [
            "EDA dilakukan pada data mentah "
            "dan dataset hasil cleaning.",
            "Skor ingredient bukan bukti keamanan "
            "klinis atau jaminan kecocokan produk.",
        ],
    }

    report_path = OUT / "eda_report.json"

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"EDA selesai. Output: {OUT}"
    )


if __name__ == "__main__":
    main()
