
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "training" / "outputs" / "eda"


def clean_text(df, columns):
    for col in columns:
        df[col] = df[col].fillna("").astype(str).str.strip()
    return df


def validate_scores(df, columns):
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not df[col].between(0, 1).all():
            raise ValueError(f"Skor {col} di luar rentang 0-1")
    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {
        "products_cleaned.csv": "products_raw.csv",
        "ingredient_scores_cleaned.csv": "ingredient_scores.csv",
        "treatment_seed_cleaned.csv": "treatment_seed.csv",
    }

    reports = []

    for output_name, input_name in datasets.items():
        df = pd.read_csv(RAW_DIR / input_name)
        before_rows = len(df)

        if input_name == "products_raw.csv":
            text_cols = df.select_dtypes(include=["object", "str"]).columns
            df = clean_text(df, text_cols)

            required = [
                "product_id", "name", "brand",
                "category", "ingredients_full"
            ]

            for col in required:
                if df[col].isna().any() or df[col].eq("").any():
                    raise ValueError(f"Kolom wajib kosong: {col}")

            # Jangan menghapus produk secara otomatis.
            if df["product_id"].duplicated().any():
                raise ValueError("Ditemukan product_id duplikat")

        elif input_name == "ingredient_scores.csv":
            df = clean_text(df, ["ingredient", "aliases", "sumber"])
            df = validate_scores(
                df, ["oil_control", "hydration", "gentleness"]
            )

            df["attention"] = pd.to_numeric(
                df["attention"], errors="raise"
            )

            if not df["attention"].isin([0, 1]).all():
                raise ValueError("Nilai attention harus 0 atau 1")

            if df["ingredient"].eq("").any():
                raise ValueError("Nama ingredient kosong")

            if df["ingredient"].duplicated().any():
                raise ValueError("Ingredient duplikat ditemukan")

        else:
            df = clean_text(
                df, ["treatment_id", "name", "category", "description"]
            )
            df = validate_scores(
                df, ["oil_control", "hydration", "gentleness"]
            )

            if df["treatment_id"].duplicated().any():
                raise ValueError("Treatment ID duplikat ditemukan")

        output_path = OUTPUT_DIR / output_name
        df.to_csv(output_path, index=False)

        reports.append({
            "file": output_name,
            "rows_before": before_rows,
            "rows_after": len(df),
            "rows_removed": before_rows - len(df),
            "columns": len(df.columns),
            "missing_values": int(df.isna().sum().sum()),
        })

        print(f"Berhasil: {output_name} ({len(df)} baris)")

    report = pd.DataFrame(reports)
    report.to_csv(REPORT_DIR / "cleaning_report.csv", index=False)

    print("\n=== CLEANING REPORT ===")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
