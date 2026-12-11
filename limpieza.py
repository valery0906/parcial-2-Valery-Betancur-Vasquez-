from pathlib import Path
import argparse
import json
import re

import pandas as pd


NULL_TOKENS = {"", "-", "n/a", "na", "sin dato", "null", "none"}


def clean_text(value):
    if pd.isna(value):
        return pd.NA

    text = str(value).strip()
    if text.lower() in NULL_TOKENS:
        return pd.NA

    try:
        text = text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    return " ".join(text.split()).title()


def clean_decimal(value):
    if pd.isna(value):
        return pd.NA

    text = str(value).strip().lower()
    if text in NULL_TOKENS:
        return pd.NA

    text = text.replace(" ", "")
    if "," in text:
        text = text.replace(".", "").replace(",", ".")

    text = re.sub(r"[^0-9.+-]", "", text)
    if not text:
        return pd.NA

    try:
        return float(text)
    except ValueError:
        return pd.NA


def clean_strength(value):
    if pd.isna(value):
        return pd.NA

    text = str(value).strip().lower()
    if text in NULL_TOKENS:
        return pd.NA

    number = re.search(r"[-+]?[0-9]+(?:[.,][0-9]+)?", text)
    if not number:
        return pd.NA

    result = clean_decimal(number.group(0))
    if "psi" in text:
        return round(float(result) * 0.006894757, 3)
    return result


def clean_date(value):
    if pd.isna(value):
        return pd.NaT

    text = str(value).strip()
    if text.lower() in NULL_TOKENS:
        return pd.NaT

    parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    if pd.isna(parsed):
        parsed = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    return parsed


def clean_dataset(input_path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(input_path, encoding="latin1")
    original_rows = len(df)

    df.columns = df.columns.str.strip()
    df.columns = [
        "id_ensayo",
        "proyecto",
        "elemento",
        "proveedor",
        "resistencia_diseno_mpa",
        "fecha_vaciado",
        "edad_dias",
        "diametro_mm",
        "carga_kn",
        "asentamiento_cm",
        "temperatura_c",
        "laboratorista",
    ]

    for column in ["proyecto", "elemento", "proveedor", "laboratorista"]:
        df[column] = df[column].map(clean_text)

    df["id_ensayo"] = df["id_ensayo"].astype("string").str.strip().str.upper()
    df["fecha_vaciado"] = df["fecha_vaciado"].map(clean_date)
    df["resistencia_diseno_mpa"] = df["resistencia_diseno_mpa"].map(clean_strength)

    numeric_columns = ["edad_dias", "diametro_mm", "carga_kn", "asentamiento_cm", "temperatura_c"]
    for column in numeric_columns:
        df[column] = df[column].map(clean_decimal)
        df[column] = pd.to_numeric(df[column], errors="coerce")

    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    duplicate_ids = int(df["id_ensayo"].duplicated().sum())
    df = df.drop_duplicates(subset="id_ensayo", keep="first").copy()

    range_limits = {
        "edad_dias": (1, 90),
        "diametro_mm": (10, 300),
        "carga_kn": (0, 2000),
        "asentamiento_cm": (0, 50),
        "temperatura_c": (-10, 60),
        "resistencia_diseno_mpa": (1, 100),
    }

    outliers = {}
    for column, (minimum, maximum) in range_limits.items():
        mask = df[column].notna() & ((df[column] < minimum) | (df[column] > maximum))
        outliers[column] = int(mask.sum())
        df.loc[mask, column] = pd.NA

    report = {
        "filas_originales": original_rows,
        "filas_limpias": len(df),
        "filas_duplicadas_eliminadas": duplicate_rows,
        "ids_duplicados_eliminados": duplicate_ids,
        "valores_nulos_por_columna": df.isna().sum().astype(int).to_dict(),
        "valores_imposibles_convertidos_a_nulo": outliers,
    }
    return df, report


def main():
    parser = argparse.ArgumentParser(description="Limpiar el dataset de ensayos de concreto")
    parser.add_argument("input", nargs="?", default=r"C:\Users\sala302\Downloads\dataset.csv")
    parser.add_argument("-o", "--output", default="data/dataset_limpio.csv")
    parser.add_argument("-r", "--report", default="data/reporte_limpieza.json")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    report_path = Path(args.report)

    df, report = clean_dataset(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Archivo limpio: {output_path.resolve()}")


if __name__ == "__main__":
    main()
