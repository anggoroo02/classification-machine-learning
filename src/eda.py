from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Train.csv"
REPORT_PATH = BASE_DIR / "reports"

REPORT_PATH.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

# data inspection =====================================
print("="*60)
print("INFO")
print("="*60)

print(df.info())

print("="*60)
print("DESCRIBE")
print("="*60)

print(df.describe())

print("="*60)
print("MISSING VALUE")
print("="*60)

print(df.isna().sum())

print("="*60)
print("DUPLICATE")
print("="*60)

print(df.duplicated().sum())

# Audit Tipe Data =====================================
print("=" * 60)
print("DATA TYPE VALIDATION")
print("=" * 60)

for col in df.columns:
    print(f"{col:25} -> {df[col].dtype}")

# Audit Nilai Kategorikal =====================================
print("=" * 60)
print("UNIQUE VALUES")
print("=" * 60)

categorical_columns = [
    "Warehouse_block",
    "Mode_of_Shipment",
    "Product_importance",
    "Gender"
]

for col in categorical_columns:
    print(f"\n{col}")
    print(df[col].unique())

# # Audit Spasi Tersembunyi =====================================
print("=" * 60)
print("WHITESPACE CHECK")
print("=" * 60)

for col in categorical_columns:
    different = (
        df[col].astype(str)
              !=
        df[col].astype(str).str.strip()
    ).sum()

    print(col, ":", different)

# Audit Nilai Numerik (Range Validation) =====================================
print("=" * 60)
print("NUMERIC RANGE VALIDATION")
print("=" * 60)

checks = {
    "Customer_care_calls": (2, 7),
    "Customer_rating": (1, 5),
    "Prior_purchases": (0, None),
    "Discount_offered": (0, 100),
    "Weight_in_gms": (0, None),
    "Cost_of_the_Product": (0, None),
}

for col, (min_val, max_val) in checks.items():
    if min_val is not None:
        below = (df[col] < min_val).sum()
    else:
        below = 0

    if max_val is not None:
        above = (df[col] > max_val).sum()
    else:
        above = 0

    print(f"{col}")
    print(f"  Di bawah batas minimum : {below}")
    print(f"  Di atas batas maksimum : {above}")

# Audit Outlier =====================================
print("=" * 60)
print("OUTLIER CHECK (IQR)")
print("=" * 60)

numeric_columns = [
    "Customer_care_calls",
    "Customer_rating",
    "Cost_of_the_Product",
    "Prior_purchases",
    "Discount_offered",
    "Weight_in_gms",
]

for col in numeric_columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = ((df[col] < lower) | (df[col] > upper)).sum()

    print(f"{col:25} : {outliers}")

# Audit ID =====================================
print("=" * 60)
print("ID VALIDATION")
print("=" * 60)

print("Unique ID :", df["ID"].nunique())
print("Total Row :", len(df))

if df["ID"].nunique() == len(df):
    print("ID bersifat unik.")
else:
    print("Ada ID yang duplikat.")

print(df["Prior_purchases"].value_counts().sort_index())
print(df["Discount_offered"].value_counts().sort_index())

# Audit Kolom Konstan (Constant Feature)
print("=" * 60)
print("CONSTANT COLUMN CHECK")
print("=" * 60)

for col in df.columns:
    unique = df[col].nunique()

    if unique == 1:
        print(f"{col} -> KONSTAN")
    else:
        print(f"{col} -> {unique} unique values")