from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Train.csv"
REPORT_PATH = BASE_DIR / "reports"

REPORT_PATH.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

# data inspection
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

# ==========================================
# DISTRIBUSI TARGET
# ==========================================

plt.figure(figsize=(6,5))

sns.countplot(
    data=df,
    x="Reached.on.Time_Y.N"
)

plt.title("Distribution of Target")
plt.xlabel("Reached On Time")
plt.ylabel("Count")

plt.savefig(
    REPORT_PATH / "target_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# missing value
missing = df.isna().sum()

plt.figure(figsize=(8,5))

missing.plot(kind="bar")

plt.title("Missing Value")

plt.ylabel("Count")

plt.savefig(
    REPORT_PATH / "missing_value.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# korelasi fitur numerik
plt.figure(figsize=(10,8))

corr = df.corr(numeric_only=True)

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.savefig(
    REPORT_PATH / "correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Product Importance vs Target
plt.figure(figsize=(7,5))

sns.countplot(
    data=df,
    x="Product_importance",
    hue="Reached.on.Time_Y.N"
)

plt.title("Product Importance vs Target")

plt.savefig(
    REPORT_PATH / "product_importance_vs_target.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()