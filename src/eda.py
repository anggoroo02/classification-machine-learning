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