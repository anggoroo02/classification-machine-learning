# persiapan dataset
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Train.csv"

df = pd.read_csv(DATA_PATH)

# hapus id
df = df.drop(columns=["ID"])

# pisahkan features dan target
X = df.drop(columns=["Reached.on.Time_Y.N"])
y = df["Reached.on.Time_Y.N"]

# verifikasi
print("Feature Shape :", X.shape)
print("Target Shape  :", y.shape)

# train-test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# verifikasi
print("Training :", X_train.shape)
print("Testing  :", X_test.shape)