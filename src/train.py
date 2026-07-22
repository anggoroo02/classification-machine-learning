"""
train.py

Tahap 3 - Machine Learning Training
UAS Machine Learning End-to-End

Author : Anggoro Jati
"""

from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==========================================================
# PROJECT PATH
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Train.csv"


# ==========================================================
# LOAD DATASET
# ==========================================================

def load_dataset() -> pd.DataFrame:
    """
    Load raw dataset from data folder.

    Returns
    -------
    pd.DataFrame
        Raw dataset.
    """

    return pd.read_csv(DATA_PATH)


# ==========================================================
# PREPARE DATASET
# ==========================================================

def prepare_dataset(df: pd.DataFrame):
    """
    Remove unnecessary columns and split
    into features and target.
    """

    # Remove identifier
    df = df.drop(columns=["ID"])

    X = df.drop(columns=["Reached.on.Time_Y.N"])
    y = df["Reached.on.Time_Y.N"]

    return X, y


# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

def split_dataset(X, y):
    """
    Split dataset into training and testing.
    """

    return train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )


# ==========================================================
# FEATURE GROUPS
# ==========================================================

NUMERIC_FEATURES = [
    "Customer_care_calls",
    "Customer_rating",
    "Cost_of_the_Product",
    "Prior_purchases",
    "Discount_offered",
    "Weight_in_gms",
]

CATEGORICAL_FEATURES = [
    "Warehouse_block",
    "Mode_of_Shipment",
    "Product_importance",
    "Gender",
]


# ==========================================================
# PREPROCESSING PIPELINE
# ==========================================================

def build_preprocessor() -> ColumnTransformer:
    """
    Create preprocessing pipeline.
    """

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


# ==========================================================
# MAIN
# ==========================================================

def main():

    df = load_dataset()

    X, y = prepare_dataset(df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    preprocessor = build_preprocessor()

    print("=" * 60)
    print("DATASET")
    print("=" * 60)

    print(f"Feature Shape : {X.shape}")
    print(f"Target Shape  : {y.shape}")

    print()

    print(f"Training Shape : {X_train.shape}")
    print(f"Testing Shape  : {X_test.shape}")

    print()

    print("=" * 60)
    print("PREPROCESSOR")
    print("=" * 60)

    print(preprocessor)


if __name__ == "__main__":
    main()