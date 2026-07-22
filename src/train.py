"""
train.py

Tahap 3 - Machine Learning Training
UAS Machine Learning End-to-End

Author : Anggoro Jati
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==========================================================
# PROJECT PATH
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Train.csv"

REPORT_PATH = BASE_DIR / "reports"
REPORT_PATH.mkdir(exist_ok=True)


# ==========================================================
# LOAD DATASET
# ==========================================================

def load_dataset() -> pd.DataFrame:
    """Load raw dataset."""

    return pd.read_csv(DATA_PATH)


# ==========================================================
# PREPARE DATASET
# ==========================================================

def prepare_dataset(df: pd.DataFrame):
    """Remove ID and split feature-target."""

    df = df.drop(columns=["ID"])

    X = df.drop(columns=["Reached.on.Time_Y.N"])
    y = df["Reached.on.Time_Y.N"]

    return X, y


# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

def split_dataset(X, y):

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
# PREPROCESSOR
# ==========================================================

def build_preprocessor() -> ColumnTransformer:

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
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    return ColumnTransformer(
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


# ==========================================================
# BUILD MODELS
# ==========================================================

def build_models():

    return {
        "Logistic Regression": LogisticRegression(
            random_state=42,
            max_iter=1000,
        ),
        "Random Forest": RandomForestClassifier(
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42,
        ),
    }


# ==========================================================
# CROSS VALIDATION
# ==========================================================

def train_models(preprocessor, X_train, y_train):

    models = build_models()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    results = []

    for name, model in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", model),
            ]
        )

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
        )

        print("=" * 60)
        print(name)
        print("=" * 60)

        print(scores)

        print(f"Mean F1 : {scores.mean():.4f}")
        print(f"Std      : {scores.std():.4f}")

        print()

        results.append(
            {
                "Model": name,
                "Mean F1": scores.mean(),
                "Std": scores.std(),
            }
        )

    return pd.DataFrame(results)


# ==========================================================
# SAVE RESULT
# ==========================================================

def save_results(result_df):

    result_df.to_csv(
        REPORT_PATH / "cv_results.csv",
        index=False,
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        result_df["Model"],
        result_df["Mean F1"],
    )

    plt.ylabel("Mean F1 Score")
    plt.title("Model Comparison (5-Fold Cross Validation)")

    plt.savefig(
        REPORT_PATH / "model_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 60)
    print("LOAD DATASET")
    print("=" * 60)

    df = load_dataset()

    X, y = prepare_dataset(df)

    X_train, X_test, y_train, y_test = split_dataset(
        X,
        y,
    )

    print(f"Feature Shape : {X.shape}")
    print(f"Target Shape  : {y.shape}")

    print()

    print(f"Training Shape : {X_train.shape}")
    print(f"Testing Shape  : {X_test.shape}")

    print()

    preprocessor = build_preprocessor()

    print("=" * 60)
    print("PREPROCESSOR")
    print("=" * 60)

    print(preprocessor)

    print()

    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    result_df = train_models(
        preprocessor,
        X_train,
        y_train,
    )

    print(result_df)

    save_results(result_df)

    print()
    print("=" * 60)
    print("Training Finished")
    print("=" * 60)
    print(f"CSV   : {REPORT_PATH / 'cv_results.csv'}")
    print(f"Chart : {REPORT_PATH / 'model_comparison.png'}")


if __name__ == "__main__":
    main()