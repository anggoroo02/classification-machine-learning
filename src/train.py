"""
train.py

Tahap 3 - Machine Learning Training
UAS Machine Learning End-to-End

Author : Anggoro Jati
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import json
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)


# ==========================================================
# PROJECT PATH
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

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
    # Simpan tabel hasil cross-validation
    result_df.to_csv(
        REPORT_PATH / "cv_results.csv",
        index=False,
    )

    # Buat grafik perbandingan model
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

# select best model
def select_best_model(result_df):
    best_model_name = result_df.loc[
        result_df["Mean F1"].idxmax(),
        "Model"
    ]

    return best_model_name

# tune best model
def tune_best_model(
    best_model_name,
    models,
    preprocessor,
    X_train,
    y_train,
    cv,
):
    param_grids = {
        "Logistic Regression": {
            "classifier__C": [0.1, 1, 10],
            "classifier__solver": ["lbfgs"]
        },

        "Random Forest": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [None, 10, 20],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1, 2]
        },

        "Gradient Boosting": {
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.01, 0.1],
            "classifier__max_depth": [3, 5]
        }
    }

    best_classifier = models[best_model_name]

    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", best_classifier),
        ]
    )

    grid_search = GridSearchCV(
        estimator=final_pipeline,
        param_grid=param_grids[best_model_name],
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=2
    )

    # Jalankan tuning
    grid_search.fit(X_train, y_train)

    print("\nBest Parameter")
    print(grid_search.best_params_)

    print("\nBest F1 Score")
    print(grid_search.best_score_)

    # Simpan parameter terbaik
    with open(
        REPORT_PATH / "best_parameters.txt",
        "w"
    ) as file:
        for key, value in grid_search.best_params_.items():
            file.write(f"{key}: {value}\n")

    # Simpan model terbaik
    best_result = pd.DataFrame({
        "Model": [best_model_name],
        "Best F1": [grid_search.best_score_]
    })

    best_result.to_csv(
        REPORT_PATH / "best_model.csv",
        index=False
    )

    # Return pipeline terbaik
    return grid_search.best_estimator_

# evaluate mode
def evaluate_model(model, X_test, y_test):
    # ==========================================
    # Prediction
    # ==========================================
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # ==========================================
    # Metrics
    # ==========================================
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC AUC  : {roc_auc:.4f}")

    # ==========================================
    # Classification Report
    # ==========================================
    report = classification_report(y_test, y_pred)

    print()
    print(report)

    with open(
        REPORT_PATH / "classification_report.txt",
        "w"
    ) as file:
        file.write(report)

    # ==========================================
    # Confusion Matrix
    # ==========================================
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm
    )

    disp.plot()

    plt.title("Confusion Matrix")

    plt.savefig(
        REPORT_PATH / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ==========================================
    # ROC Curve
    # ==========================================
    RocCurveDisplay.from_predictions(
        y_test,
        y_prob
    )

    plt.savefig(
        REPORT_PATH / "roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ==========================================
    # Precision Recall Curve
    # ==========================================
    PrecisionRecallDisplay.from_predictions(
        y_test,
        y_prob
    )

    plt.savefig(
        REPORT_PATH / "precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ==========================================
    # Save Metrics & Metadata
    # ==========================================
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
    }

    metrics_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC AUC"
        ],
        "Value": [
            accuracy,
            precision,
            recall,
            f1,
            roc_auc
        ]
    })

    # Simpan file metadata.json
    with open(
        MODEL_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("Metadata berhasil disimpan.")
    print("\n")
    print("=" * 60)
    print("MODEL SAVED")
    print("=" * 60)

    print(MODEL_DIR / "model.joblib")
    print(MODEL_DIR / "metadata.json")

    metrics_df.to_csv(
        REPORT_PATH / "evaluation_metrics.csv",
        index=False
    )

    print("\nPipeline berhasil disimpan.")

    # Return metrics untuk metadata atau print di main()
    return metrics

# ==========================================================
# MAIN
# ==========================================================

def main():
    # Load & prepare data
    df = load_dataset()
    X, y = prepare_dataset(df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    # Preprocessor
    preprocessor = build_preprocessor()

    # Compare models
    result_df = train_models(
        preprocessor,
        X_train,
        y_train,
    )

    save_results(result_df)

    # Select best model
    best_model_name = select_best_model(result_df)

    print(f"Best Model: {best_model_name}")

    # Build models dictionary
    models = build_models()

    # Cross-validation object
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    # Hyperparameter tuning
    best_pipeline = tune_best_model(
        best_model_name,
        models,
        preprocessor,
        X_train,
        y_train,
        cv,
    )

    # Final evaluation (test set disentuh sekali)
    metrics = evaluate_model(
        best_pipeline,
        X_test,
        y_test,
    )
    # bjir lupa manggil fungsi buat save models
    save_model(
            best_pipeline=best_pipeline,
            best_model_name=best_model_name,
            metrics=metrics,
            X=X,
            X_train=X_train,
            X_test=X_test
        )

def save_model(
    best_pipeline,
    best_model_name,
    metrics,
    X,
    X_train,
    X_test,
    best_params=None
):
    # 1. Simpan model pipeline dengan joblib
    joblib.dump(
        best_pipeline,
        MODEL_DIR / "model.joblib"
    )

    # 2. Susun dictionary metadata
    metadata = {
        "model_name": best_model_name,
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "Train.csv",
        "target_column": "Reached.on.Time_Y.N",
        "feature_columns": list(X.columns),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "cv_folds": 5,
        "best_parameters": best_params,
        "metrics": metrics
    }

    # 3. Simpan metadata ke file JSON dengan blok 'with open'
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("Pipeline dan metadata berhasil disimpan.")
    print("\nFinal Metrics:")
    print(metrics)
if __name__ == "__main__":
    main()