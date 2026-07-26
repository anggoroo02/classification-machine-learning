![Python](https://img.shields.io/badge/Python-3.12-blue)

![FastAPI](https://img.shields.io/badge/FastAPI-REST-green)

![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)

![Pytest](https://img.shields.io/badge/Pytest-52_Passed-success)

![License](https://img.shields.io/badge/License-Educational-lightgrey)

# 📦 Package Delivery Delay Prediction API

> Final Project (UAS) — Machine Learning
> Anggoro Jati Pratikto 1003240026 Informatika  
> Institut Teknologi Tangerang Selatan

Machine Learning classification project for predicting whether a package delivery will arrive **on time** or **late** using supervised learning algorithms.

The project implements an end-to-end machine learning workflow starting from data preprocessing, exploratory data analysis (EDA), model training, model evaluation, hyperparameter tuning, REST API deployment using FastAPI, and automated testing using Pytest.

---

# 📖 Project Description

Package delivery services are expected to deliver products on time to maintain customer satisfaction. Delays may occur due to various operational factors such as shipment method, product weight, customer service interactions, purchase history, and promotional discounts.

This project builds a machine learning classification model capable of predicting whether a shipment will arrive on time based on historical shipment data.

The final trained model is deployed as a REST API using FastAPI, allowing predictions to be accessed programmatically through HTTP requests.

---

# ✨ Features

This project includes the complete machine learning lifecycle:

- Data Inspection
- Exploratory Data Analysis (EDA)
- Data Preprocessing
- Feature Engineering
- Model Training
- Model Evaluation
- 5-Fold Cross Validation
- Hyperparameter Tuning
- Model Serialization (Joblib)
- REST API using FastAPI
- Automatic Swagger Documentation
- Automated Testing with Pytest

---

# 📂 Dataset

Dataset Name

**Train.csv**

Case Study

**Package Delivery Delay Prediction**

Prediction Target

```
Reached.on.Time_Y.N
```

Target Description

| Value | Meaning |
|-------:|---------|
| 0 | Late Delivery |
| 1 | On-Time Delivery |

Dataset Characteristics

| Information | Value |
|------------|------:|
| Rows | 10,999 |
| Columns | 12 |
| Missing Values | 0 |
| Duplicate Rows | 0 |
| Machine Learning Task | Binary Classification |

Before training, the following preprocessing decisions were applied:

- Removed `ID` column because it is only an identifier.
- No missing value imputation was required.
- No duplicate records were found.
- Statistical outliers were retained because they represent realistic business conditions.

---

# 🛠 Technology Stack

## Programming Language

- Python 3.12+

## Machine Learning

- Scikit-learn
- Pandas
- NumPy
- Joblib

## API

- FastAPI
- Uvicorn
- Pydantic

## Testing

- Pytest

## Development Tools

- Visual Studio Code
- Git
- GitHub

# 📁 Project Structure

```text
classification-machine-learning/
│
├── app/
│   ├── routers/
│   │   ├── health.py
│   │   ├── prediction.py
│   │   └── root.py
│   │
│   ├── config.py
│   ├── main.py
│   ├── predictor.py
│   └── schemas.py
│
├── data/
│   └── Train.csv
│
├── models/
│   ├── model.joblib
│   └── metadata.json
│
├── reports/
│
├── src/
│   ├── eda.py
│   ├── load_data.py
│   └── train.py
│
├── tests/
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_health.py
│   ├── test_prediction.py
│   ├── test_predictor.py
│   └── test_root.py
│
├── .gitignore
├── pytest.ini
├── README.md
└── requirements.txt
```

---

# 🚀 Installation

## 1. Clone Repository

```bash
git clone https://github.com/anggoroo02/classification-machine-learning.git

cd classification-machine-learning
```

---

## 2. Create Virtual Environment

Windows

```bash
py -m venv .venv
```

Linux / macOS

```bash
python3 -m venv .venv
```

---

## 3. Activate Virtual Environment

Windows

```bash
.venv\Scripts\activate
```

Linux / macOS

```bash
source .venv/bin/activate
```

---

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## API Dependencies

If you only want to run the REST API without retraining the model:

```bash
pip install -r requirements-api.txt

```
---


## Dataset Source

The dataset used in this project is publicly available on Kaggle.

Dataset Source:

[E-Commerce Shipping Data](https://www.kaggle.com/datasets/prachi13/customer-analytics/data)

License:

CC0: Public Domain

---

# ▶️ Running the Project

## Data Inspection

```bash
py src/load_data.py
```

This script loads the dataset and displays:

- Dataset dimensions
- Column names
- Data types
- Missing values
- First five records

---

## Exploratory Data Analysis (EDA)

```bash
py src/eda.py
```

The EDA process includes:

- Dataset information
- Descriptive statistics
- Missing value inspection
- Duplicate detection
- Data quality analysis

---

## Model Training

```bash
py src/train.py
```

Training performs:

- Train/Test Split
- Data Preprocessing
- Pipeline Construction
- 5-Fold Cross Validation
- Model Comparison
- Hyperparameter Tuning
- Final Evaluation
- Model Serialization

Generated artifacts:

```
models/model.joblib
models/metadata.json
```

---

# 🌐 Running the REST API

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

or

```bash
python -m uvicorn app.main:app --reload
```

The server will be available at:

```
http://127.0.0.1:8000
```

---

# 📚 API Documentation

FastAPI automatically generates interactive API documentation.

Swagger UI

```
http://127.0.0.1:8000/docs
```

OpenAPI Specification

```
http://127.0.0.1:8000/openapi.json
```

---

# 🧪 Running Automated Tests

Execute the complete test suite using Pytest.

```bash
pytest
```

or

```bash
python -m pytest
```

Expected output:

```
52 passed
```

The automated tests cover:

- Configuration
- Predictor
- Root endpoint
- Health endpoint
- Prediction endpoint
- Negative testing

# 📖 API Reference

The REST API is built using **FastAPI** and exposes three main endpoints.

---

## GET /

Returns general information about the API.

Example Response

```json
{
  "title": "Package Delivery Delay Prediction API",
  "version": "1.0.0",
  "description": "REST API untuk prediksi keterlambatan pengiriman paket menggunakan Machine Learning.",
  "docs": "/docs",
  "health": "/health",
  "prediction": "/predict-keterlambatan"
}
```

---

## GET /health

Returns application and model status.

Example Response

```json
{
  "status": "healthy",
  "model_loaded": true,
  "metadata_loaded": true,
  "model_name": "Logistic Regression",
  "api_version": "1.0.0"
}
```

---

## POST /predict-keterlambatan

Predicts whether a package will arrive on time.

Example Request

```json
{
  "Warehouse_block": "A",
  "Mode_of_Shipment": "Flight",
  "Customer_care_calls": 4,
  "Customer_rating": 3,
  "Cost_of_the_Product": 250,
  "Prior_purchases": 3,
  "Product_importance": "medium",
  "Gender": "M",
  "Discount_offered": 15,
  "Weight_in_gms": 3500
}
```

Example Response

```json
{
  "prediction": 1,
  "label": "Tepat Waktu",
  "probability": 0.7440645080375028
}
```

---

# 📊 Model Performance

Three machine learning algorithms were compared using **5-Fold Cross Validation**.

| Model | Purpose |
|--------|---------|
| Logistic Regression | Baseline classification model |
| Random Forest Classifier | Non-linear ensemble model |
| Gradient Boosting Classifier | Boosting-based ensemble model |

After model comparison and hyperparameter tuning, the best-performing model was selected and saved as:

```
models/model.joblib
```

Model metadata is stored in:

```
models/metadata.json
```

The complete preprocessing workflow (ColumnTransformer, StandardScaler, OneHotEncoder, and classifier) is stored together inside a single Scikit-learn Pipeline to ensure consistent preprocessing during both training and inference.

---

# 🔄 Project Workflow

The project follows a complete end-to-end machine learning workflow.

```text
Dataset
    │
    ▼
Data Inspection
    │
    ▼
Exploratory Data Analysis (EDA)
    │
    ▼
Data Preprocessing
    │
    ▼
Train/Test Split
    │
    ▼
ColumnTransformer
    │
    ▼
Machine Learning Pipeline
    │
    ▼
5-Fold Cross Validation
    │
    ▼
Model Comparison
    │
    ▼
Hyperparameter Tuning
    │
    ▼
Final Evaluation
    │
    ▼
model.joblib
    │
    ▼
FastAPI REST API
    │
    ▼
Automated Testing
```

---

# 🧪 Testing Summary

The project includes automated testing using **Pytest**.

Coverage includes:

- Configuration
- Predictor module
- Root endpoint
- Health endpoint
- Prediction endpoint
- Negative API testing
- Request validation
- Response validation

Final test result:

```
52 passed
```

---

# 🚀 Future Improvements

Possible future enhancements include:

- Support additional machine learning algorithms (e.g., XGBoost, LightGBM, CatBoost).
- Deploy the API to a cloud platform such as Railway, Render, or Azure.
- Add Docker support for easier deployment.
- Implement CI/CD using GitHub Actions.
- Integrate monitoring and logging.
- Build a web dashboard for prediction visualization.
- Extend the API with batch prediction support.
- Add model versioning for production deployment.

---

# 👨‍💻 Author

**Anggoro Jati**

Final Project (UAS)  
Machine Learning  
Institut Teknologi Tangerang Selatan

GitHub:

```
https://github.com/anggoroo02
```

LinkedIn:

```
https://linkedin.com/in/anggoro-jati-pratikto-2285a232a
```

---

# 📄 License

This project was developed for educational purposes as part of the Machine Learning Final Examination (UAS).

The source code may be reused for learning purposes with proper attribution.

---

# 🙏 Acknowledgements

Special thanks to:

- Institut Teknologi Tangerang Selatan
- Scikit-learn
- FastAPI
- Pandas
- NumPy
- Pytest

for providing the tools and ecosystem that supported the development of this project.
