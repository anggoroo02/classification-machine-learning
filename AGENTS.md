# AGENTS.md

# Classification Machine Learning Project
**Universitas BSI – UAS Machine Learning**

---

# Purpose

This repository is a university final project (UAS) for Machine Learning.

The objective is to build an end-to-end machine learning system consisting of:

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Model training
- Model evaluation
- Hyperparameter tuning
- FastAPI REST API
- Automated testing
- Documentation

The implementation should prioritize readability, reproducibility, and maintainability over unnecessary complexity.

---

# UAS Constraints

This project follows the official UAS Machine Learning specification.

Do not modify the following without explicit instruction:

- Public dataset
- Target variable
- Train/Test Split methodology
- 5-Fold Cross Validation
- Three comparison models
- Hyperparameter tuning workflow
- FastAPI endpoint names
- Project folder structure

# AI Assistant Role

When working in this repository, act as a **Senior Python + Machine Learning Engineer**.

Prefer:

- clean architecture
- modular code
- readable code
- documented code
- minimal duplication
- deterministic behavior

Avoid overengineering.

---

# Project Structure

Do not significantly change this structure unless explicitly requested.

```
classification-machine-learning/

app/
    config.py
    predictor.py
    schemas.py
    main.py
    routers/

data/

models/
    model.joblib
    metadata.json

reports/

src/
    load_data.py
    eda.py
    train.py

tests/

README.md
requirements.txt
```

---

# Coding Standards

Use:

- Python 3.12+
- PEP8
- Type hints
- Docstrings for public functions
- pathlib.Path instead of string paths

Prefer:

```python
Path(...)
```

instead of

```python
"models/model.joblib"
```

---

# Machine Learning Rules

Never introduce data leakage.

Always:

1. Train/Test Split
2. Preprocessing
3. Model Training

Never preprocess the entire dataset before splitting.

Use Pipeline and ColumnTransformer.

---

# Dataset

Dataset:
Train.csv

Prediction Target:

Reached.on.Time_Y.N

Class Labels:

0 = Terlambat
1 = Tepat Waktu

# Model

The trained model is stored at:

```
models/model.joblib
```

The metadata is stored at:

```
models/metadata.json
```

Always load the model through:

```
app/config.py
```

Do not hardcode paths.

---

# FastAPI Rules

The REST API must expose:

GET /

GET /health

POST /predict-keterlambatan

Use Pydantic models for every request and response.

Never return raw numpy objects.

Always convert to native Python types.

---

# Predictor Rules

Load the model only once.

Good:

```python
MODEL = joblib.load(MODEL_PATH)
```

Bad:

```python
def predict():
    joblib.load(...)
```

Prediction input should be converted into a pandas DataFrame before inference.

---

# Error Handling

Prefer explicit exceptions.

Provide meaningful HTTP responses.

Avoid silent failures.

---

# Logging

Use Python logging when appropriate.

Avoid print() except during development.

---

# Testing

Before considering work complete:

- run FastAPI
- verify Swagger
- verify endpoints
- verify prediction output

Do not assume code works without verification.

---

# Git Workflow

Current workflow:

main

↓

milestone branches

↓

troubleshooting branch (temporary)

Do not rewrite Git history.

Do not delete files without confirmation.

---

# Documentation

Whenever creating new modules:

- include docstrings
- keep README consistent
- preserve comments when useful

---

# Modification Policy

Allowed:

- create new files
- refactor code
- improve readability
- improve typing
- improve documentation

Not allowed unless explicitly requested:

- changing project architecture
- changing endpoint names
- changing model behavior
- changing dataset
- changing evaluation metrics

---

# Communication Style

Explain briefly before making significant changes.

If multiple implementation options exist:

Choose the simplest maintainable solution.

Avoid unnecessary dependencies.

---

# Priority Order

1. Correctness
2. Reproducibility
3. Readability
4. Performance
5. Optimization

Never sacrifice correctness for premature optimization.

---

# Current Progress

Completed:

- Milestone 1
- Milestone 2
- Milestone 3

Current work:

Tahap 4 — REST API using FastAPI

Next milestone:

- Predictor
- Routers
- Health endpoint
- Prediction endpoint
- Testing
- Documentation