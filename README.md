<div align="center">

# Riesgo Fichajes - Liga 1 ML

**End-to-end Machine Learning pipeline and Streamlit application for predicting football transfer risk in Peru's Liga 1.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Overview

**Riesgo Fichajes - Liga 1 ML** complements football scouting with quantitative risk signals before signing a player. Given pre-transfer technical-tactical performance and transfer context, the system estimates whether an incoming signing in Peru's Liga 1 represents a **High Risk** or **Low Risk** investment.

- **Scope:** Outfield players only (goalkeepers are excluded) with at least **450 minutes played** in the prior season to ensure statistical stability of per-90 metrics.
- **Labeling:** Target risk (`riesgo_fichaje`) combines post-transfer inactivity (`< 450 min` in the destination season) and a position-weighted composite performance z-score evaluated against an **expanding historical window** to prevent temporal data leakage.
- **Explainability:** Each prediction includes **SHAP (`TreeExplainer`)** feature attributions and an optional scouting narrative generated with the **Groq API** (`llama-3.3-70b-versatile`).

## Verified Dataset & Model Performance

### Dataset Summary
- **Raw scraped transfers:** **1,228 records** across 8 seasons (`2017–2025`, 654 unique players) collected from Transfermarkt and SofaScore.
- **Curated modeling dataset:** **889 observations** from **523 unique players** (`2018–2025`) after minimum-minutes filtering (`>= 450 min`), anomaly removal, and temporal alignment.
- **Class distribution:** 478 Low Risk (`53.8%`) / 411 High Risk (`46.2%`).
- **Features:** **31** per-90 technical-tactical, percentage, demographic, and contextual features.

### Model Evaluation (6 Algorithms Benchmarked)
Six classifiers (`RandomForest`, `LightGBM`, `XGBoost`, `LogisticRegression`, `AdaBoost`, `GaussianNB`) were evaluated using **5-fold temporal Walk-Forward Cross-Validation** (`2020–2021` through `2024–2025`) plus a strict **temporal hold-out** on the latest season (`2024–2025`).

| Evaluation Split (`RandomForest` Production Model) | Accuracy | Precision (macro) | Recall (macro) | F1-Score (macro) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Temporal Hold-Out (`2024–2025`, `n=172`; train `n=717`)** | **72.1%** | 71.1% | 70.4% | 70.7% | **0.72** |
| **Walk-Forward CV (5 folds mean, `2020–2025`)** | **67.2%** | 67.4% | 67.1% | 66.6% | **0.69** |

## Tech Stack

- **Data & ML:** Python 3.11+, Pandas, NumPy, Scikit-Learn, Joblib, SHAP
- **Web App & Visualization:** Streamlit, Plotly, Matplotlib
- **Data Extraction:** `curl_cffi`, Scrapling, Tenacity (Transfermarkt & SofaScore)
- **LLM Narrative Reports (Optional):** Groq API (`llama-3.3-70b-versatile`)
- **Testing & Validation:** Pytest, runtime DataFrame schema & domain-bound validation (`core/validation.py`)

## Project Structure

```text
riesgo-fichajes-liga1-ml/
├── core/                  # Shared constants, feature engineering, schema validation, and scrapers
├── scripts/               # 5-phase offline ML pipeline (IDs, scraping, preprocessing, labeling, modeling)
├── web_streamlit/         # Interactive Streamlit app (live SofaScore lookup, SHAP, Groq reports)
├── tests/                 # Unit tests for feature math, risk thresholds, and runtime schema guards
├── model_artifacts/       # Serialized RandomForest model, metadata, and evaluation plots
├── datos_entrada/         # Raw seasonal transfer lists
├── datos_salida/          # Intermediate and final curated datasets
└── reports/               # EDA outputs and Walk-Forward model comparison tables/plots
```

## Installation & Usage

### 1. Clone and set up the environment

```bash
git clone https://github.com/axelstefans/riesgo-fichajes-liga1-ml.git
cd riesgo-fichajes-liga1-ml

# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
# python3 -m venv venv
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure optional LLM narrative reports

The app works without an API key; if `GROQ_API_KEY` is not set, numerical risk predictions and SHAP explanations still run normally and the narrative section degrades gracefully.

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the Streamlit app

```bash
streamlit run web_streamlit/app.py
```

### 4. Run the test suite

```bash
pytest -v
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
