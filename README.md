# Smart Fake News Detection System

An end-to-end, explainable Fake News Detection application built with **Python**, **Scikit-Learn**, **FastAPI**, and **Streamlit**.

## Key Features

- **Hybrid NLP + Linguistic ML Pipeline**:
  - Combines **TF-IDF (1–2 word n-grams)** with **11 stylistic & linguistic signals** (ALL-CAPS ratio, exclamation/question density, sensational clickbait cue rate, source attribution rate, average sentence/word length, lexical diversity, numeric density, and quote usage).
  - Benchmarks **Logistic Regression**, **Calibrated Linear SVC**, **Passive Aggressive Classifier**, and **Multinomial Naive Bayes**, persisting the explainable production pipeline (`models/fake_news_pipeline.joblib`) and evaluation report (`models/metrics.json`).
- **Explainable AI (Per-Article Attribution)**:
  - Breaks down each verdict (`LIKELY REAL`, `UNCERTAIN`, `LIKELY FAKE`) with calibrated probabilities, risk level, exact word/n-gram contributions, and highlighted sensational vs. credibility cues.
- **Public URL Article Scraper**:
  - Paste any public `http://` or `https://` news article URL to extract headline & paragraphs safely via BeautifulSoup and analyze them immediately.
- **Batch CSV Analysis**:
  - Upload CSV datasets (up to 500 rows) via Streamlit or `/api/v1/predict-csv`, view verdict distributions, and export annotated predictions.
- **SQLite History & Human-in-the-Loop Retraining**:
  - Persists past analyses in `data/history.db`, allows reviewers to confirm/correct labels (`REAL` / `FAKE`), and retrains the model incorporating verified feedback.

## Project Structure

```text
Smart Fake News Detection System/
├── app/
│   ├── config.py              # Paths, thresholds, and service configuration
│   ├── ml/
│   │   ├── dataset.py         # Curated multi-domain dataset + CSV loader
│   │   ├── features.py        # Text normalization & LinguisticFeatureExtractor
│   │   ├── trainer.py         # Model training, 5-fold CV, & benchmarking
│   │   └── predictor.py       # Thread-safe inference & token explainability
│   ├── utils/
│   │   └── scraper.py         # Safe HTML article extractor (BeautifulSoup)
│   ├── backend/
│   │   ├── main.py            # FastAPI app & REST endpoints
│   │   ├── schemas.py         # Pydantic v2 schemas
│   │   └── storage.py         # SQLite persistence for history & feedback
│   └── frontend/
│       └── app.py             # Streamlit interactive dashboard
├── tests/
│   ├── test_ml.py             # ML pipeline, features, & scraper tests
│   └── test_api.py            # FastAPI integration tests
├── run_app.py                 # One-command launcher (FastAPI + Streamlit)
├── requirements.txt
└── README.md
```

## Setup & Running

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Train the model explicitly**:
   ```bash
   python -m app.ml.trainer
   ```
   *(The FastAPI backend also trains the baseline model automatically on first startup if `models/fake_news_pipeline.joblib` is missing.)*

3. **Run both FastAPI & Streamlit together**:
   ```bash
   python run_app.py
   ```
   - Streamlit UI: `http://localhost:8501`
   - FastAPI Swagger Docs: `http://127.0.0.1:8000/docs`

   Or run them in two separate terminals:
   ```bash
   uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --reload
   streamlit run app/frontend/app.py
   ```

4. **Run tests**:
   ```bash
   pytest -v
   ```
