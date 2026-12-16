# 🏠 Egyptian Real Estate Price Intelligence System

**Advanced Machine Learning — Group Project · Benha National University, Faculty of Computer Science (El Obour Campus)**

An end-to-end machine-learning system for the Egyptian housing market. From a property's characteristics it

| Task | Output | Models |
|---|---|---|
| **Regression** | asking price in EGP | Linear Regression, Decision Tree, AdaBoost, Random Forest\*, XGBoost\* |
| **Classification** | price band — Economy / Mid-range / Luxury (+ probabilities) | Logistic Regression, Decision Tree, AdaBoost, Random Forest\*, XGBoost\* |
| **Clustering** | market segment + segment profile | K-Means++ (vs random init), Agglomerative (4 linkages), DBSCAN\* |

\* advanced extension beyond the taught algorithms.

**Bonus challenges implemented:** Explainable AI (SHAP), automatic model selection, dynamic decision threshold.

---

## 1. Project structure
```
├── app/app.py                     Streamlit application (8 pages)
├── data/
│   ├── raw/egypt_houses_price/    original Kaggle CSV (27,361 × 12)
│   ├── processed/                 clean_full.csv, train.csv, test.csv (generated)
│   └── samples/                   sample CSVs for batch prediction & live testing
├── models/                        saved pipelines (.joblib) + metadata.json
├── notebooks/
│   ├── 01_EDA_and_Preprocessing.ipynb   data audit, cleaning, 12 EDA questions, insights
│   ├── 02_Models_and_Evaluation.ipynb   all models, plots, clustering, SHAP
│   ├── 03_Experiments.ipynb             E01–E10 controlled experiments
│   └── build_notebooks.py               regenerates the notebooks
├── results/                       metrics CSVs, experiment results, figures
├── src/
│   ├── config.py      paths, seeds, column lists
│   ├── cleaning.py    stateless cleaning, feature engineering, input validation
│   ├── pipeline.py    ColumnTransformer pipelines + model factories + search spaces
│   ├── train.py       training, tuning, evaluation, automatic model selection, clustering
│   ├── experiments.py experiments E01–E10 + tree depth/pruning study
│   └── predict.py     inference + SHAP helpers used by the app
├── tests/test_system.py           validation / inference tests
├── docs/Documentation.md          project documentation (team table on page 1)
└── requirements.txt
```

## 2. Setup
Python **3.12** is recommended (some libraries have no wheels for 3.13+/3.14 yet).

```powershell
git clone https://github.com/mahmoudsaeed8888/Egyptian-real-estate-price-intelligence.git
cd Egyptian-real-estate-price-intelligence
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```
(or with conda: `conda create -p .venv python=3.12` then `.\.venv\python.exe -m pip install -r requirements.txt`)

## 3. Dataset
*Egypt Houses Price* — Kaggle `mohammedaltet/egypt-houses-price` (scraped from Egyptian listing websites, 2022;
licence "Data files © Original Authors", educational use). The CSV is already in `data/raw/egypt_houses_price/`.
To download it again:
```powershell
curl.exe -L -o data/raw/egypt.zip https://www.kaggle.com/api/v1/datasets/download/mohammedaltet/egypt-houses-price
tar -xf data/raw/egypt.zip -C data/raw/egypt_houses_price
```

## 4. Train (only needed once — the trained models are included)
```powershell
python -m src.train          # cleaning, split, tuning (5-fold CV), test evaluation, clustering, saves models/  (~20 min)
python -m src.experiments    # experiments E01–E10 → results/experiments/  (~40 min)
python tests/test_system.py  # sanity tests on the saved models
python docs/build_pdf.py     # rebuild docs/Documentation.pdf from Documentation.md
python docs/make_zip.py      # build the submission archive dist/Team10_Egyptian_Real_Estate.zip
```
Set `N_ITER=10` (environment variable) for a faster, smaller hyper-parameter search.

## 5. Run the application
```powershell
streamlit run app/app.py
```
The browser opens at <http://localhost:8501>. Pages:

| Page | What it does |
|---|---|
| Overview | project goal, dataset size, cleaning audit, price-band definition |
| Data Explorer | filters + interactive charts and statistics |
| Predict a Property | form for a new listing → price, band + probabilities, segment, SHAP explanation; choose any model |
| Batch Prediction (CSV) | upload a CSV → validation messages → predictions → download CSV |
| Model Comparison | all models' CV and test metrics, predicted-vs-actual, confusion matrices, experiments |
| Clustering | elbow/silhouette, segment profiles, PCA view (K-Means / hierarchical / DBSCAN), dendrogram |
| Decision Threshold | move the threshold for a chosen band → precision, recall, specificity, confusion matrix |
| Explainability | global SHAP importance and dependence plots |

Workflow: **New data → input validation → saved preprocessing pipeline → trained model → prediction → results**.
The app only loads the saved `.joblib` files — it never retrains on start-up.

### Robust input handling (for live testing)
* columns may be in any order / any letter case; extra columns are ignored; missing columns are treated as unknown;
* missing values, `Unknown`, blanks → imputed by the saved pipeline;
* unseen categories (new city/compound/type) → handled by `handle_unknown` and reported as a warning;
* non-numeric or impossible numbers (`abc`, `-2`, 4,800 m² with 15 bedrooms…) → treated as missing with a warning;
* a file without the expected columns or with no usable rows → clear error message.

Try `data/samples/sample_messy_input.csv` and `data/samples/sample_wrong_columns.csv`.

## 6. Methodology summary
* **No leakage:** price and price band are never inputs; band cut-offs and every learned transformation
  (imputers, encoders, scalers, caps) are fitted on training data only, inside `Pipeline`/`ColumnTransformer`.
* **Split:** 80 % train / 20 % test, stratified on price deciles; 5-fold CV on the training part for tuning
  (Grid/RandomizedSearchCV) and model selection; the test set is used once for the final report.
* **Regression** is trained on `log(1+price)` (prices are extremely skewed) and reported in EGP (MAE, MSE, RMSE, R²)
  plus RMSLE / MAPE.
* **Automatic model selection:** the model with the best 5-fold CV score (lowest RMSLE / highest macro-F1) is saved as
  `best_regressor.joblib` / `best_classifier.joblib` and pre-selected in the app.

Results are in `results/` and summarised in `docs/Documentation.md`.

## 7. Reproducibility
Random seed 42 everywhere (`src/config.py`); package versions in `requirements.txt`; every number in the
documentation is produced by `src/train.py` and `src/experiments.py`.
