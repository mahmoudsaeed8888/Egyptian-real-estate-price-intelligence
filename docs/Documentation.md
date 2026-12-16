# Egyptian Real Estate Price Intelligence System

**Benha National University — Faculty of Computer Science (El Obour Campus)**

**Course:** Advanced Machine Learning — Group Project · **Team 10**

| # | Student Name | Section | Student Code | Grade |
|---|---|---|---|---|
| 1 |  |  |  |  |
| 2 |  |  |  |  |
| 3 |  |  |  |  |
| 4 |  |  |  |  |
| 5 |  |  |  |  |
| 6 |  |  |  |  |
| 7 |  |  |  |  |

**GitHub repository:** <https://github.com/mahmoudsaeed8888/Egyptian-real-estate-price-intelligence>

<div style="page-break-after: always;"></div>

## 1. Project idea and objective
Egyptian property prices are opaque: the same 150 m² apartment can be listed at very different prices depending on the
area, the compound, the finishing level and the delivery date. Buyers cannot easily tell whether a listing is fairly
priced, and sellers and brokers often price by intuition.

We built an **end-to-end machine-learning system** that takes the characteristics of a property listing and:

| Task | Target | Output for the user |
|---|---|---|
| **Regression** | asking price (EGP) | estimated fair price |
| **Classification** | price band — Economy (< 2.4 M), Mid-range (2.4–5.5 M), Luxury (≥ 5.5 M) | band + probability of each band |
| **Clustering** | — (unsupervised) | market segment of similar properties + segment profile |

**Intended users:** home buyers (is this listing fairly priced?), sellers and brokers (how should I price my unit?),
and developers / analysts (which market segments exist?).
**Prediction time:** when a listing is created, before any offer. Only listing attributes are inputs; the price and the
price band are never used as inputs (no target leakage).

## 2. Data
* **Source:** *Egypt Houses Price* — Kaggle, `mohammedaltet/egypt-houses-price`; listings scraped from Egyptian
  property websites in 2022. **Licence:** "Data files © Original Authors" (public; used for education only).
* **Size:** 27,361 rows × 12 columns (numerical and categorical).
* **Columns:** Type, Price, Bedrooms, Bathrooms, Area, Furnished, Level, Compound (560 values), Payment_Option,
  Delivery_Date, Delivery_Term, City (183 values).
* **Limitations:** asking prices, not transaction prices; 2022 prices (before the 2023–24 devaluation of the Egyptian
  pound, so absolute prices are now outdated, relative patterns still hold); Area appears capped at 998 m² by the source
  website; many optional fields are missing.

## 3. Preprocessing
### 3.1 Data-quality audit
| Problem found | Example | Treatment |
|---|---|---|
| Every column stored as text | `"3.0"`, `"10+"` | parsed to numbers |
| Disguised missing values | "Unknown", "Unknown Payment", "Unknown " | converted to NaN |
| Missing values (MNAR) | Compound 40 %, Level 38 % (villas have no floor), Delivery_Date 37 % | imputed in the pipeline; categorical gaps kept as an explicit "Missing" category |
| Exact duplicates | 1,591 rows | removed |
| Inconsistent spellings | "Twin house"/"Twin House", "Standalone Villa"/"Stand Alone Villa" | unified (337 more duplicates found) |
| Scraping junk in City | "(View phone number)", "About EMPG" (97 rows) | set to missing |
| Impossible values | prices < 100,000 EGP, areas < 25 m² | removed / set to missing |
| **Down-payment posted as price** | 300 m² villa in Mountain View Hyde Park "for" 100,000 EGP | removed (see 3.2) |

**Dataset size after each step:** 27,361 → 25,770 (duplicates) → 25,766 (empty rows) → 25,763 (no price) → 25,707
(price < 100 k) → 25,370 (duplicates after unifying spellings) → **20,940** (down-payment prices). Final split:
**16,744 train / 4,196 test**.

### 3.2 Key finding — invalid price labels
The distribution of price per m² has **two peaks**, and the small one is almost exactly **10× below** the main one
(~2,500 vs ~25,000 EGP/m²). Many sellers typed the *down-payment* (usually 10 %) instead of the total price; 31 % of
"Cash or Installment" listings are affected versus 4 % of "Cash" listings. Rule: a listing whose price per m² is below
0.3× (or above 5×) the median of comparable listings (same region and property group) is an invalid label. The
medians are computed on the **training split only** and the rule is applied after the split. This single fix raised the
regression R² (log scale) of the best model from 0.66 to 0.85.

### 3.3 Feature engineering
`Level_Num` (Ground = 0, Highest = 11), `Years_To_Delivery` and `Delivery_Status` (Ready / Within 1 year / Off-plan),
`Total_Rooms`, `Area_Per_Room`, `Bath_Per_Bed`, `Log_Area`, `Region` (183 cities → 9 regions), `Is_Compound`,
`Type_Group` (Apartment / Chalet / Villa).

### 3.4 Pipeline (no leakage)
`Pipeline` + `ColumnTransformer` (src/pipeline.py), fitted on training data only and saved with each model:
numeric → median imputation → standardisation; low-cardinality categoricals → "Missing" category → one-hot;
City/Compound → one-hot with rare levels (< 20 listings) grouped into "infrequent" (handles unseen categories at
inference). The regression target is `log(1 + price)`; predictions are converted back to EGP. Price bands are the
tertiles of the training prices, so the three classes are balanced (33 % each) and no resampling is needed.

**Outliers:** detected with IQR and Z-score, but valid extreme properties (expensive villas) are **kept** — see E02.

## 4. Exploratory data analysis — main insights
(12 analytical questions with line, area, histogram, bar, pie, box, scatter and bubble charts in
`notebooks/01_EDA_and_Preprocessing.ipynb`.)
1. **Location dominates:** median price per m² goes from ~7,900 EGP (other governorates) to ~26,500 EGP (North Coast);
   North Coast and East Cairo hold 64 % of listings.
2. **Compound premium:** ~22,100 EGP/m² inside compounds vs ~10,000 outside (2.2×); "unknown compound" sits between.
3. **Size:** Spearman correlation of log-area and log-price ≈ 0.74, with different slopes per property group.
4. **Off-plan is not cheaper per m²** (~20,700 vs ~17,800 for ready units): new launches are in premium compounds.
5. **Villas cost ~3.7× apartments** (median price).
6. **Extreme skew** (130 k – 240 M EGP, skewness ≈ 6) → model log-price, judge errors relatively.
7. **~17 % of listings advertise the down-payment** — a listing portal could flag them with our rule.

## 5. Models and results
All models use the same pipeline, the same 80/20 split (stratified on price deciles) and the same 5-fold CV splits.
Hyper-parameters were tuned with `RandomizedSearchCV` / `GridSearchCV` (20 candidates, 5-fold CV). Models were chosen
on **CV scores only**; the test set was used once, for the numbers below.

### 5.1 Regression (test set, 4,196 listings)
| Model | CV RMSLE default | CV RMSLE tuned | Test MAE (EGP) | Test RMSE (EGP) | Test R² | R² (log) | MAPE | Fit time | Size |
|---|---|---|---|---|---|---|---|---|---|
| Linear Regression | 0.436 | 0.436 | 1.94 M | 4.99 M | 0.521 | 0.787 | 35.4 % | 0.2 s | 32 KB |
| Decision Tree | 0.537 | 0.457 | 1.97 M | 4.72 M | 0.571 | 0.769 | 38.2 % | 0.3 s | 158 KB |
| AdaBoost | 0.486 | 0.449 | 1.99 M | 4.70 M | 0.575 | 0.779 | 37.5 % | 18.4 s | 4.9 MB |
| Random Forest\* | 0.397 | 0.395 | 1.67 M | 4.33 M | 0.640 | 0.834 | 30.6 % | 16.0 s | 204 MB |
| **XGBoost\*** | 0.393 | **0.376** | **1.56 M** | **4.04 M** | **0.686** | **0.851** | **28.4 %** | 5.0 s | 2.9 MB |

\* advanced extension. RMSLE = root-mean-squared error of log prices (≈ typical relative error). R² in EGP is lower
than R² on the log scale because a few very expensive villas dominate squared errors in EGP.

**Linear Regression** minimises the sum of squared residuals of log-price. Its residuals fan out at the extremes: it
cannot model interactions (an extra 100 m² is worth much more on the North Coast than in a small city). Its median
absolute error is 20 % for chalets, 21 % for apartments and 25 % for villas; it is worst in small governorates (33 %),
where there are few listings.

![Linear regression diagnostics](../results/figures/linreg_diagnostics.png)
![Predicted vs actual](../results/figures/reg_pred_vs_actual.png)

### 5.2 Classification (test set)
| Model | CV F1 default | CV F1 tuned | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.780 | 0.781 | 0.795 | 0.793 | 0.794 | 0.793 | 0.898 | 0.931 |
| Decision Tree | 0.764 | 0.766 | 0.771 | 0.768 | 0.770 | 0.768 | 0.885 | 0.899 |
| AdaBoost | 0.730 | 0.763 | 0.769 | 0.766 | 0.768 | 0.767 | 0.885 | 0.895 |
| Random Forest\* | 0.811 | 0.814 | 0.827 | 0.826 | 0.826 | 0.826 | 0.914 | 0.949 |
| **XGBoost\*** | 0.813 | **0.825** | **0.839** | **0.839** | **0.839** | **0.839** | **0.920** | **0.955** |

Metrics are **macro-averaged** over the three bands; ROC-AUC is one-vs-rest macro. Logistic Regression (C = 10,
balanced class weights) converged in 258 iterations. Most errors are between neighbouring bands (Economy ↔ Mid-range,
Mid-range ↔ Luxury), never Economy ↔ Luxury in large numbers.

**Decision threshold:** by default the most probable band wins. Treating Luxury as the positive class, XGBoost at a
0.5 threshold gives precision 0.87 / recall 0.88 / specificity 0.93; raising the threshold trades recall for precision.
The app lets the user move the threshold (bonus).

![Logistic regression diagnostics](../results/figures/logreg_diagnostics.png)

### 5.3 Decision trees, depth and pruning
The best regression tree uses `min_samples_leaf = 20` (unlimited depth); the best classification tree `max_depth = 10`.
Depth study (5-fold CV): the regression tree's validation RMSLE is best at depth 10 (0.468) and worsens to 0.537 for
an unlimited tree whose training RMSLE is 0.05 — overfitting. Cost-complexity pruning with `ccp_alpha = 3e-4` cuts the
classification tree from ~2,800 to ~190 leaves and *improves* validation F1 (0.764 → 0.776); stronger pruning underfits.
The first splits of a depth-3 tree use area, bathrooms, property type and location (thresholds are on the standardised
scale).

![Decision tree](../results/figures/decision_tree.png)
![Depth and pruning](../results/figures/tree_depth_pruning.png)

### 5.4 Advanced extension: Random Forest and XGBoost
*Random Forest* averages many deep trees trained on bootstrap samples with random feature subsets (bagging → lower
variance). *XGBoost* adds trees sequentially, each fitted to the gradient of the loss of the current ensemble, with
shrinkage, row/column subsampling, L1/L2 regularisation and native missing-value handling. Both were compared under
identical conditions (same pipeline, splits and tuning budget). **XGBoost is best on both tasks** and was selected
automatically; it is also 70× smaller than the Random Forest.

![Model comparison](../results/figures/model_comparison.png)
![SHAP](../results/figures/shap_global.png)

### 5.5 Clustering
Inputs: log-area, bedrooms, bathrooms, floor, years to delivery (imputed, IQR-capped, standardised) + one-hot property
group and region. Price is **not** an input.
* **K-Means++:** k scanned from 2 to 10 with the elbow and silhouette methods; k = 3 has the best silhouette among
  k ≥ 3 (0.275; k = 2 only separates villas from the rest).
* **Hierarchical (4,000-listing sample):** ward (silhouette 0.253) > average (0.242) > complete (0.208) > single
  (0.043; one cluster with 99.95 % of points — chaining).
* **DBSCAN\*** (extension): eps scanned; eps = 1.0 gives 9 dense clusters with 12 % noise points (silhouette 0.175).

| Segment | Listings | Median area | Beds | Top type | Top region | In compound | Median price |
|---|---|---|---|---|---|---|---|
| Mid-size apartments, East Cairo | 5,291 | 165 m² | 3 | Apartment | East Cairo | 48 % | 2.40 M |
| Compact chalets, North Coast | 5,506 | 124 m² | 3 | Chalet | North Coast | 63 % | 2.40 M |
| Large villas, East Cairo | 5,947 | 357 m² | 4 | Stand Alone Villa | East Cairo | 70 % | 8.00 M |

Apartments and chalets have the same median price but are different markets (city living vs holiday homes); villas
cost 3.3× more. Only K-Means can assign new listings, so the app uses K-Means++ for new records.

![k selection](../results/figures/kmeans_k_selection.png)
![Clusters](../results/figures/clusters_pca.png)
![Dendrogram](../results/figures/dendrogram.png)

## 6. Experiments (E01–E10)
Training split only, same 5-fold CV splits, one factor changed at a time. Reference models: Linear Regression, XGBoost,
Logistic Regression. Full tables: `results/experiments/`, discussion: `notebooks/03_Experiments.ipynb`.

| Exp. | Comparison | Result (CV) | Decision |
|---|---|---|---|
| E01 | median+"Missing" vs mean+most-frequent vs KNN vs XGBoost native NaN | all within 0.01 RMSLE; KNN helps Linear slightly (0.436 → 0.425) but is ~40× slower; native NaN best for XGBoost (0.392) | median + "Missing" |
| E02 | keep vs cap (IQR / Z) vs remove outliers from training folds | capping: no change; removing IQR outliers deletes 11.6 % of rows and drops R² from 0.64 to 0.38 | keep valid extremes |
| E03 | no scaling vs standard vs min-max | Logistic without scaling does not converge in 300 iterations, F1 0.725 vs 0.780; Linear unaffected; min-max worst for K-Means | standardise |
| E04 | original vs + engineered vs SelectKBest(25) | engineered: Linear 0.462 → 0.436, XGBoost 0.400 → 0.394, Logistic F1 0.773 → 0.780; selection hurts (F1 0.710) | engineered, no selection |
| E05 | no PCA vs PCA 95 % (34 comps) vs 10 comps | PCA hurts all models (XGBoost 0.394 → 0.431, Logistic F1 0.780 → 0.721) | no PCA (visualisation only) |
| E06 | default vs tuned | see 5.1 / 5.2 — largest gains for Decision Tree (0.537 → 0.457) and AdaBoost (0.486 → 0.449; F1 0.730 → 0.763) | tuned |
| E07 | single tree vs AdaBoost (same depth, same folds) | regression RMSLE 0.493 → 0.474 (depth-6 trees); classification F1 0.671 → 0.755 (depth-3 trees); regressor overfits with 400 trees at lr = 1.0 | boosting (and XGBoost overall) |
| E08 | K-Means random vs K-Means++ (10 seeds, n_init = 1) | same best inertia; K-Means++ slightly lower mean inertia (44,824 vs 44,866) and fewer iterations (13.9 vs 14.9) — small gain because the 3 groups are well separated | K-Means++ |
| E09 | K-Means++ vs agglomerative (same 4,000 listings, k = 3) | K-Means++ silhouette 0.275 / CH 1,962 vs ward 0.253 / 1,552; ward slightly better Davies–Bouldin (1.34 vs 1.36) | K-Means++ deployed (can assign new listings) |
| E10 | one-hot vs ordinal vs target encoding (City, Compound) | ordinal ruins linear models (0.436 → 0.536) but suits XGBoost (0.386); target encoding best for XGBoost (0.385 vs 0.394) | one-hot (best for linear, clear for SHAP); target encoding for XGBoost = future work |

## 7. Application
Streamlit web app (`streamlit run app/app.py`) with 8 pages: Overview, Data Explorer, Predict a Property (manual entry,
model selection, price + band probabilities + segment + SHAP explanation), Batch Prediction (CSV upload → validation →
predictions → download), Model Comparison, Clustering, Decision Threshold, Explainability.

The app loads the saved pipelines (no retraining) and validates every input: reordered / re-cased columns, missing
columns, extra columns, blanks and "Unknown", non-numeric or impossible numbers, unseen categories, and files without
the expected columns all produce clear messages instead of crashes.

### 7.1 Application screenshots
**Overview** — project goal, dataset size, cleaning audit and price-band definition.

![Overview page](screenshots/01_overview.png)

**Data Explorer** — filters by region, property type and maximum price, with summary statistics and interactive charts.

![Data Explorer page](screenshots/02_data_explorer.png)

**Predict a Property** — manual entry of a new listing (default values: a 150 m² apartment in New Cairo, other fields
unknown) with model selection; output: price, price band with class probabilities, market segment with its profile,
and the SHAP explanation of this prediction.

![Predict a Property page](screenshots/03_predict_property.png)

**Batch Prediction** — `data/samples/sample_input.csv` (25 listings) uploaded; predictions shown and exportable as CSV.

![Batch prediction with a clean file](screenshots/04_batch_prediction.png)

**Live-testing input** — `data/samples/sample_messy_input.csv`: an extra column, text in numeric fields, a negative
value, an unknown property type ("Castle"), an unseen city, compound and payment option, and an empty row. Every problem
is reported as a warning and the remaining rows are still predicted.

![Batch prediction with a messy file](screenshots/05_batch_messy_input.png)

**Unsupported file** — `data/samples/sample_wrong_columns.csv` has none of the expected columns: a clear error message,
no crash.

![Batch prediction with wrong columns](screenshots/06_batch_wrong_columns.png)

**Model Comparison** — CV and test metrics of every model, predicted-vs-actual plots, confusion matrices and the
experiment results.

![Model Comparison page](screenshots/07_model_comparison.png)

**Clustering** — elbow and silhouette curves, segment profiles, PCA view (K-Means, hierarchical or DBSCAN colouring),
linkage comparison and dendrogram.

![Clustering page](screenshots/08_clustering.png)

**Decision Threshold (bonus)** — threshold slider for one band (one-vs-rest) on the labelled test set.

![Decision Threshold page](screenshots/09_decision_threshold.png)

**Explainability (bonus)** — global SHAP importance and the dependence of the prediction on area.

![Explainability page](screenshots/10_explainability.png)

## 8. Bonus challenges
| Challenge | Implementation | Evidence |
|---|---|---|
| **Explainable AI** | SHAP TreeExplainer on the tree models: global importance + dependence plot, and a per-prediction explanation on the Predict page | app pages "Explainability" and "Predict"; notebook 02 §7 |
| **Automatic model selection** | `src/train.py` ranks all tuned candidates by 5-fold CV score (RMSLE / macro-F1), saves the winner as `best_*.joblib`, records it in `metadata.json`; the app pre-selects it | `models/metadata.json` |
| **Dynamic decision threshold** | one-vs-rest threshold slider on the labelled test set with precision, recall, specificity, F1, confusion matrix and the precision–recall curve | app page "Decision Threshold" |

**Limitations:** SHAP values are in log-price units; the threshold tool works one band at a time (one-vs-rest).

## 9. Technologies
Python 3.12 · pandas · NumPy · scikit-learn (Pipeline, ColumnTransformer, models, CV/search) · XGBoost · SHAP ·
SciPy (dendrogram) · Plotly, Matplotlib, Seaborn · Streamlit · joblib · Jupyter.

## 10. Limitations and future work
* Asking prices from 2022; prices must be re-scaled or the model retrained on current listings.
* The down-payment rule may remove a few genuinely cheap listings and miss down-payments close to the real price.
* Large residual error (~28 % MAPE) remains: the data has no exact location, age, view or amenities.
* Hierarchical clustering runs on a 4,000-listing sample because of its O(n²) memory.

## 11. Team roles
| Member | Main responsibility |
|---|---|
| 1 | Problem definition, data collection, documentation |
| 2 | Data audit and cleaning (`src/cleaning.py`) |
| 3 | EDA and visualisation (notebook 01) |
| 4 | Preprocessing pipeline and experiments E01–E05 |
| 5 | Supervised models, tuning, E06–E07, extension models |
| 6 | Clustering (K-Means++, hierarchical, DBSCAN), E08–E09 |
| 7 | Streamlit application, SHAP, threshold tool, testing |

*(Replace the numbers with names. Every member must be able to explain the whole project.)*

## 12. Source code
See `README.md` for setup, training and launch instructions. Repository structure: `src/` (code), `app/` (application),
`notebooks/` (analysis), `models/` (trained pipelines), `results/` (all metrics), `data/samples/` (test CSVs),
`tests/` (automated tests).
