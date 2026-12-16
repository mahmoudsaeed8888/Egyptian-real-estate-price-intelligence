"""Generate the project notebooks (run from the project root):

    python notebooks/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

SETUP = """import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.max_columns", 50); pd.set_option("display.width", 200)"""


def build(name, cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, src in cells:
        src = src.strip("\n")
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nbf.write(nb, HERE / name)
    print("wrote", name)


md = lambda s: ("md", s)  # noqa: E731
code = lambda s: ("code", s)  # noqa: E731

# =========================================================================== 01 EDA
eda = [
    md("""# 01 · Problem, Data Audit, Preprocessing and EDA
**Egyptian Real Estate Price Intelligence System** — Advanced Machine Learning project, Benha National University.

## 1. Problem definition
Egyptian property prices are opaque: the same 150 m² apartment can be listed at very different prices depending on the
area, compound, finishing and delivery date. Buyers cannot tell whether a listing is fairly priced, and sellers/brokers
price listings by intuition.

| Task | Target | Prediction time | Practical value |
|---|---|---|---|
| **Regression** | `Price` — asking price in EGP | when a listing is created (before any offer) | fair-price estimate for buyers, pricing aid for sellers |
| **Classification** | `Price_Band` — Economy / Mid-range / Luxury (tertiles of *training* prices) | same | quick market positioning; alerts for a segment |
| **Clustering** | market segments of similar properties | same | understand the supply mix, find comparable listings |

**Intended users:** home buyers, sellers, brokers and developers.
**Inputs available at prediction time:** every listing attribute *except* the price (type, rooms, area, level, furnishing,
compound, payment option, delivery date, finishing, city). `Price_Band` is derived from `Price`, so neither is ever used as
an input → no target leakage. Clustering uses property characteristics only."""),
    code(SETUP + """
import plotly.express as px, plotly.graph_objects as go, plotly.io as pio
pio.renderers.default = "notebook_connected"
from src.config import RAW_CSV
from src.cleaning import clean_training_data, standardize, UNKNOWN_TOKENS, JUNK_CITIES
raw = pd.read_csv(RAW_CSV, dtype=str, encoding="utf-8-sig")
raw.columns = [c.strip() for c in raw.columns]
print(raw.shape); raw.head()"""),
    md("""## 2. Data source and description
* **Source:** *Egypt Houses Price* dataset on Kaggle (`mohammedaltet/egypt-houses-price`), scraped in 2022 from Egyptian
  property-listing websites. **Licence:** "Data files © Original Authors" — public, used here for education only.
* **Size:** 27,361 rows × 12 columns (≥ 10,000 × 10 ✔), mixing numerical and categorical variables.

| Column | Meaning | Type |
|---|---|---|
| Type | property type (Apartment, Chalet, Villa…) | categorical |
| Price | asking price in EGP — **regression target** | numeric |
| Bedrooms / Bathrooms | number of rooms | numeric (stored as text) |
| Area | built-up area in m² | numeric |
| Furnished | Yes / No / Unknown | categorical |
| Level | floor (Ground, 1–10, 10+, Highest) | ordinal text |
| Compound | compound name (560 values) | high-cardinality categorical |
| Payment_Option | Cash / Installment / both | categorical |
| Delivery_Date | Ready to move / soon / year | mixed |
| Delivery_Term | finishing level | categorical |
| City | city / district (183 values) | high-cardinality categorical |

**Limitations:** asking prices (not transaction prices); 2022 prices (before the 2023–24 EGP devaluation); missing values
coded as the text "Unknown"; Area seems capped at 998 m² by the source site."""),
    md("## 3. Data quality audit\n### 3.1 Data types — every column is text in the raw file"),
    code("""raw.dtypes.to_frame("dtype").T"""),
    md("### 3.2 Missing values — real NaN *and* disguised ('Unknown', 'Unknown Payment', trailing spaces)"),
    code("""def disguised_missing(s):
    v = s.astype("string").str.strip().str.lower()
    return v.isna() | v.isin(UNKNOWN_TOKENS)
miss = pd.DataFrame({"true NaN": raw.isna().sum(), "NaN + 'Unknown'": raw.apply(disguised_missing).sum()})
miss["% missing"] = (100 * miss["NaN + 'Unknown'"] / len(raw)).round(1)
miss.sort_values("% missing", ascending=False)"""),
    md("""**Possible causes:** `Compound`, `Level`, `Delivery_Date`, `Furnished` are *optional fields* on the listing websites — the
seller simply did not fill them (missing *not* at random: e.g. villas have no floor `Level`). `Price`, `Area`, rooms are
missing for a few hundred listings (scraping failures). Because missingness itself carries information, the main pipeline
imputes categorical gaps with an explicit **'Missing'** category (compared in E01)."""),
    code("""lvl = raw.assign(level_missing=disguised_missing(raw["Level"]))
lvl.groupby("Type")["level_missing"].mean().sort_values().round(2).to_frame("share of Level missing")"""),
    md("### 3.3 Duplicates, inconsistent entries and invalid records"),
    code("""print("exact duplicate rows:", raw.duplicated().sum())
print("Type spellings:", raw["Type"].value_counts().to_dict())
print("Scraping junk in City:", raw["City"].isin(JUNK_CITIES).sum(), "rows ->", sorted(JUNK_CITIES))
print("Bedrooms stored as '3' and '3.0' and '10+':", raw["Bedrooms"].value_counts().head(8).to_dict())
price = pd.to_numeric(raw["Price"], errors="coerce")
print("Prices below 100,000 EGP (rent / down-payments, not sale prices):", (price < 1e5).sum())
area = pd.to_numeric(raw["Area"], errors="coerce")
print("Areas below 25 m² (impossible for a home):", (area < 25).sum())"""),
    md("""### 3.4 Cleaning (stateless, `src/cleaning.py`) and its effect on dataset size
Row-level fixes that learn nothing from the data are applied before splitting: unify spellings, convert numbers,
'Unknown' → NaN, impossible values → NaN, drop duplicates / rows without a valid target. Statistics-based steps
(imputation, encoding, scaling, outlier caps, PCA) are inside the sklearn pipeline and fitted on training folds only."""),
    code("""df, audit = clean_training_data(raw)
audit["removed"] = (-audit["rows"].diff()).fillna(0).astype(int)
audit"""),
    md("""### 3.5 Hidden invalid labels: down-payments posted as prices
Price per m² should have one peak per market. Instead it has **two**, and the small peak sits almost exactly **10×
below** the main one — many sellers typed the *down-payment* (typically 10 %) instead of the total price, e.g. a
300 m² villa in Mountain View Hyde Park "for" 100,000 EGP. Such a label is not an outlier but an *invalid record*."""),
    code("""from src.cleaning import fit_price_reference, invalid_price_mask
ppm2 = df["Price"] / df["Area"]
fig = px.histogram(x=np.log10(ppm2.dropna()), nbins=90, title="Price per m² before removing down-payment listings (log10 scale)",
                   labels={"x": "log10(price per m² in EGP)"})
fig.add_vline(x=np.log10(2500), line_dash="dash", annotation_text="~2,500 (10% of 25,000)")
fig.add_vline(x=np.log10(25000), line_dash="dash", annotation_text="~25,000")
fig.show()
ref = fit_price_reference(df)          # illustration on all rows; src/train.py fits it on the training split only
bad = invalid_price_mask(df, ref)
print(f"flagged: {bad.sum()} listings ({bad.mean():.1%}) — price/m² < 0.3x or > 5x comparable listings (same region & property group)")
print("share flagged by payment option:"); print(df.assign(bad=bad).groupby(df["Payment_Option"].fillna("Unknown"))["bad"].mean().round(3))
px.histogram(x=np.log10(ppm2[~bad].dropna()), nbins=90, title="Price per m² after the rule — one peak",
             labels={"x": "log10(price per m² in EGP)"}).show()"""),
    md("""Flagged listings are most common for 'Cash or Installment' / off-plan developer listings — exactly where
advertising the down-payment is common practice. The rule is applied **after** the train/test split with medians from
the training split (no leakage). The final audit, including this step:"""),
    code("""final_audit = pd.read_csv(ROOT/"results/cleaning_audit.csv"); final_audit
"""),
    code("""df = pd.read_csv(ROOT/"data/processed/clean_full.csv")   # final clean data used for EDA and modelling
print(df.shape)"""),
    md("""**Unnecessary variables:** the raw `Level` and `Delivery_Date` strings are replaced by numeric `Level_Num` and
`Years_To_Delivery` (+ a `Delivery_Status` category); nothing else is dropped because every column is informative.

### 3.6 Feature engineering
| New feature | Definition | Why |
|---|---|---|
| `Level_Num` | Ground→0, 10+→10, Highest→11 | floor as a number |
| `Years_To_Delivery`, `Delivery_Status` | year − 2022; Ready / Within 1 year / Off-plan | off-plan units are cheaper |
| `Total_Rooms`, `Area_Per_Room`, `Bath_Per_Bed` | ratios of size and rooms | spaciousness / luxury level |
| `Log_Area` | log(1+Area) | area is right-skewed |
| `Region` | 183 cities → 9 regions | groups rare cities, reduces cardinality |
| `Is_Compound` | compound vs not | gated compounds have a premium |
| `Type_Group` | Apartment / Chalet / Villa | coarse type for clustering |"""),
    code("""df[["Type","Area","Bedrooms","Bathrooms","Level_Num","Years_To_Delivery","Delivery_Status","Area_Per_Room","Region","Is_Compound","Price"]].head()"""),
    md("### 3.7 Before vs after preprocessing"),
    code("""before = raw.apply(disguised_missing).mean().rename("before")
after = df[[c for c in raw.columns]].isna().mean().rename("after")
cmp_ = (100 * pd.concat([before, after], axis=1)).round(1).reset_index(names="column").melt("column", var_name="stage", value_name="% missing")
px.bar(cmp_, x="column", y="% missing", color="stage", barmode="group",
       title="Missing values before (incl. 'Unknown') vs after cleaning").show()
tb = pd.concat([raw["Type"].value_counts().rename("before"), df["Type"].value_counts().rename("after")], axis=1).fillna(0)
tb"""),
    md("""**Interpretation:** cleaning does not hide missingness — it makes it *explicit* (the 'Unknown' strings were already
missing values). Duplicates and inconsistent spellings ('Twin house' vs 'Twin House', 'Standalone Villa' vs 'Stand Alone
Villa') are merged, so category counts become reliable. The remaining NaNs are handled by the pipeline's imputers."""),
    md("""### 3.8 Outlier audit (IQR and Z-score)
We **detect** outliers with both rules but do **not** delete valid extreme listings: a 20 M EGP villa on the North Coast
is real, not an error. Only impossible values (prices < 100k EGP, areas < 25 m²) were treated as invalid above.
E02 compares capping / removal against keeping all valid observations."""),
    code("""rows = []
for col in ["Price","Area","Bedrooms","Bathrooms","Area_Per_Room"]:
    v = df[col].dropna()
    q1, q3 = v.quantile([.25,.75]); iqr = q3-q1
    z = (v - v.mean())/v.std()
    rows.append({"feature": col, "IQR outliers": int(((v<q1-1.5*iqr)|(v>q3+1.5*iqr)).sum()),
                 "|z|>3 outliers": int((z.abs()>3).sum()),
                 "|z|>3 on log scale": int((((np.log1p(v)-np.log1p(v).mean())/np.log1p(v).std()).abs()>3).sum()),
                 "skewness": round(v.skew(),2)})
pd.DataFrame(rows)"""),
    code("""fig = px.box(df, x="Type_Group", y="Price", color="Type_Group", log_y=True, points="outliers",
             title="Box plot: price outliers by property group (log scale)", labels={"Price":"Price (EGP)"})
fig.show()"""),
    md("""On the raw scale thousands of listings are 'outliers' because prices are strongly right-skewed (skew ≈ 6); on the
**log scale** almost none are. Hence the regressors are trained on `log(1+Price)` and errors are reported in EGP.

## 4. Exploratory analysis — 12 analytical questions"""),
    md("### Q1. How are asking prices distributed? *(histogram)*"),
    code("""fig = px.histogram(df, x="Price", nbins=120, title="Q1a · Price distribution (EGP)", labels={"Price":"Price (EGP)"})
fig.show()
px.histogram(df, x=np.log10(df["Price"]), nbins=80, title="Q1b · Distribution of log10(price)",
             labels={"x":"log10(price in EGP)"}).show()
df["Price"].describe(percentiles=[.1,.25,.5,.75,.9,.99]).round(0)"""),
    md("### Q2. Which regions are the most expensive per square metre? *(bar)*"),
    code("""df["Price_per_m2"] = df["Price"]/df["Area"]
q2 = df.groupby("Region").agg(median_ppm2=("Price_per_m2","median"), listings=("Price","size")).sort_values("median_ppm2").reset_index()
px.bar(q2, x="median_ppm2", y="Region", orientation="h", text="listings",
       title="Q2 · Median price per m² by region (bar labels = number of listings)",
       labels={"median_ppm2":"Median price per m² (EGP)"}).show()
q2"""),
    md("### Q3. What property types make up the market? *(pie)*"),
    code("""px.pie(df, names="Type", title="Q3 · Share of listings by property type", hole=.3).show()"""),
    md("### Q4. How does price differ across property types? *(box)*"),
    code("""order = df.groupby("Type")["Price"].median().sort_values().index
px.box(df, x="Type", y="Price", log_y=True, category_orders={"Type": list(order)}, points=False,
       title="Q4 · Price by property type (log scale)", labels={"Price":"Price (EGP)"}).show()
df.groupby("Type")["Price"].median().sort_values().map("{:,.0f}".format)"""),
    md("### Q5. How strongly does area drive price, and does the relation differ by property group? *(scatter)*"),
    code("""s = df.dropna(subset=["Area"]).sample(5000, random_state=1)
px.scatter(s, x="Area", y="Price", color="Type_Group", log_x=True, log_y=True, opacity=.5, 
           title="Q5 · Price vs area (log–log, 5,000-listing sample)", labels={"Area":"Area (m²)","Price":"Price (EGP)"}).show()
print("Spearman correlation Area–Price by group:")
print(df.groupby("Type_Group").apply(lambda g: g["Area"].corr(g["Price"], method="spearman")).round(3))"""),
    md("### Q6. Are off-plan properties cheaper than ready ones? *(line)*"),
    code("""q6 = df.dropna(subset=["Years_To_Delivery"]).groupby(["Years_To_Delivery","Type_Group"])["Price_per_m2"].median().reset_index()
px.line(q6, x="Years_To_Delivery", y="Price_per_m2", color="Type_Group", markers=True,
        title="Q6 · Median price per m² vs years until delivery",
        labels={"Years_To_Delivery":"Years until delivery (0 = ready)","Price_per_m2":"Median price per m² (EGP)"}).show()"""),
    md("### Q7. How does the finishing mix change with the delivery horizon? *(area)*"),
    code("""q7 = (df.dropna(subset=["Years_To_Delivery","Delivery_Term"]).groupby(["Years_To_Delivery","Delivery_Term"]).size()
        .groupby(level=0).apply(lambda s: s/s.sum()).rename("share").reset_index(level=[1,2]).reset_index(drop=True))
px.area(q7, x="Years_To_Delivery", y="share", color="Delivery_Term",
        title="Q7 · Finishing mix by delivery horizon (share of listings)",
        labels={"Years_To_Delivery":"Years until delivery","share":"Share of listings"}).show()"""),
    md("### Q8. Do gated compounds command a price premium? *(grouped bar)*"),
    code("""q8 = df.assign(Compound_Status=df["Is_Compound"].fillna("Unknown")).groupby(["Region","Compound_Status"])["Price_per_m2"].median().reset_index()
px.bar(q8, x="Region", y="Price_per_m2", color="Compound_Status", barmode="group",
       title="Q8 · Median price per m²: in compound vs not vs unknown",
       labels={"Price_per_m2":"Median price per m² (EGP)"}).show()"""),
    md("### Q9. Which cities combine large supply with high prices? *(bubble)*"),
    code("""q9 = df.groupby("City").agg(listings=("Price","size"), median_ppm2=("Price_per_m2","median"),
                            median_area=("Area","median"), region=("Region","first")).query("listings >= 40").reset_index()
px.scatter(q9, x="listings", y="median_ppm2", size="median_area", color="region", hover_name="City", log_x=True,
           title="Q9 · Supply vs price per m² by city (bubble size = median area)",
           labels={"listings":"Number of listings (log)","median_ppm2":"Median price per m² (EGP)"}).show()"""),
    md("### Q10. Does the floor level affect apartment prices? *(line)*"),
    code("""apt = df[df["Type_Group"]=="Apartment"].dropna(subset=["Level_Num"])
q10 = apt.groupby("Level_Num").agg(median_ppm2=("Price_per_m2","median"), n=("Price","size")).reset_index()
px.line(q10, x="Level_Num", y="median_ppm2", markers=True, text="n",
        title="Q10 · Apartments: median price per m² by floor (labels = listings)",
        labels={"Level_Num":"Floor (0 = ground, 11 = highest)","median_ppm2":"Median price per m² (EGP)"}).show()"""),
    md("### Q11. Are cash-only listings different from instalment listings? *(bar)*"),
    code("""q11 = df.groupby("Payment_Option", dropna=False).agg(median_price=("Price","median"), share_offplan=("Delivery_Status", lambda s: (s=="Off-plan").mean())).reset_index()
q11["Payment_Option"] = q11["Payment_Option"].fillna("Unknown")
px.bar(q11, x="Payment_Option", y="median_price", text=q11["share_offplan"].map("{:.0%} off-plan".format),
       title="Q11 · Median price by payment option", labels={"median_price":"Median price (EGP)"}).show()"""),
    md("### Q12. How are the numeric features correlated? *(heatmap)*"),
    code("""num = df[["Price","Area","Bedrooms","Bathrooms","Level_Num","Years_To_Delivery","Area_Per_Room","Bath_Per_Bed"]].copy()
num["log_Price"] = np.log1p(num.pop("Price"))
corr = num.corr(method="spearman").round(2)
px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Q12 · Spearman correlation").show()"""),
    md("### Insight numbers (used in the summary below)"),
    code("""ins = {}
r = df.groupby("Region")["Price_per_m2"].median()
ins["most expensive region / m²"] = (r.idxmax(), round(r.max()))
ins["cheapest region / m²"] = (r.idxmin(), round(r.min()))
ins["villa vs apartment median price ratio"] = round(df[df.Type_Group=="Villa"].Price.median()/df[df.Type_Group=="Apartment"].Price.median(), 2)
g = df.dropna(subset=["Delivery_Status"]).groupby("Delivery_Status")["Price_per_m2"].median()
ins["median price/m² by delivery status"] = g.round(0).to_dict()
c = df.groupby(df["Is_Compound"].fillna("Unknown"))["Price_per_m2"].median()
ins["median price/m² compound vs not"] = c.round(0).to_dict()
ins["Spearman(log area, log price)"] = round(np.log1p(df.Area).corr(np.log1p(df.Price), method="spearman"), 3)
ins["share of listings in East Cairo + North Coast"] = round(df.Region.isin(["East Cairo","North Coast"]).mean(), 3)
ins"""),
    md("""## 5. Key insights (actionable)
1. **Location dominates.** Median price per m² ranges from ~7,900 EGP (other governorates) to ~26,500 EGP on the
   **North Coast** — more than 3×. North Coast and East Cairo hold ~64 % of all listings and are the two most expensive
   markets (Q2, Q9) → location (City / Region / Compound) must be encoded carefully; rare cities are grouped.
2. **Compound premium.** Inside a gated compound the median price per m² is ~22,100 EGP vs ~10,000 EGP outside —
   about **2.2×** (Q8). Listings with an *unknown* compound sit in between (~13,100), so "not given" is informative and is
   kept as its own category instead of being imputed with the most frequent value.
3. **Size is the second driver** (Spearman log-area vs log-price ≈ 0.74; Q5, Q12), and the slope differs between
   apartments, chalets and villas → interactions favour tree ensembles over one linear fit.
4. **Off-plan is *not* cheaper per m².** Off-plan units (2+ years to delivery) list at a *higher* median price per m²
   (~20,700) than ready units (~17,800) (Q6): new launches are concentrated in premium new compounds (New Capital,
   North Coast). A buyer comparing prices must compare like with like (same compound and delivery horizon).
5. **Villas cost ~3.7× apartments** (median price), and property type alone separates most Economy from Luxury
   listings (Q4) — type and area appear as the first splits of the decision tree.
6. **Extreme skew** (Q1, skewness ≈ 6): prices span 130 k to 240 M EGP → model log-price and judge errors relatively
   (RMSLE / MAPE) so a few 100 M+ villas do not dominate the metric.
7. **Data-quality insight:** ~17 % of listings advertise the down-payment as the price (two peaks in price per m²,
   §3.5), mostly "Cash or Installment" listings (31 % of them). A portal could flag such listings automatically with the
   same rule.

Q7 (finishing mix by delivery horizon), Q10 (floor level) and Q11 (payment option) are read directly from the charts
above.

## 6. Preprocessing decisions (details and comparisons in `03_Experiments.ipynb`)
* **Split:** 80/20 train/test, stratified on price deciles; test set used only for the final report.
* **Missing values:** numeric → median, categorical → explicit 'Missing' category (E01 compares mean/most-frequent and KNN).
* **Outliers:** keep valid extremes; log-transform the target (E02 compares IQR/Z capping and removal).
* **Encoding:** one-hot for low-cardinality, one-hot with rare levels grouped (min frequency 20) for City/Compound
  (E10 compares ordinal and target encoding).
* **Scaling:** standardisation for linear models / K-Means (E03 compares none vs standard vs min-max).
* **Class balance:** the price bands are tertiles of the training prices, so classes are balanced by construction
  (≈ 33 % each) — no resampling needed; `class_weight='balanced'` is still in the logistic-regression search space.
* Everything is wrapped in `Pipeline` + `ColumnTransformer` (`src/pipeline.py`), fitted on training data only and saved
  with the model, so the app applies exactly the same transformations at inference."""),
    code("""from src.pipeline import build_preprocessor
train = pd.read_csv(ROOT/"data/processed/train.csv")
pre = build_preprocessor().fit(train)
Z = pre.transform(train)
print("encoded feature matrix:", Z.shape)
print("first feature names:", list(pre.get_feature_names_out()[:15]))
print("Band balance in training data:", train["Price_Band"].value_counts(normalize=True).round(3).to_dict())"""),
]

# =========================================================================== 02 models
models_nb = [
    md("""# 02 · Models and Evaluation
Results come from `python -m src.train` (5-fold CV + Randomized/Grid search on the training split, final evaluation on
the untouched test split). This notebook loads the saved models and results — nothing is selected on the test set."""),
    code(SETUP + """
import json, joblib, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_curve, auc
from src.config import MODELS_DIR, RESULTS_DIR, EXPERIMENTS_DIR, BAND_LABELS, FIGURES_DIR
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
meta = json.loads((MODELS_DIR/"metadata.json").read_text())
regs = joblib.load(MODELS_DIR/"regressors.joblib"); clfs = joblib.load(MODELS_DIR/"classifiers.joblib")
train = pd.read_csv(ROOT/"data/processed/train.csv"); test = pd.read_csv(ROOT/"data/processed/test.csv")
reg_res = pd.read_csv(RESULTS_DIR/"regression_results.csv"); clf_res = pd.read_csv(RESULTS_DIR/"classification_results.csv")
print({k: meta[k] for k in ["best_regressor","best_classifier","price_bands","n_clusters","train_rows","test_rows"]})"""),
    md("""## 1. Regression — predicting the price
### 1.1 Linear Regression
**Fitting objective:** ordinary least squares minimises the sum of squared residuals
$\\min_\\beta \\sum_i (y_i - x_i^\\top\\beta)^2$ with $y = \\log(1+\\text{Price})$. Fitting on the log scale turns
multiplicative price effects (e.g. "+20 % in a compound") into additive ones and stops a few very expensive villas from
dominating the squared loss."""),
    code("""lr = regs["Linear Regression"]
pred = lr.predict(test); y = test["Price"].values
res_log = np.log1p(y) - np.log1p(np.clip(pred, 0, None))
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
ax[0].scatter(y, pred, s=5, alpha=.3); ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].plot([y.min(), y.max()], [y.min(), y.max()], "r--"); ax[0].set(title="Predicted vs actual (test)", xlabel="Actual price (EGP)", ylabel="Predicted price (EGP)")
ax[1].scatter(np.log1p(pred), res_log, s=5, alpha=.3); ax[1].axhline(0, color="r", ls="--")
ax[1].set(title="Residuals vs fitted (log scale)", xlabel="log predicted price", ylabel="residual (log)")
sns.histplot(res_log, bins=80, ax=ax[2]); ax[2].set(title="Residual distribution (log scale)", xlabel="residual")
plt.tight_layout(); plt.savefig(FIGURES_DIR/"linreg_diagnostics.png", dpi=120); plt.show()
err = test.assign(abs_pct_err=np.abs(pred - y)/y)
print("Median absolute % error by property group:"); print(err.groupby("Type_Group")["abs_pct_err"].median().round(3))
print("\\nWorst-predicted region (median abs % error):"); print(err.groupby("Region")["abs_pct_err"].median().sort_values(ascending=False).round(3).head(4))"""),
    md("""**Error analysis:** residuals are centred on 0 on the log scale but have heavy tails: the linear model cannot express
interactions (an extra 100 m² is worth far more on the North Coast than in a small city), so it under-predicts the most
expensive listings and over-predicts cheap ones (the residuals fan out). Tree ensembles below fix most of this.

### 1.2 All regressors (same split, same CV folds)"""),
    code("""cols = ["model","cv_RMSLE_default","cv_RMSLE_tuned","test_MAE","test_MSE","test_RMSE","test_R2","test_R2_log","test_MAPE_%","fit_time_s","infer_ms_per_1000","size_kb","best_params"]
reg_res[cols].round(3)"""),
    code("""preds = pd.read_csv(RESULTS_DIR/"regression_test_predictions.csv")
names = [c for c in preds.columns if c != "actual"]
fig, axes = plt.subplots(1, len(names), figsize=(4*len(names), 4), sharey=True)
for a, n in zip(axes, names):
    a.scatter(preds["actual"], preds[n], s=4, alpha=.25); a.set_xscale("log"); a.set_yscale("log")
    a.plot([1e5, 3e8], [1e5, 3e8], "r--"); a.set_title(n); a.set_xlabel("actual")
axes[0].set_ylabel("predicted"); plt.tight_layout(); plt.savefig(FIGURES_DIR/"reg_pred_vs_actual.png", dpi=110); plt.show()"""),
    md("""## 2. Classification — predicting the price band
Bands are tertiles of the *training* prices (Economy / Mid-range / Luxury), so the classes are balanced. Metrics are
**macro-averaged** (each class weighs the same); ROC-AUC is one-vs-rest macro.

### 2.1 Logistic Regression
Multinomial logistic regression models $P(\\text{band}=k\\mid x) = \\text{softmax}(W x + b)_k$ and is fitted by
minimising the cross-entropy (log-loss) with L2 regularisation (strength $1/C$, tuned)."""),
    code("""lg = clfs["Logistic Regression"]
proba = lg.predict_proba(test); yt = test["Price_Band"].values
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
ConfusionMatrixDisplay.from_predictions(yt, proba.argmax(1), display_labels=BAND_LABELS, ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_title("Confusion matrix (test)")
for k, lab in enumerate(BAND_LABELS):
    fpr, tpr, _ = roc_curve(yt == k, proba[:, k]); ax[1].plot(fpr, tpr, label=f"{lab} (AUC={auc(fpr, tpr):.3f})")
ax[1].plot([0,1],[0,1],"k--"); ax[1].set(title="One-vs-rest ROC curves", xlabel="FPR", ylabel="TPR"); ax[1].legend()
for k, lab in enumerate(BAND_LABELS):
    sns.kdeplot(proba[yt == k, 2], ax=ax[2], label=f"true {lab}", fill=True, alpha=.3)
ax[2].set(title="Predicted P(Luxury) by true band", xlabel="P(Luxury)"); ax[2].legend()
plt.tight_layout(); plt.savefig(FIGURES_DIR/"logreg_diagnostics.png", dpi=120); plt.show()
pd.DataFrame(proba[:8].round(3), columns=[f"P({b})" for b in BAND_LABELS]).assign(true=[BAND_LABELS[i] for i in yt[:8]])"""),
    md("""**Decision threshold.** By default the band with the highest probability wins (equivalent to a 0.5 threshold for a
binary problem). Treating *Luxury* as the positive class we can move the threshold: raising it gives fewer but more
reliable 'Luxury' predictions (higher precision, lower recall). The app's **Decision Threshold** page does this
interactively on the test set."""),
    code("""rows = []
y_lux = (yt == 2)
for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    p = proba[:, 2] >= t
    tp = (p & y_lux).sum(); fp = (p & ~y_lux).sum(); fn = (~p & y_lux).sum(); tn = (~p & ~y_lux).sum()
    rows.append({"threshold": t, "precision": tp/max(tp+fp,1), "recall": tp/max(tp+fn,1), "specificity": tn/(tn+fp)})
pd.DataFrame(rows).round(3)"""),
    md("### 2.2 All classifiers"),
    code("""cols = ["model","cv_F1_default","cv_F1_tuned","test_Accuracy","test_Precision_macro","test_Recall_macro","test_F1_macro","test_Specificity_macro","test_ROC_AUC_ovr_macro","fit_time_s","size_kb","convergence","best_params"]
clf_res[cols].round(3)"""),
    md("""## 3. Decision Trees — depth, pruning and overfitting
A tree splits the feature space greedily to minimise impurity (Gini / entropy for classification, squared error for
regression). Without limits it memorises the training data. Below: train vs validation score as depth grows, and
cost-complexity pruning (`ccp_alpha`)."""),
    code("""depth = pd.read_csv(EXPERIMENTS_DIR/"tree_depth_study.csv"); prune = pd.read_csv(EXPERIMENTS_DIR/"tree_pruning_study.csv")
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
x = depth["max_depth"].astype(str)
ax[0].plot(x, depth["reg_train_RMSLE"], "o-", label="train"); ax[0].plot(x, depth["reg_val_RMSLE"], "o-", label="validation")
ax[0].set(title="Regression tree: RMSLE vs max_depth", xlabel="max_depth", ylabel="RMSLE (lower = better)"); ax[0].legend()
ax[1].plot(x, depth["clf_train_F1"], "o-", label="train"); ax[1].plot(x, depth["clf_val_F1"], "o-", label="validation")
ax[1].set(title="Classification tree: macro-F1 vs max_depth", xlabel="max_depth"); ax[1].legend()
ax[2].semilogx(prune["ccp_alpha"].replace(0, 1e-6), prune["train_F1"], "o-", label="train")
ax[2].semilogx(prune["ccp_alpha"].replace(0, 1e-6), prune["val_F1"], "o-", label="validation")
ax2 = ax[2].twinx(); ax2.semilogx(prune["ccp_alpha"].replace(0, 1e-6), prune["n_leaves"], "k:", label="leaves"); ax2.set_ylabel("leaves")
ax[2].set(title="Cost-complexity pruning (classifier)", xlabel="ccp_alpha (0 plotted at 1e-6)"); ax[2].legend(loc="lower left")
plt.tight_layout(); plt.savefig(FIGURES_DIR/"tree_depth_pruning.png", dpi=120); plt.show()
depth.round(3)"""),
    code("""from sklearn.tree import plot_tree, DecisionTreeClassifier
from src.pipeline import make_clf_pipeline
small = make_clf_pipeline(DecisionTreeClassifier(max_depth=3, random_state=42)).fit(train, train["Price_Band"])
fn = [n.replace("_infrequent_sklearn", "_other") for n in small.named_steps["pre"].get_feature_names_out()]
plt.figure(figsize=(22, 8))
plot_tree(small.named_steps["model"], feature_names=fn, class_names=BAND_LABELS, filled=True, rounded=True, fontsize=9)
plt.title("Representative decision tree (max_depth=3) for the price band"); plt.savefig(FIGURES_DIR/"decision_tree.png", dpi=110, bbox_inches="tight"); plt.show()"""),
    md("""**Reading the tree:** the first splits use area (spaciousness), property type and location (region / city) — the
same drivers found in the EDA. **Depth study:** training error keeps falling as the tree deepens, but validation RMSLE is
best at depth 10 (0.468) and rises to 0.537 for an unlimited tree whose training RMSLE is 0.05 — classic overfitting.
For the classifier, validation F1 peaks around depth 15 (0.778) while training F1 reaches 0.99. **Pruning:**
`ccp_alpha = 3e-4` shrinks the tree from ~2,800 to ~190 leaves and *improves* validation F1 (0.764 → 0.776); stronger
pruning underfits (7 leaves → F1 0.668).

## 4. AdaBoost vs a single tree
AdaBoost fits a sequence of shallow trees; each new tree focuses on the samples the previous ones got wrong
(re-weighting), and predictions are a weighted vote. `n_estimators` controls how many trees, `learning_rate` shrinks
each tree's contribution (smaller → needs more trees but generalises better)."""),
    code("""grid = pd.read_csv(EXPERIMENTS_DIR/"E07_adaboost_grid.csv")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.heatmap(grid.pivot(index="learning_rate", columns="n_estimators", values="reg_cv_RMSLE"), annot=True, fmt=".3f", cmap="viridis_r", ax=ax[0])
ax[0].set_title("AdaBoost regressor: CV RMSLE (lower = better)")
sns.heatmap(grid.pivot(index="learning_rate", columns="n_estimators", values="clf_cv_F1_macro"), annot=True, fmt=".3f", cmap="viridis", ax=ax[1])
ax[1].set_title("AdaBoost classifier: CV macro-F1")
plt.tight_layout(); plt.savefig(FIGURES_DIR/"adaboost_grid.png", dpi=120); plt.show()
pd.read_csv(EXPERIMENTS_DIR/"E07_ensemble.csv").round(4)"""),
    md("""## 5. Advanced extension — Random Forest and XGBoost
* **Random Forest** (bagging): many deep trees, each trained on a bootstrap sample and a random subset of features; the
  average of decorrelated trees has much lower variance than one tree.
* **XGBoost** (gradient boosting): trees are added sequentially, each fitted to the *gradient* of the loss of the current
  ensemble, with shrinkage, column/row subsampling and L1/L2 regularisation on leaf weights. Unlike AdaBoost it
  optimises an explicit differentiable loss and handles missing values natively.

**Fair comparison:** identical preprocessing pipeline, identical train/test split and identical 5-fold CV splits, the
same tuning budget (RandomizedSearchCV, 25 candidates) for every model, model chosen by CV score only."""),
    code("""fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
r = reg_res.sort_values("cv_RMSLE_tuned")
ax[0].barh(r["model"], r["cv_RMSLE_tuned"], xerr=r["cv_RMSLE_tuned_std"]); ax[0].invert_yaxis()
ax[0].set(title="Regression: 5-fold CV RMSLE (tuned) ± std", xlabel="RMSLE (lower = better)")
c = clf_res.sort_values("cv_F1_tuned", ascending=False)
ax[1].barh(c["model"], c["cv_F1_tuned"], xerr=c["cv_F1_tuned_std"]); ax[1].invert_yaxis()
ax[1].set(title="Classification: 5-fold CV macro-F1 (tuned) ± std", xlabel="macro-F1 (higher = better)", xlim=(0.5, 1))
plt.tight_layout(); plt.savefig(FIGURES_DIR/"model_comparison.png", dpi=120); plt.show()
print("Automatically selected (CV):", meta["best_regressor"], "/", meta["best_classifier"])"""),
    md("""## 6. Clustering — market segments
Inputs: `Log_Area, Bedrooms, Bathrooms, Level_Num, Years_To_Delivery` (imputed, IQR-capped, standardised) +
one-hot `Type_Group` and `Region`. **Price and price band are excluded.** The number of clusters is chosen with the
elbow and silhouette methods — not forced to 3 bands.

### 6.1 K-Means++: choosing k"""),
    code("""k_scan = pd.read_csv(RESULTS_DIR/"kmeans_k_scan.csv")
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
ax[0].plot(k_scan.k, k_scan.inertia, "o-"); ax[0].set(title="Elbow (inertia)", xlabel="k")
ax[1].plot(k_scan.k, k_scan.silhouette, "o-"); ax[1].set(title="Silhouette (higher = better)", xlabel="k")
ax[2].plot(k_scan.k, k_scan.davies_bouldin, "o-"); ax[2].set(title="Davies–Bouldin (lower = better)", xlabel="k")
for a in ax: a.axvline(meta["n_clusters"], color="r", ls="--")
plt.tight_layout(); plt.savefig(FIGURES_DIR/"kmeans_k_selection.png", dpi=120); plt.show()
k_scan.round(3)"""),
    code("""pd.read_csv(EXPERIMENTS_DIR/"E08_initialization.csv").round(4)"""),
    md("""**Random vs K-Means++ initialisation (E08):** K-Means++ picks each new initial centroid with probability ∝ squared
distance to the nearest existing one, so the starting centroids are spread out. On this data (k = 3, well-separated
property groups) both methods reach the same best inertia; K-Means++ has a slightly lower mean inertia (44,824 vs
44,866) and needs one iteration less on average (13.9 vs 14.9). The advantage of K-Means++ is small here — it matters
more with larger k or less separated clusters — and it is still the safer default.

### 6.2 Hierarchical (agglomerative) clustering
Run on a representative random sample of 4,000 listings (the full O(n²) distance matrix of 20k rows is too large)."""),
    code("""from scipy.cluster.hierarchy import dendrogram
Lm = np.load(RESULTS_DIR/"linkage_matrix.npy")
plt.figure(figsize=(16, 5))
dendrogram(Lm, truncate_mode="lastp", p=40, leaf_rotation=90, color_threshold=Lm[-(meta["n_clusters"]-1), 2])
plt.title("Ward dendrogram (600-listing sample, last 40 merges)"); plt.ylabel("merge distance")
plt.savefig(FIGURES_DIR/"dendrogram.png", dpi=120, bbox_inches="tight"); plt.show()
pd.read_csv(RESULTS_DIR/"hierarchical_linkages.csv").round(3)"""),
    md("""**Linkage comparison:** *single* linkage chains points together and produces one giant cluster (high
`largest_cluster_share`), *average/complete* are in between, and *ward* (minimises within-cluster variance, like K-Means)
gives compact, balanced and interpretable segments.

### 6.3 K-Means++ vs hierarchical (E09) and DBSCAN"""),
    code("""display(pd.read_csv(EXPERIMENTS_DIR/"E09_clustering.csv").round(3))
display(pd.read_csv(RESULTS_DIR/"dbscan.csv").round(3))
viz = pd.read_csv(RESULTS_DIR/"cluster_viz_sample.csv")
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for a, col in zip(ax, ["KMeans", "Hierarchical (ward)", "DBSCAN"]):
    sns.scatterplot(data=viz, x="PC1", y="PC2", hue=viz[col].astype(str), s=8, ax=a, palette="tab10", legend=col != "DBSCAN")
    a.set_title(f"{col} (PCA projection)")
plt.tight_layout(); plt.savefig(FIGURES_DIR/"clusters_pca.png", dpi=120); plt.show()"""),
    md("### 6.4 Cluster profiles and interpretation"),
    code("""prof = pd.read_csv(RESULTS_DIR/"cluster_profiles.csv"); prof.round(2)"""),
    md("""The segments separate mainly by **property group, size and location/delivery** (e.g. compact ready apartments in
Cairo, coastal chalets, large villas in compounds, off-plan units). Median prices (not used for clustering) differ
strongly between segments, which confirms the segments are commercially meaningful. Only K-Means can assign new
listings to a segment (`predict`), so the app uses K-Means++ for new records; hierarchical clustering and DBSCAN are
used for analysis only.

## 7. Explainable AI (bonus) — SHAP"""),
    code("""from src.predict import shap_explain
best_tree = meta["best_regressor"] if meta["best_regressor"] in ("XGBoost","Random Forest","Decision Tree") else "Random Forest"
sample = train.sample(500, random_state=0)
vals, names, base = shap_explain(regs[best_tree], sample, "regression")
imp = pd.Series(np.abs(vals).mean(0), index=names).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
imp[::-1].plot.barh(ax=ax[0]); ax[0].set(title=f"Global importance — mean |SHAP| ({best_tree}, log-price units)")
area_cols = [i for i, n in enumerate(names) if n in ("Area", "Log_Area")]  # area enters twice; effects add up
ax[1].scatter(sample["Area"], vals[:, area_cols].sum(1), s=8, alpha=.5)
ax[1].set(title="SHAP dependence: area (Area + Log_Area)", xlabel="Area (m²)", ylabel="SHAP value (log price)")
plt.tight_layout(); plt.savefig(FIGURES_DIR/"shap_global.png", dpi=120); plt.show()
one = test.iloc[[0]]
v1, n1, b1 = shap_explain(regs[best_tree], one, "regression")
top = pd.Series(v1[0], index=n1).sort_values(key=np.abs, ascending=False).head(8)
print(f"Local explanation for one test listing — base log-price {b1:.2f}, prediction {np.expm1(b1 + v1[0].sum()):,.0f} EGP, actual {one.Price.iat[0]:,.0f} EGP")
top.round(3)"""),
]

# =========================================================================== 03 experiments
exp_nb = [
    md("""# 03 · Controlled Experiments E01–E10
All experiments use the **training split only**, the same 5-fold CV splits (`random_state=42`) and change **one factor at
a time**. Reference models: Linear Regression (sensitive to preprocessing), XGBoost (strong non-linear model; Random
Forest if XGBoost is unavailable) and Logistic Regression. Regression is scored by **RMSLE** (root-mean-squared error
of log prices ≈ typical relative error) and R² in EGP; classification by macro-F1. Generated by `python -m src.experiments`."""),
    code(SETUP + """
import matplotlib.pyplot as plt, seaborn as sns
from src.config import EXPERIMENTS_DIR, RESULTS_DIR, FIGURES_DIR
sns.set_theme(style="whitegrid")
E = lambda n: pd.read_csv(EXPERIMENTS_DIR/f"{n}.csv")
def bar(df, x, y, hue, title, lower_better=True):
    plt.figure(figsize=(11, 3.8)); sns.barplot(data=df, x=x, y=y, hue=hue)
    plt.title(title + (" (lower = better)" if lower_better else " (higher = better)")); plt.xticks(rotation=10)
    lo = df[y].min(); hi = df[y].max(); pad = (hi - lo) * 0.6 + 1e-3
    plt.ylim(max(lo - pad, 0), hi + pad * 0.3); plt.tight_layout(); plt.show()"""),
    md("## E01 · Missing-value treatment"),
    code("""e = E("E01_missing_values"); display(e.round(4))
bar(e[e.model != "Logistic Regression"], "strategy", "cv_RMSLE", "model", "E01 · CV RMSLE by imputation strategy")"""),
    md("""**Interpretation:** the three imputation strategies are within ~0.01 RMSLE of each other — only ~2 % of `Area` and
<1 % of the rooms are missing, so the numeric imputer matters little. KNN imputation helps the *linear* model slightly
(RMSLE 0.436 → 0.425) but is ~40× slower to fit. XGBoost's native NaN handling (the untreated baseline) is the best
XGBoost variant (0.392), because it learns the best branch for missing values at each split. Decision: keep the fast
**median + explicit 'Missing' category** in the shared pipeline (the categorical gaps — 40 % for Compound — are kept as
their own category, which EDA showed is informative)."""),
    md("## E02 · Outlier treatment vs keeping valid observations"),
    code("""e = E("E02_outliers"); display(e.round(4))
bar(e, "treatment", "cv_RMSLE", "model", "E02 · CV RMSLE by outlier treatment")"""),
    md("""**Interpretation:** removing 'outliers' from the training folds deletes genuine luxury properties, so the model never
learns that part of the market and its validation error on real (untrimmed) data does not improve. Capping input
features changes little because the target is already log-transformed. Decision: **keep all valid observations**,
log-transform the target, and only remove impossible values."""),
    md("## E03 · Scaling: none vs standardisation vs min-max"),
    code("""e = E("E03_scaling"); display(e.round(4))"""),
    md("""**Interpretation:** Linear Regression is invariant to scaling (identical scores — only the coefficients change).
Logistic Regression **without scaling hits the 300-iteration limit without converging** and loses ~5 F1 points
(0.725 vs 0.780); with standardisation it converges in ~140 iterations. For K-Means the clustering inputs are already on
comparable scales (log-area, room counts, years), so no-scaling and standardisation give similar silhouettes, while
min-max scaling is worse (0.19) — it squeezes the binary one-hot columns and the numeric columns into the same [0, 1]
range and lets the categorical columns dominate the distances. Trees need no scaling."""),
    md("## E04 · Original vs engineered vs selected features"),
    code("""e = E("E04_features"); display(e.round(4))
bar(e[e.model != "Logistic Regression"], "feature_set", "cv_RMSLE", "model", "E04 · CV RMSLE by feature set")"""),
    md("""**Interpretation:** the engineered features help every model: Linear Regression gains the most (RMSLE 0.462 → 0.436),
because it cannot build ratios / regions itself; XGBoost and Logistic Regression gain a little (0.400 → 0.394 and
F1 0.773 → 0.780). Keeping only the 25 columns with the highest mutual information clearly **hurts** (RMSLE 0.444 for
XGBoost, F1 0.710) — many one-hot location columns are individually weak but jointly important — and it is slower, because
the mutual-information scores are recomputed in every fold. Decision: original + engineered features, no selection."""),
    md("## E05 · With vs without PCA"),
    code("""e = E("E05_pca"); display(e.round(4))
ev = E("E05_pca_variance")
plt.figure(figsize=(9, 3.5)); plt.plot(ev.component, ev.cumulative, "o-", ms=3); plt.axhline(.95, color="r", ls="--")
plt.title("Cumulative explained variance of the encoded features"); plt.xlabel("components"); plt.ylabel("cumulative variance"); plt.show()"""),
    md("""**Interpretation:** the 203 encoded columns need 34 principal components for 95 % of the variance. PCA **hurts every
model** (XGBoost RMSLE 0.394 → 0.431, Logistic F1 0.780 → 0.721): the components with little variance that PCA drops
are mostly rare location dummies that carry price information, and rotated axes are harder for trees to split. PCA
makes fitting faster, and it is used for the 2-D cluster visualisations, but not for prediction."""),
    md("## E06 · Default vs tuned hyperparameters"),
    code("""r = pd.read_csv(RESULTS_DIR/"regression_results.csv"); c = pd.read_csv(RESULTS_DIR/"classification_results.csv")
e6 = pd.concat([r[["model","cv_RMSLE_default","cv_RMSLE_tuned","best_params"]].assign(task="regression"),
                c[["model","cv_F1_default","cv_F1_tuned","best_params"]].assign(task="classification")])
display(e6.round(4))
fig, ax = plt.subplots(1, 2, figsize=(15, 4))
r.set_index("model")[["cv_RMSLE_default","cv_RMSLE_tuned"]].plot.bar(ax=ax[0], rot=0, title="Regression CV RMSLE (lower = better)")
c.set_index("model")[["cv_F1_default","cv_F1_tuned"]].plot.bar(ax=ax[1], rot=0, title="Classification CV macro-F1 (higher = better)", ylim=(.5, 1))
plt.tight_layout(); plt.savefig(FIGURES_DIR/"E06_tuning.png", dpi=120); plt.show()"""),
    md("""**Interpretation:** tuning matters most for the single Decision Tree (CV RMSLE 0.537 → 0.457: an unlimited default
tree overfits; `min_samples_leaf = 20` fixes it) and for AdaBoost (RMSLE 0.486 → 0.449, F1 0.730 → 0.763). XGBoost
gains 0.017 RMSLE and 0.012 F1; Linear Regression has nothing meaningful to tune."""),
    md("## E07 · Single decision tree vs AdaBoost (same task, same folds)"),
    code("""display(E("E07_ensemble").round(4))"""),
    md("""**Interpretation:** on the same folds, AdaBoost beats a single tree of the same depth on both tasks: regression
RMSLE 0.493 → 0.474 (depth-6 trees), classification F1 0.671 → 0.755 (depth-3 trees). The heat-map (notebook 02)
shows the expected trade-off: the classifier keeps improving with more estimators and a larger learning rate, while the
regressor is best with ~100 trees and a small learning rate (0.1) and starts to overfit with 400 trees at lr = 1.0
(RMSLE 0.500). Training time grows linearly with `n_estimators`."""),
    md("## E08 · K-Means random vs K-Means++ initialisation (10 seeds, `n_init=1`)"),
    code("""display(E("E08_initialization").round(4))
runs = E("E08_init_runs")
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.boxplot(data=runs, x="init", y="inertia", ax=ax[0]); ax[0].set_title("Final inertia over 10 seeds")
sns.boxplot(data=runs, x="init", y="iterations", ax=ax[1]); ax[1].set_title("Iterations to converge")
plt.tight_layout(); plt.savefig(FIGURES_DIR/"E08_init.png", dpi=120); plt.show()"""),
    md("## E09 · K-Means++ vs hierarchical clustering (same 4,000 listings, same features, same k)"),
    code("""display(E("E09_clustering").round(4))"""),
    md("""**Interpretation:** K-Means++ has the best silhouette (0.275 vs 0.253 for ward) and Calinski–Harabasz score
(1,962 vs 1,552) and the most balanced clusters; ward has a slightly better Davies–Bouldin index (1.34 vs 1.36). The two
methods therefore give similar quality, but K-Means is faster, scales to all 16,744 training listings and can assign new
listings (`predict`), so it is deployed in the app; hierarchical clustering adds the dendrogram view."""),
    md("## E10 · Encoding of high-cardinality categories (City, Compound)"),
    code("""e = E("E10_encoding"); display(e.round(4))
bar(e[e.model != "Logistic Regression"], "encoding", "cv_RMSLE", "model", "E10 · CV RMSLE by encoding")"""),
    md("""**Interpretation:** the best encoding depends on the model. Ordinal codes impose a fake order on cities, which ruins
the **linear** models (RMSLE 0.436 → 0.536, F1 0.780 → 0.706), while **XGBoost** handles them well (0.386) because a
tree can isolate any code range. Target encoding (cross-fitted inside each training fold, so no leakage) is the best
for XGBoost (0.385 vs 0.394 with one-hot) and close for the linear models. We keep **one-hot with rare levels grouped**
as the shared pipeline because it is the best for the linear models and transparent for SHAP; using target encoding
for the XGBoost pipeline only is a possible ~2 % improvement (future work).

## Summary of decisions
| Experiment | Decision used in the final pipeline |
|---|---|
| E01 | median (numeric) + explicit 'Missing' category |
| E02 | keep valid extremes, log-transform the target, drop only impossible values |
| E03 | standardise for linear models and K-Means |
| E04 | original + engineered features |
| E05 | no PCA for prediction (PCA for visualisation only) |
| E06 | tuned hyperparameters (RandomizedSearchCV, 5-fold) |
| E07 | boosting > single tree |
| E08 | K-Means++ initialisation (small but consistent advantage) |
| E09 | K-Means++ deployed; hierarchical for analysis |
| E10 | one-hot with rare-level grouping (target encoding: future work for XGBoost) |"""),
]

if __name__ == "__main__":
    build("01_EDA_and_Preprocessing.ipynb", eda)
    build("02_Models_and_Evaluation.ipynb", models_nb)
    build("03_Experiments.ipynb", exp_nb)
