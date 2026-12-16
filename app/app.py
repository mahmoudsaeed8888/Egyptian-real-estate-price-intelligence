"""Streamlit app — Egyptian Real Estate Price Intelligence System.

Launch from the project root:   streamlit run app/app.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import BAND_LABELS, EXPERIMENTS_DIR, INPUT_COLUMNS, PROCESSED_DIR, RESULTS_DIR, SAMPLES_DIR  # noqa: E402
from src.predict import SHAP_MODELS, Artifacts, shap_explain  # noqa: E402

st.set_page_config(page_title="Egypt Real Estate Intelligence", page_icon="🏠", layout="wide")


# --------------------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner="Loading trained models…")
def load_artifacts():
    return Artifacts()


@st.cache_data
def load_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def egp(x):
    return f"{x:,.0f} EGP"


try:
    A = load_artifacts()
except FileNotFoundError:
    st.error("Trained models were not found. Run `python -m src.train` once, then restart the app.")
    st.stop()

meta = A.meta
data = load_csv(PROCESSED_DIR / "clean_full.csv")
reg_res = load_csv(RESULTS_DIR / "regression_results.csv")
clf_res = load_csv(RESULTS_DIR / "classification_results.csv")

PAGES = ["🏠 Overview", "📊 Data Explorer", "🔮 Predict a Property", "📁 Batch Prediction (CSV)",
         "🏆 Model Comparison", "🧩 Clustering", "🎚️ Decision Threshold", "🔍 Explainability (SHAP)"]
page = st.sidebar.radio("Navigate", PAGES)
st.sidebar.markdown("---")
st.sidebar.caption(f"Auto-selected models (by 5-fold CV):\n\n• Regression: **{meta['best_regressor']}**"
                   f"\n\n• Classification: **{meta['best_classifier']}**\n\nTrained: {meta['trained_at']}")


def model_pickers(key: str):
    reg_names, clf_names = list(A.regressors), list(A.classifiers)
    c1, c2 = st.columns(2)
    reg = c1.selectbox("Regression model (price)", reg_names,
                       index=reg_names.index(meta["best_regressor"]), key=f"reg_{key}")
    clf = c2.selectbox("Classification model (price band)", clf_names,
                       index=clf_names.index(meta["best_classifier"]), key=f"clf_{key}")
    return reg, clf


def show_messages(errors, warnings):
    for e in errors:
        st.error(e)
    for w in warnings:
        st.warning(w)


# =========================================================================== pages
if page == PAGES[0]:
    st.title("🏠 Egyptian Real Estate Price Intelligence System")
    st.markdown(
        "An end-to-end machine-learning system for the Egyptian housing market. "
        "From a property's characteristics it:\n"
        "1. **Estimates the asking price** in EGP (regression),\n"
        "2. **Classifies the price band** — Economy / Mid-range / Luxury (classification),\n"
        "3. **Assigns a market segment** of similar properties (clustering).\n\n"
        "**Intended users:** buyers checking whether a listing is fairly priced, sellers and brokers "
        "pricing a new listing, and developers studying market segments.")
    b = meta["price_bands"]
    c = st.columns(4)
    c[0].metric("Clean listings", f"{len(data):,}" if data is not None else "-")
    c[1].metric("Train / test rows", f"{meta['train_rows']:,} / {meta['test_rows']:,}")
    c[2].metric("Market segments (K-Means++)", meta["n_clusters"])
    c[3].metric("Price-band cut-offs", f"{b['low_high']/1e6:.1f}M / {b['mid_high']/1e6:.1f}M")
    st.info(f"**Price bands** (tertiles of training prices): Economy < {egp(b['low_high'])} ≤ Mid-range "
            f"< {egp(b['mid_high'])} ≤ Luxury.")
    st.subheader("Data cleaning audit")
    audit = load_csv(RESULTS_DIR / "cleaning_audit.csv")
    if audit is not None:
        st.dataframe(audit, hide_index=True, use_container_width=True)
    st.subheader("Workflow")
    st.markdown("`New data → Input validation → Saved preprocessing pipeline → Trained model → "
                "Prediction / analysis → Results`")
    st.caption("Data: Egypt Houses Price (Kaggle, scraped from Egyptian listing sites, 2022). "
               "Prices are asking prices, not transaction prices.")

elif page == PAGES[1]:
    st.title("📊 Data Explorer")
    df = data.copy()
    c1, c2, c3 = st.columns(3)
    regions = c1.multiselect("Region", sorted(df["Region"].dropna().unique()))
    types = c2.multiselect("Property type", sorted(df["Type"].dropna().unique()))
    pmax = c3.slider("Max price (M EGP)", 1, int(df["Price"].max() / 1e6), 50)
    if regions:
        df = df[df["Region"].isin(regions)]
    if types:
        df = df[df["Type"].isin(types)]
    df = df[df["Price"] <= pmax * 1e6]
    k = st.columns(4)
    k[0].metric("Listings", f"{len(df):,}")
    k[1].metric("Median price", egp(df["Price"].median()) if len(df) else "-")
    k[2].metric("Median area", f"{df['Area'].median():.0f} m²" if len(df) else "-")
    k[3].metric("Median price / m²", egp((df["Price"] / df["Area"]).median()) if len(df) else "-")
    if len(df):
        t1, t2 = st.columns(2)
        t1.plotly_chart(px.box(df, x="Region", y="Price", color="Region", points=False, log_y=True,
                               title="Price distribution by region (log scale)",
                               labels={"Price": "Price (EGP)"}), use_container_width=True)
        t2.plotly_chart(px.pie(df, names="Type", title="Share of listings by property type", hole=.35),
                        use_container_width=True)
        s = df.sample(min(3000, len(df)), random_state=0)
        t1.plotly_chart(px.scatter(s, x="Area", y="Price", color="Type_Group", log_y=True, opacity=.6,
                                   title="Price vs area", labels={"Area": "Area (m²)", "Price": "Price (EGP)"}),
                        use_container_width=True)
        t2.plotly_chart(px.histogram(df, x=np.log10(df["Price"]), nbins=60,
                                     title="Distribution of log10(price)",
                                     labels={"x": "log10(Price in EGP)"}), use_container_width=True)
        st.subheader("Summary statistics")
        st.dataframe(df[["Price", "Area", "Bedrooms", "Bathrooms", "Level_Num", "Years_To_Delivery"]]
                     .describe().T.round(1), use_container_width=True)

elif page == PAGES[2]:
    st.title("🔮 Predict a Property")
    reg_name, clf_name = model_pickers("single")
    K = A.known
    with st.form("single"):
        c1, c2, c3 = st.columns(3)
        typ = c1.selectbox("Type", K["Type"], index=K["Type"].index("Apartment"))
        city = c2.selectbox("City / area", K["City"], index=K["City"].index("New Cairo - El Tagamoa"))
        compound = c3.selectbox("Compound", ["Unknown", "Not in Compound"] +
                                [x for x in K["Compound"] if x != "Not in Compound"])
        area = c1.number_input("Area (m²)", min_value=0.0, max_value=5000.0, value=150.0, step=5.0)
        beds = c2.number_input("Bedrooms", min_value=0, max_value=20, value=3)
        baths = c3.number_input("Bathrooms", min_value=0, max_value=20, value=2)
        level = c1.selectbox("Floor level", ["Unknown", "Ground"] + [str(i) for i in range(1, 10)] + ["10+", "Highest"])
        furnished = c2.selectbox("Furnished", ["Unknown", "No", "Yes"])
        payment = c3.selectbox("Payment option", ["Unknown", "Cash", "Installment", "Cash or Installment"])
        delivery = c1.selectbox("Delivery date", ["Unknown", "Ready to move", "soon", "within 6 months",
                                                  "2023", "2024", "2025", "2026", "2027"])
        term = c2.selectbox("Finishing", ["Unknown", "Finished", "Semi Finished", "Not Finished", "Core & Shell"])
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        row = pd.DataFrame([{"Type": typ, "Bedrooms": beds, "Bathrooms": baths, "Area": area,
                             "Furnished": furnished, "Level": level, "Compound": compound,
                             "Payment_Option": payment, "Delivery_Date": delivery,
                             "Delivery_Term": term, "City": city}])
        res, errors, warnings = A.predict(row, reg_name, clf_name)
        show_messages(errors, warnings)
        if res is not None:
            r = res.iloc[0]
            c = st.columns(3)
            c[0].metric("Estimated price", f"{r['Predicted_Price_EGP'] / 1e6:,.2f} M EGP")
            st.caption(f"≈ {egp(r['Predicted_Price_EGP'])}")
            c[1].metric("Price band", r["Predicted_Band"], f"{max(r[f'P({b})'] for b in BAND_LABELS):.0%} confidence")
            c[2].metric("Market segment", f"Cluster {r['Cluster']}")
            st.caption(f"Segment: **{r['Cluster_Name']}**")
            probs = pd.DataFrame({"Band": BAND_LABELS, "Probability": [r[f"P({b})"] for b in BAND_LABELS]})
            st.plotly_chart(px.bar(probs, x="Band", y="Probability", range_y=[0, 1], color="Band",
                                   title=f"Class probabilities ({clf_name})"), use_container_width=True)
            prof = A.profiles[A.profiles["Cluster"] == r["Cluster"]]
            st.markdown("**Profile of this segment (training data):**")
            st.dataframe(prof, hide_index=True, use_container_width=True)
            if reg_name in SHAP_MODELS:
                with st.expander("Why this price? (SHAP explanation)", expanded=True):
                    X = A.prepared(row)
                    vals, names, base = shap_explain(A.regressors[reg_name], X, "regression")
                    contrib = pd.DataFrame({"feature": names, "shap": vals[0]})
                    contrib = contrib.reindex(contrib["shap"].abs().sort_values(ascending=False).index).head(12)
                    contrib["effect"] = np.where(contrib["shap"] > 0, "raises price", "lowers price")
                    fig = px.bar(contrib[::-1], x="shap", y="feature", color="effect", orientation="h",
                                 title="Top feature contributions (log-price units; +0.1 ≈ +10.5% price)",
                                 color_discrete_map={"raises price": "#2a9d8f", "lowers price": "#e76f51"})
                    fig.update_yaxes(categoryorder="array", categoryarray=list(contrib["feature"][::-1]))
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("Feature names ending in _Missing mean the field was left unknown.")
            else:
                st.caption("SHAP explanations are available for tree models (XGBoost, Random Forest, Decision Tree).")

elif page == PAGES[3]:
    st.title("📁 Batch Prediction (CSV)")
    st.markdown("Upload a CSV with these columns (any order, extra columns ignored, missing values allowed): "
                f"`{', '.join(INPUT_COLUMNS)}`")
    sample = SAMPLES_DIR / "sample_input.csv"
    if sample.exists():
        st.download_button("Download a sample CSV", sample.read_bytes(), "sample_input.csv", "text/csv")
    reg_name, clf_name = model_pickers("batch")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up, dtype=str)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the file as CSV: {exc}")
            st.stop()
        st.write(f"Read **{len(raw)}** rows × **{raw.shape[1]}** columns.")
        res, errors, warnings = A.predict(raw, reg_name, clf_name)
        show_messages(errors, warnings)
        if res is not None:
            st.success(f"Predicted {len(res)} rows.")
            st.dataframe(res, use_container_width=True)
            st.download_button("⬇️ Download predictions", res.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv", type="primary")
            st.plotly_chart(px.histogram(res, x="Predicted_Band", color="Predicted_Band",
                                         title="Predicted price bands in this file"), use_container_width=True)

elif page == PAGES[4]:
    st.title("🏆 Model Comparison")
    st.caption("Same train/test split and the same 5-fold CV splits for every model. Models are selected "
               "on CV scores; the test set is used only for the final report.")
    t1, t2, t3 = st.tabs(["Regression", "Classification", "Experiments E01–E10"])
    with t1:
        cols = ["model", "cv_RMSLE_default", "cv_RMSLE_tuned", "test_MAE", "test_RMSE", "test_R2",
                "test_R2_log", "test_MAPE_%", "fit_time_s", "infer_ms_per_1000", "size_kb"]
        st.dataframe(reg_res[cols].round(3), hide_index=True, use_container_width=True)
        st.plotly_chart(px.bar(reg_res.melt("model", ["cv_RMSLE_default", "cv_RMSLE_tuned"]),
                               x="model", y="value", color="variable", barmode="group",
                               title="E06 · Default vs tuned (5-fold CV RMSLE, lower is better)"),
                        use_container_width=True)
        preds = load_csv(RESULTS_DIR / "regression_test_predictions.csv")
        m = st.selectbox("Predicted vs actual for", list(A.regressors))
        fig = px.scatter(x=preds["actual"], y=preds[m], log_x=True, log_y=True, opacity=.4,
                         labels={"x": "Actual price (EGP)", "y": "Predicted price (EGP)"},
                         title=f"{m}: predicted vs actual (test set)")
        lo, hi = preds["actual"].min(), preds["actual"].max()
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="perfect", line=dict(dash="dash")))
        st.plotly_chart(fig, use_container_width=True)
    with t2:
        cols = ["model", "cv_F1_default", "cv_F1_tuned", "test_Accuracy", "test_Precision_macro",
                "test_Recall_macro", "test_F1_macro", "test_Specificity_macro", "test_ROC_AUC_ovr_macro",
                "fit_time_s", "size_kb"]
        st.dataframe(clf_res[cols].round(3), hide_index=True, use_container_width=True)
        st.caption("Multiclass metrics use macro averaging; ROC-AUC is one-vs-rest macro.")
        m = st.selectbox("Confusion matrix for", list(A.classifiers))
        cm = np.array(json.loads(clf_res.set_index("model").loc[m, "confusion_matrix"]))
        st.plotly_chart(px.imshow(cm, text_auto=True, x=BAND_LABELS, y=BAND_LABELS, color_continuous_scale="Blues",
                                  labels=dict(x="Predicted", y="Actual"), title=f"{m} — test confusion matrix"),
                        use_container_width=True)
    with t3:
        files = sorted(EXPERIMENTS_DIR.glob("E*.csv")) + sorted(EXPERIMENTS_DIR.glob("tree_*.csv"))
        if not files:
            st.info("Run `python -m src.experiments` to generate experiment results.")
        for f in files:
            with st.expander(f.stem.replace("_", " ")):
                st.dataframe(pd.read_csv(f).round(4), hide_index=True, use_container_width=True)

elif page == PAGES[5]:
    st.title("🧩 Market Segments (Clustering)")
    st.caption("Clustering uses property characteristics only — price and price band are NOT inputs. "
               "Prices are shown afterwards only to interpret the segments.")
    k_scan = load_csv(RESULTS_DIR / "kmeans_k_scan.csv")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(k_scan, x="k", y="inertia", markers=True, title="Elbow method (inertia)"),
                    use_container_width=True)
    c2.plotly_chart(px.line(k_scan, x="k", y="silhouette", markers=True, title="Silhouette score by k"),
                    use_container_width=True)
    st.success(f"Chosen k = {meta['n_clusters']} (best silhouette for k ≥ 3).")
    st.subheader("Segment profiles")
    st.dataframe(A.profiles.round(2), hide_index=True, use_container_width=True)
    viz = load_csv(RESULTS_DIR / "cluster_viz_sample.csv")
    method = st.radio("Colour by", ["KMeans", "Hierarchical (ward)", "DBSCAN"], horizontal=True)
    st.plotly_chart(px.scatter(viz, x="PC1", y="PC2", color=viz[method].astype(str), opacity=.6,
                               hover_data=["Type", "Price"], title=f"{method} clusters in PCA space (4,000-listing sample)"),
                    use_container_width=True)
    st.subheader("Hierarchical clustering — linkage comparison")
    st.dataframe(load_csv(RESULTS_DIR / "hierarchical_linkages.csv").round(3), hide_index=True)
    fig_path = RESULTS_DIR / "figures" / "dendrogram.png"
    if fig_path.exists():
        st.image(str(fig_path), caption="Ward dendrogram (600-listing sample)")

elif page == PAGES[6]:
    st.title("🎚️ Dynamic Decision Threshold")
    st.markdown("Treat one band as the *positive* class (one-vs-rest) and change the probability threshold. "
                "Results are computed on the **labelled test set**.")
    probs = load_csv(RESULTS_DIR / "classification_test_probabilities.csv")
    c1, c2, c3 = st.columns(3)
    m = c1.selectbox("Model", list(A.classifiers), index=list(A.classifiers).index(meta["best_classifier"]))
    target = c2.selectbox("Positive class", BAND_LABELS, index=2)
    thr = c3.slider("Threshold", 0.05, 0.95, 0.50, 0.05)
    k = BAND_LABELS.index(target)
    y_true = (probs["actual"] == k).astype(int)
    p = probs[f"{m}|{k}"]
    y_pred = (p >= thr).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum()); fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum()); tn = int(((y_pred == 0) & (y_true == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    k4 = st.columns(4)
    k4[0].metric("Precision", f"{prec:.3f}"); k4[1].metric("Recall", f"{rec:.3f}")
    k4[2].metric("Specificity", f"{spec:.3f}"); k4[3].metric("F1", f"{f1:.3f}")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.imshow([[tn, fp], [fn, tp]], text_auto=True, x=[f"not {target}", target],
                              y=[f"not {target}", target], color_continuous_scale="Blues",
                              labels=dict(x="Predicted", y="Actual"), title=f"Confusion matrix @ {thr:.2f}"),
                    use_container_width=True)
    grid = np.linspace(0.05, 0.95, 19)
    curve = pd.DataFrame({"threshold": grid,
                          "precision": [((p >= t) & (y_true == 1)).sum() / max((p >= t).sum(), 1) for t in grid],
                          "recall": [((p >= t) & (y_true == 1)).sum() / max(y_true.sum(), 1) for t in grid]})
    fig = px.line(curve.melt("threshold"), x="threshold", y="value", color="variable",
                  title="Precision / recall trade-off")
    fig.add_vline(x=thr, line_dash="dash")
    c2.plotly_chart(fig, use_container_width=True)
    st.caption("Example: a buyer looking for under-priced luxury properties may raise the threshold for "
               "'Luxury' to get fewer but more reliable alerts (higher precision, lower recall).")

elif page == PAGES[7]:
    st.title("🔍 Explainability (SHAP)")
    st.markdown("Global feature effects of the tree models, computed with SHAP TreeExplainer on 500 "
                "training listings. Individual explanations are on the *Predict a Property* page.")
    c1, c2 = st.columns(2)
    m = c1.selectbox("Model", [x for x in SHAP_MODELS if x in A.regressors])
    task = c2.radio("Task", ["regression", "classification (Luxury)"], horizontal=True)

    @st.cache_data(show_spinner="Computing SHAP values…")
    def global_shap(model_name, task_name):
        sample = data.sample(500, random_state=0)
        if task_name == "regression":
            vals, names, _ = shap_explain(A.regressors[model_name], sample, "regression")
        else:
            vals, names, _ = shap_explain(A.classifiers[model_name], sample, "classification", 2)
        imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(vals).mean(axis=0)})
        return imp.sort_values("mean_abs_shap", ascending=False).head(20), vals, names, sample

    imp, vals, names, sample = global_shap(m, task)
    st.plotly_chart(px.bar(imp[::-1], x="mean_abs_shap", y="feature", orientation="h",
                           title="Global importance: mean |SHAP value|", height=620), use_container_width=True)
    area_cols = [i for i, n in enumerate(names) if n in ("Area", "Log_Area")]
    if area_cols:
        # Area enters the model twice (Area and Log_Area); their SHAP values add up to the total effect of area.
        area_effect = vals[:, area_cols].sum(axis=1)
        st.plotly_chart(px.scatter(x=sample["Area"], y=area_effect, opacity=.5,
                                   labels={"x": "Area (m²)", "y": "SHAP value of area (Area + Log_Area)"},
                                   title="Dependence: how area pushes the prediction"), use_container_width=True)
