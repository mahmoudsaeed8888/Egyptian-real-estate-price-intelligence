"""Train, tune, evaluate and save every model.

Run:  python -m src.train
Produces: data/processed/*, models/*.joblib, results/*.csv|json
"""
from __future__ import annotations

import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, calinski_harabasz_score, confusion_matrix,
                             davies_bouldin_score, f1_score, mean_absolute_error,
                             mean_absolute_percentage_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import (GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)

from .cleaning import clean_training_data, fit_price_reference, invalid_price_mask
from .config import (BAND_LABELS, CATEGORICAL_HIGH, CATEGORICAL_LOW, CV_FOLDS, MODELS_DIR,
                     PROCESSED_DIR, RAW_CSV, RESULTS_DIR, SEED, TEST_SIZE)
from .pipeline import (CLF_GRIDS, REG_GRIDS, build_cluster_preprocessor, classifiers,
                       make_clf_pipeline, make_reg_pipeline, regressors)

warnings.filterwarnings("ignore")
N_ITER = int(os.environ.get("N_ITER", 25))
REG_SCORING = "neg_root_mean_squared_log_error"  # model selection metric (relative error)
CLF_SCORING = "f1_macro"


# --------------------------------------------------------------------------- data
def load_and_split():
    raw = pd.read_csv(RAW_CSV, dtype=str, encoding="utf-8-sig")
    df, audit = clean_training_data(raw)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    audit.to_csv(RESULTS_DIR / "cleaning_audit.csv", index=False)

    # Stratify the split on price deciles so train and test cover the same price range.
    strata = pd.qcut(df["Price"], 10, labels=False, duplicates="drop")
    train_idx, test_idx = train_test_split(df.index, test_size=TEST_SIZE, random_state=SEED,
                                           stratify=strata)
    train, test = df.loc[train_idx].copy(), df.loc[test_idx].copy()

    # Remove down-payment / mis-typed prices. Reference medians come from the training split only.
    ref = fit_price_reference(train)
    bad_tr, bad_te = invalid_price_mask(train, ref), invalid_price_mask(test, ref)
    train, test = train[~bad_tr].copy(), test[~bad_te].copy()
    audit.loc[len(audit)] = ("Drop down-payment / mistyped prices (price per m² < 0.3x or > 5x comparable "
                             "listings, medians from train split)", len(train) + len(test),
                             f"{int(bad_tr.sum())} train + {int(bad_te.sum())} test rows")
    audit.to_csv(RESULTS_DIR / "cleaning_audit.csv", index=False)
    df = pd.concat([train, test]).sort_index()
    (MODELS_DIR / "price_reference.json").write_text(json.dumps(ref, indent=1))

    # Price-band thresholds come from the TRAINING prices only (no test leakage).
    t1, t2 = np.quantile(train["Price"], [1 / 3, 2 / 3])
    bands = {"low_high": float(t1), "mid_high": float(t2), "labels": BAND_LABELS}
    for part in (train, test):
        part["Price_Band"] = price_to_band(part["Price"], bands)
    df.to_csv(PROCESSED_DIR / "clean_full.csv", index=False)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
    return train, test, bands, audit


def price_to_band(price: pd.Series, bands: dict) -> pd.Series:
    return pd.Series(np.select([price < bands["low_high"], price < bands["mid_high"]],
                               [0, 1], 2), index=price.index)


def model_size_kb(obj) -> float:
    path = MODELS_DIR / "_tmp_size.joblib"
    joblib.dump(obj, path)
    size = path.stat().st_size / 1024
    path.unlink()
    return round(size, 1)


def specificity_macro(y_true, y_pred, n_classes=3):
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    spec = []
    for k in range(n_classes):
        tn = cm.sum() - cm[k, :].sum() - cm[:, k].sum() + cm[k, k]
        fp = cm[:, k].sum() - cm[k, k]
        spec.append(tn / (tn + fp))
    return float(np.mean(spec))


def regression_metrics(y, pred):
    return {
        "MAE": mean_absolute_error(y, pred), "MSE": mean_squared_error(y, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))), "R2": r2_score(y, pred),
        "R2_log": r2_score(np.log1p(y), np.log1p(np.clip(pred, 0, None))),
        "MAPE_%": 100 * mean_absolute_percentage_error(y, pred),
    }


def classification_metrics(y, pred, proba):
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "Recall_macro": recall_score(y, pred, average="macro"),
        "F1_macro": f1_score(y, pred, average="macro"),
        "Specificity_macro": specificity_macro(y, pred),
        "ROC_AUC_ovr_macro": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
    }


def _search(pipe, grid, cv, scoring, prefix=""):
    grid = {prefix + k: v for k, v in grid.items()}
    n_combos = int(np.prod([len(v) for v in grid.values()]))
    if n_combos <= N_ITER:
        return GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=-1, refit=True)
    return RandomizedSearchCV(pipe, grid, n_iter=N_ITER, cv=cv, scoring=scoring, n_jobs=-1,
                              random_state=SEED, refit=True)


# --------------------------------------------------------------------------- supervised
def train_regression(train, test):
    X, y = train, train["Price"]
    Xt, yt = test, test["Price"]
    cv = KFold(CV_FOLDS, shuffle=True, random_state=SEED)
    rows, preds, models = [], {"actual": yt.values}, {}
    for name, model in regressors().items():
        print(f"[regression] {name}")
        default = make_reg_pipeline(model)
        d = cross_validate(default, X, y, cv=cv, scoring=REG_SCORING, n_jobs=-1)
        search = _search(make_reg_pipeline(model), REG_GRIDS[name], cv, REG_SCORING, "regressor__")
        t0 = time.perf_counter()
        search.fit(X, y)
        search_time = time.perf_counter() - t0
        best = search.best_estimator_
        t0 = time.perf_counter()
        best.fit(X, y)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = best.predict(Xt)
        infer_ms = 1000 * (time.perf_counter() - t0) / len(Xt) * 1000
        m = regression_metrics(yt, p)
        rows.append({"model": name, "cv_RMSLE_default": -d["test_score"].mean(),
                     "cv_RMSLE_tuned": -search.best_score_,
                     "cv_RMSLE_tuned_std": search.cv_results_["std_test_score"][search.best_index_],
                     **{f"test_{k}": v for k, v in m.items()},
                     "fit_time_s": fit_time, "search_time_s": search_time,
                     "infer_ms_per_1000": infer_ms, "size_kb": model_size_kb(best),
                     "best_params": json.dumps({k.replace("regressor__model__", ""): str(v)
                                                for k, v in search.best_params_.items()})})
        preds[name] = p
        models[name] = best
    return pd.DataFrame(rows), pd.DataFrame(preds), models


def train_classification(train, test):
    X, y = train, train["Price_Band"]
    Xt, yt = test, test["Price_Band"]
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    rows, probas, models = [], {"actual": yt.values}, {}
    for name, model in classifiers().items():
        print(f"[classification] {name}")
        default = make_clf_pipeline(model)
        d = cross_validate(default, X, y, cv=cv, scoring=CLF_SCORING, n_jobs=-1)
        search = _search(make_clf_pipeline(model), CLF_GRIDS[name], cv, CLF_SCORING)
        t0 = time.perf_counter()
        search.fit(X, y)
        search_time = time.perf_counter() - t0
        best = search.best_estimator_
        t0 = time.perf_counter()
        best.fit(X, y)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = best.predict_proba(Xt)
        infer_ms = 1000 * (time.perf_counter() - t0) / len(Xt) * 1000
        pred = proba.argmax(axis=1)
        m = classification_metrics(yt, pred, proba)
        conv = ""
        if name == "Logistic Regression":
            conv = f"n_iter={int(np.max(best.named_steps['model'].n_iter_))}"
        rows.append({"model": name, "cv_F1_default": d["test_score"].mean(),
                     "cv_F1_tuned": search.best_score_,
                     "cv_F1_tuned_std": search.cv_results_["std_test_score"][search.best_index_],
                     **{f"test_{k}": v for k, v in m.items()},
                     "fit_time_s": fit_time, "search_time_s": search_time,
                     "infer_ms_per_1000": infer_ms, "size_kb": model_size_kb(best),
                     "convergence": conv,
                     "best_params": json.dumps({k.replace("model__", ""): str(v)
                                                for k, v in search.best_params_.items()}),
                     "confusion_matrix": json.dumps(confusion_matrix(yt, pred).tolist())})
        for k in range(proba.shape[1]):
            probas[f"{name}|{k}"] = proba[:, k]
        models[name] = best
    return pd.DataFrame(rows), pd.DataFrame(probas), models


# --------------------------------------------------------------------------- clustering
def train_clustering(train):
    pre = build_cluster_preprocessor()
    Z = pre.fit_transform(train)
    rng = np.random.RandomState(SEED)
    sample_idx = rng.choice(len(Z), size=min(4000, len(Z)), replace=False)
    Zs = Z[sample_idx]

    rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED).fit(Z)
        lab = km.labels_[sample_idx]
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Zs, lab),
                     "davies_bouldin": davies_bouldin_score(Zs, lab),
                     "calinski_harabasz": calinski_harabasz_score(Zs, lab)})
    k_scan = pd.DataFrame(rows)
    # Choose k by silhouette among k>=3 (k=2 just splits villas vs apartments, too coarse to be useful).
    best_k = int(k_scan[k_scan.k >= 3].sort_values("silhouette", ascending=False).iloc[0]["k"])
    kmeans = KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=SEED).fit(Z)

    # Hierarchical clustering on a representative sample (O(n^2) memory).
    hier_rows, hier_labels = [], {}
    for link in ["ward", "complete", "average", "single"]:
        agg = AgglomerativeClustering(n_clusters=best_k, linkage=link).fit(Zs)
        lab = agg.labels_
        hier_labels[link] = lab
        hier_rows.append({"linkage": link, "silhouette": silhouette_score(Zs, lab),
                          "davies_bouldin": davies_bouldin_score(Zs, lab),
                          "calinski_harabasz": calinski_harabasz_score(Zs, lab),
                          "largest_cluster_share": np.bincount(lab).max() / len(lab)})
    hier = pd.DataFrame(hier_rows)
    linkage_matrix = linkage(Zs[:600], method="ward")

    # DBSCAN (advanced extension): density-based, finds its own number of clusters + noise.
    # eps scanned; pick the best silhouette among settings with 2-12 clusters and <= 25 % noise.
    db_rows, db_labels = [], {}
    for eps in [0.8, 1.0, 1.2, 1.5, 1.8, 2.2]:
        lab = DBSCAN(eps=eps, min_samples=20).fit(Zs).labels_
        n_db = len(set(lab)) - (1 if -1 in lab else 0)
        mask = lab != -1
        db_labels[eps] = lab
        db_rows.append({"model": f"DBSCAN (eps={eps}, min_samples=20)", "eps": eps, "clusters": n_db,
                        "noise_share": float((~mask).mean()),
                        "silhouette": silhouette_score(Zs[mask], lab[mask]) if n_db > 1 else np.nan})
    db_row = pd.DataFrame(db_rows)
    ok = db_row[(db_row.clusters.between(2, 12)) & (db_row.noise_share <= 0.25)]
    best_eps = (ok if len(ok) else db_row).sort_values("silhouette", ascending=False).iloc[0]["eps"]
    db_row["selected"] = db_row["eps"] == best_eps
    db_lab = db_labels[best_eps]

    pca = PCA(n_components=2, random_state=SEED).fit(Z)
    profile_src = train.copy()
    profile_src["Cluster"] = kmeans.labels_
    profiles = profile_src.groupby("Cluster").agg(
        Listings=("Price", "size"), Median_Area=("Area", "median"),
        Median_Bedrooms=("Bedrooms", "median"), Median_Bathrooms=("Bathrooms", "median"),
        Median_Years_To_Delivery=("Years_To_Delivery", "median"),
        Median_Price_EGP=("Price", "median"),
        Top_Type=("Type", lambda s: s.mode().iat[0] if s.notna().any() else "-"),
        Top_Region=("Region", lambda s: s.mode().iat[0] if s.notna().any() else "-"),
        Compound_Share=("Is_Compound", lambda s: (s == "Yes").mean()),
    ).reset_index()
    profiles["Name"] = profiles.apply(_cluster_name, axis=1)

    viz = pd.DataFrame(pca.transform(Zs), columns=["PC1", "PC2"])
    viz["KMeans"] = kmeans.labels_[sample_idx]
    viz["Hierarchical (ward)"] = hier_labels["ward"]
    viz["DBSCAN"] = db_lab
    viz["Price"] = train["Price"].values[sample_idx]
    viz["Type"] = train["Type"].values[sample_idx]

    clusterer = {"preprocessor": pre, "kmeans": kmeans, "pca": pca, "k": best_k}
    return clusterer, k_scan, hier, db_row, profiles, viz, linkage_matrix


def _cluster_name(r):
    size = "Large" if r.Median_Area >= 250 else ("Mid-size" if r.Median_Area >= 140 else "Compact")
    timing = "off-plan" if (r.Median_Years_To_Delivery or 0) >= 1 else "ready"
    return f"{size} {r.Top_Type} - {r.Top_Region} - {timing}"


# --------------------------------------------------------------------------- main
def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    train, test, bands, audit = load_and_split()
    print(audit.to_string(index=False))
    print(f"train={len(train)} test={len(test)} bands={bands}")

    reg_res, reg_pred, reg_models = train_regression(train, test)
    clf_res, clf_proba, clf_models = train_classification(train, test)
    clusterer, k_scan, hier, db_row, profiles, viz, linkage_matrix = train_clustering(train)

    # Automatic model selection on validation (CV) scores only - never on the test set.
    best_reg = reg_res.sort_values("cv_RMSLE_tuned").iloc[0]["model"]
    best_clf = clf_res.sort_values("cv_F1_tuned", ascending=False).iloc[0]["model"]

    reg_res.to_csv(RESULTS_DIR / "regression_results.csv", index=False)
    clf_res.to_csv(RESULTS_DIR / "classification_results.csv", index=False)
    reg_pred.to_csv(RESULTS_DIR / "regression_test_predictions.csv", index=False)
    clf_proba.to_csv(RESULTS_DIR / "classification_test_probabilities.csv", index=False)
    k_scan.to_csv(RESULTS_DIR / "kmeans_k_scan.csv", index=False)
    hier.to_csv(RESULTS_DIR / "hierarchical_linkages.csv", index=False)
    db_row.to_csv(RESULTS_DIR / "dbscan.csv", index=False)
    profiles.to_csv(RESULTS_DIR / "cluster_profiles.csv", index=False)
    viz.to_csv(RESULTS_DIR / "cluster_viz_sample.csv", index=False)
    np.save(RESULTS_DIR / "linkage_matrix.npy", linkage_matrix)

    known = {c: sorted(train[c].dropna().astype(str).unique().tolist())
             for c in CATEGORICAL_LOW + CATEGORICAL_HIGH + ["Type"]}
    joblib.dump(reg_models, MODELS_DIR / "regressors.joblib", compress=3)
    joblib.dump(clf_models, MODELS_DIR / "classifiers.joblib", compress=3)
    joblib.dump(clusterer, MODELS_DIR / "clusterer.joblib", compress=3)
    joblib.dump(reg_models[best_reg], MODELS_DIR / "best_regressor.joblib", compress=3)
    joblib.dump(clf_models[best_clf], MODELS_DIR / "best_classifier.joblib", compress=3)
    meta = {
        "best_regressor": best_reg, "best_classifier": best_clf,
        "selection_metric": {"regression": "lowest 5-fold CV RMSLE",
                             "classification": "highest 5-fold CV macro-F1"},
        "price_bands": bands, "n_clusters": clusterer["k"], "known_categories": known,
        "train_rows": len(train), "test_rows": len(test), "seed": SEED,
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "total_training_minutes": round((time.perf_counter() - t_start) / 60, 1),
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(reg_res[["model", "cv_RMSLE_default", "cv_RMSLE_tuned", "test_R2", "test_MAPE_%"]])
    print(clf_res[["model", "cv_F1_default", "cv_F1_tuned", "test_F1_macro", "test_ROC_AUC_ovr_macro"]])
    print(k_scan)
    print(hier)
    print(db_row)
    print(profiles)
    print("best:", best_reg, best_clf, "minutes:", meta["total_training_minutes"])


if __name__ == "__main__":
    main()
