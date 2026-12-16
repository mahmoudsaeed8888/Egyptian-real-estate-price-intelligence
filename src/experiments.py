"""Controlled experiments E01-E10 (one factor changed at a time).

All experiments use the TRAINING split only with the same 5-fold CV splits;
the test set is never touched here.  Run after src.train:  python -m src.experiments
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.feature_selection import SelectKBest, mutual_info_classif, mutual_info_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score, mean_squared_error,
                             r2_score, silhouette_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .config import CV_FOLDS, EXPERIMENTS_DIR, PROCESSED_DIR, SEED
from .pipeline import HAS_XGB, build_cluster_preprocessor, build_preprocessor

warnings.filterwarnings("ignore")
KF = KFold(CV_FOLDS, shuffle=True, random_state=SEED)
SKF = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
REG_SCORERS = {"RMSLE": "neg_root_mean_squared_log_error", "R2": "r2", "MAE": "neg_mean_absolute_error"}
CLF_SCORERS = {"F1_macro": "f1_macro", "Accuracy": "accuracy", "ROC_AUC": "roc_auc_ovr"}


def reg_pipe(model, pca=None, select_k=None, **pre):
    steps = [("pre", build_preprocessor(task="regression", **pre))]
    if select_k:
        steps.append(("select", SelectKBest(mutual_info_regression, k=select_k)))
    if pca:
        steps.append(("pca", PCA(n_components=pca, random_state=SEED)))
    steps.append(("model", model))
    return TransformedTargetRegressor(regressor=Pipeline(steps), func=np.log1p, inverse_func=np.expm1)


def clf_pipe(model, pca=None, select_k=None, **pre):
    steps = [("pre", build_preprocessor(task="classification", **pre))]
    if select_k:
        steps.append(("select", SelectKBest(mutual_info_classif, k=select_k)))
    if pca:
        steps.append(("pca", PCA(n_components=pca, random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps)


def cv_reg(pipe, X, y):
    r = cross_validate(pipe, X, y, cv=KF, scoring=REG_SCORERS, n_jobs=-1)
    return {"cv_RMSLE": -r["test_RMSLE"].mean(), "cv_RMSLE_std": r["test_RMSLE"].std(),
            "cv_R2": r["test_R2"].mean(), "cv_MAE_EGP": -r["test_MAE"].mean(),
            "fit_time_s": r["fit_time"].mean()}


def cv_clf(pipe, X, y):
    r = cross_validate(pipe, X, y, cv=SKF, scoring=CLF_SCORERS, n_jobs=-1, return_estimator=True)
    out = {"cv_F1_macro": r["test_F1_macro"].mean(), "cv_F1_std": r["test_F1_macro"].std(),
           "cv_Accuracy": r["test_Accuracy"].mean(), "cv_ROC_AUC": r["test_ROC_AUC"].mean(),
           "fit_time_s": r["fit_time"].mean()}
    model = r["estimator"][0].named_steps["model"]
    if hasattr(model, "n_iter_"):
        out["iterations_to_converge"] = int(np.max(model.n_iter_))
    return out


def lin():
    return LinearRegression()


def xgb():
    """Strong non-linear reference model (XGBoost, or Random Forest if XGBoost is not installed)."""
    if not HAS_XGB:
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5,
                                     random_state=SEED, n_jobs=1)
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, random_state=SEED,
                        n_jobs=1, tree_method="hist")


def logreg():
    return LogisticRegression(max_iter=3000)


# --------------------------------------------------------------------------- experiments
def e01_missing(X, y, yc):
    rows = []
    strategies = {
        "median + 'Missing' category": dict(num_impute="median", cat_impute="constant"),
        "mean + most-frequent": dict(num_impute="mean", cat_impute="most_frequent"),
        "KNN (k=5) + 'Missing' category": dict(num_impute="knn", cat_impute="constant"),
    }
    for name, kw in strategies.items():
        rows.append({"strategy": name, "model": "Linear Regression", **cv_reg(reg_pipe(lin(), **kw), X, y)})
        rows.append({"strategy": name, "model": "XGBoost", **cv_reg(reg_pipe(xgb(), **kw), X, y)})
        rows.append({"strategy": name, "model": "Logistic Regression", **cv_clf(clf_pipe(logreg(), **kw), X, yc)})
    # Untreated baseline: XGBoost handles NaN natively (learns a default split direction).
    rows.append({"strategy": "no numeric imputation (native NaN)", "model": "XGBoost",
                 **cv_reg(reg_pipe(xgb(), num_impute="none"), X, y)})
    return pd.DataFrame(rows)


def e02_outliers(X, y):
    rows = []
    for name, kw in {"keep all (no treatment)": {}, "cap inputs at IQR fences": {"outliers": "iqr"},
                     "cap inputs at |z|>3": {"outliers": "zscore"}}.items():
        for mname, m in [("Linear Regression", lin()), ("XGBoost", xgb())]:
            rows.append({"treatment": name, "model": mname, **cv_reg(reg_pipe(m, **kw), X, y)})

    # Row removal: drop outliers from the TRAINING folds only; validate on untouched folds.
    for name, rule in {"remove IQR outliers (Price, Area) from train folds": "iqr",
                       "remove |z|>3 outliers (log Price, Area) from train folds": "z"}.items():
        for mname, m in [("Linear Regression", lin()), ("XGBoost", xgb())]:
            rmsle, r2, removed = [], [], []
            for tr, va in KF.split(X):
                Xtr, ytr = X.iloc[tr], y.iloc[tr]
                keep = _outlier_mask(Xtr, ytr, rule)
                removed.append(1 - keep.mean())
                pipe = clone(reg_pipe(m)).fit(Xtr[keep], ytr[keep])
                p = np.clip(pipe.predict(X.iloc[va]), 1, None)
                rmsle.append(np.sqrt(mean_squared_error(np.log1p(y.iloc[va]), np.log1p(p))))
                r2.append(r2_score(y.iloc[va], p))
            rows.append({"treatment": name, "model": mname, "cv_RMSLE": np.mean(rmsle),
                         "cv_RMSLE_std": np.std(rmsle), "cv_R2": np.mean(r2),
                         "rows_removed_%": 100 * np.mean(removed)})
    return pd.DataFrame(rows)


def _outlier_mask(X, y, rule):
    cols = {"Price": y.values, "Area": X["Area"].values}
    keep = np.ones(len(X), dtype=bool)
    for name, v in cols.items():
        v = np.log1p(v) if (rule == "z" and name == "Price") else v.astype(float)
        if rule == "iqr":
            q1, q3 = np.nanpercentile(v, [25, 75])
            lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        else:
            mu, sd = np.nanmean(v), np.nanstd(v)
            lo, hi = mu - 3 * sd, mu + 3 * sd
        keep &= np.isnan(v) | ((v >= lo) & (v <= hi))
    return keep


def e03_scaling(X, y, yc):
    rows = []
    for sc in [None, "standard", "minmax"]:
        label = sc or "no scaling"
        rows.append({"scaling": label, "model": "Linear Regression", **cv_reg(reg_pipe(lin(), scaler=sc), X, y)})
        t0 = time.perf_counter()
        res = cv_clf(clf_pipe(LogisticRegression(max_iter=300), scaler=sc), X, yc)
        rows.append({"scaling": label, "model": "Logistic Regression (max_iter=300)", **res})
        Z = build_cluster_preprocessor(scaler=sc).fit_transform(X)
        km = KMeans(4, n_init=10, random_state=SEED).fit(Z)
        # Silhouette is measured in a common (standardised) space so the numbers are comparable.
        Zstd = build_cluster_preprocessor(scaler="standard").fit_transform(X)
        idx = np.random.RandomState(SEED).choice(len(Z), 4000, replace=False)
        rows.append({"scaling": label, "model": "K-Means++ (k=4)",
                     "silhouette_in_std_space": silhouette_score(Zstd[idx], km.labels_[idx]),
                     "largest_cluster_share": np.bincount(km.labels_).max() / len(Z)})
    return pd.DataFrame(rows)


def e04_features(X, y, yc):
    rows = []
    configs = {"original columns": dict(features="original"),
               "original + engineered": dict(features="engineered"),
               "engineered + SelectKBest (k=25, mutual info)": dict(features="engineered", select_k=25)}
    for name, kw in configs.items():
        rows.append({"feature_set": name, "model": "Linear Regression", **cv_reg(reg_pipe(lin(), **kw), X, y)})
        rows.append({"feature_set": name, "model": "XGBoost", **cv_reg(reg_pipe(xgb(), **kw), X, y)})
        rows.append({"feature_set": name, "model": "Logistic Regression", **cv_clf(clf_pipe(logreg(), **kw), X, yc)})
    return pd.DataFrame(rows)


def e05_pca(X, y, yc):
    rows = []
    Zfull = build_preprocessor().fit_transform(X)
    evr = PCA(random_state=SEED).fit(Zfull).explained_variance_ratio_
    pd.DataFrame({"component": np.arange(1, len(evr) + 1), "explained_variance_ratio": evr,
                  "cumulative": np.cumsum(evr)}).to_csv(EXPERIMENTS_DIR / "E05_pca_variance.csv", index=False)
    for name, comp in {"no PCA": None, "PCA 95% variance": 0.95, "PCA 10 components": 10}.items():
        rows.append({"setting": name, "model": "Linear Regression", **cv_reg(reg_pipe(lin(), pca=comp), X, y)})
        rows.append({"setting": name, "model": "XGBoost", **cv_reg(reg_pipe(xgb(), pca=comp), X, y)})
        rows.append({"setting": name, "model": "Logistic Regression", **cv_clf(clf_pipe(logreg(), pca=comp), X, yc)})
    rows.append({"setting": "input dimensions", "model": "-", "n_features_after_encoding": Zfull.shape[1],
                 "components_for_95%": int(np.searchsorted(np.cumsum(evr), 0.95) + 1)})
    return pd.DataFrame(rows)


def e07_ensemble(X, y, yc):
    rows = []
    for depth in [3, 6]:
        rows.append({"task": "regression", "model": f"Decision Tree (max_depth={depth})",
                     **cv_reg(reg_pipe(DecisionTreeRegressor(max_depth=depth, random_state=SEED)), X, y)})
        rows.append({"task": "classification", "model": f"Decision Tree (max_depth={depth})",
                     **cv_clf(clf_pipe(DecisionTreeClassifier(max_depth=depth, random_state=SEED)), X, yc)})
    grid = []
    for n in [10, 50, 100, 200, 400]:
        for lr in [0.05, 0.1, 0.5, 1.0]:
            r = cv_reg(reg_pipe(AdaBoostRegressor(DecisionTreeRegressor(max_depth=6, random_state=SEED),
                                                  n_estimators=n, learning_rate=lr, random_state=SEED)), X, y)
            c = cv_clf(clf_pipe(AdaBoostClassifier(DecisionTreeClassifier(max_depth=3, random_state=SEED),
                                                   n_estimators=n, learning_rate=lr, random_state=SEED)), X, yc)
            grid.append({"n_estimators": n, "learning_rate": lr, "reg_cv_RMSLE": r["cv_RMSLE"],
                         "reg_cv_R2": r["cv_R2"], "clf_cv_F1_macro": c["cv_F1_macro"],
                         "reg_fit_s": r["fit_time_s"], "clf_fit_s": c["fit_time_s"]})
    grid = pd.DataFrame(grid)
    br = grid.sort_values("reg_cv_RMSLE").iloc[0]
    bc = grid.sort_values("clf_cv_F1_macro", ascending=False).iloc[0]
    rows.append({"task": "regression", "model": f"AdaBoost (depth-6 trees, n={int(br.n_estimators)}, lr={br.learning_rate})",
                 "cv_RMSLE": br.reg_cv_RMSLE, "cv_R2": br.reg_cv_R2})
    rows.append({"task": "classification", "model": f"AdaBoost (depth-3 trees, n={int(bc.n_estimators)}, lr={bc.learning_rate})",
                 "cv_F1_macro": bc.clf_cv_F1_macro})
    grid.to_csv(EXPERIMENTS_DIR / "E07_adaboost_grid.csv", index=False)
    return pd.DataFrame(rows)


def tree_depth_study(X, y, yc):
    """Over/under-fitting of a single tree versus depth, and cost-complexity pruning."""
    rows = []
    for depth in [2, 4, 6, 8, 10, 12, 15, 20, None]:
        rr = cross_validate(reg_pipe(DecisionTreeRegressor(max_depth=depth, random_state=SEED)), X, y,
                            cv=KF, scoring="neg_root_mean_squared_log_error", return_train_score=True, n_jobs=-1)
        cr = cross_validate(clf_pipe(DecisionTreeClassifier(max_depth=depth, random_state=SEED)), X, yc,
                            cv=SKF, scoring="f1_macro", return_train_score=True, n_jobs=-1)
        rows.append({"max_depth": depth if depth else "None (full)",
                     "reg_train_RMSLE": -rr["train_score"].mean(), "reg_val_RMSLE": -rr["test_score"].mean(),
                     "clf_train_F1": cr["train_score"].mean(), "clf_val_F1": cr["test_score"].mean()})
    depth = pd.DataFrame(rows)
    prune = []
    for alpha in [0.0, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]:
        cr = cross_validate(clf_pipe(DecisionTreeClassifier(ccp_alpha=alpha, random_state=SEED)), X, yc,
                            cv=SKF, scoring="f1_macro", return_train_score=True, return_estimator=True, n_jobs=-1)
        leaves = np.mean([e.named_steps["model"].get_n_leaves() for e in cr["estimator"]])
        prune.append({"ccp_alpha": alpha, "train_F1": cr["train_score"].mean(),
                      "val_F1": cr["test_score"].mean(), "n_leaves": leaves})
    return depth, pd.DataFrame(prune)


def e08_init(X, k):
    Z = build_cluster_preprocessor().fit_transform(X)
    idx = np.random.RandomState(SEED).choice(len(Z), 4000, replace=False)
    rows = []
    for init in ["random", "k-means++"]:
        for seed in range(10):
            t0 = time.perf_counter()
            km = KMeans(n_clusters=k, init=init, n_init=1, random_state=seed).fit(Z)
            rows.append({"init": init, "seed": seed, "inertia": km.inertia_, "iterations": km.n_iter_,
                         "time_s": time.perf_counter() - t0,
                         "silhouette": silhouette_score(Z[idx], km.labels_[idx])})
    runs = pd.DataFrame(rows)
    summary = runs.groupby("init").agg(inertia_mean=("inertia", "mean"), inertia_std=("inertia", "std"),
                                       inertia_best=("inertia", "min"), iterations_mean=("iterations", "mean"),
                                       silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
                                       time_mean_s=("time_s", "mean")).reset_index()
    runs.to_csv(EXPERIMENTS_DIR / "E08_init_runs.csv", index=False)
    return summary


def e09_clustering(X, k):
    Z = build_cluster_preprocessor().fit_transform(X)
    idx = np.random.RandomState(SEED).choice(len(Z), 4000, replace=False)
    Zs = Z[idx]
    rows = []
    models = {"K-Means++": KMeans(k, n_init=10, random_state=SEED),
              "Agglomerative (ward)": AgglomerativeClustering(k, linkage="ward"),
              "Agglomerative (average)": AgglomerativeClustering(k, linkage="average")}
    for name, m in models.items():
        t0 = time.perf_counter()
        lab = m.fit_predict(Zs)
        rows.append({"method": name, "k": k, "silhouette": silhouette_score(Zs, lab),
                     "davies_bouldin": davies_bouldin_score(Zs, lab),
                     "calinski_harabasz": calinski_harabasz_score(Zs, lab),
                     "largest_cluster_share": np.bincount(lab).max() / len(lab),
                     "time_s": time.perf_counter() - t0,
                     "assigns_new_records": "yes (predict)" if name.startswith("K") else "no"})
    return pd.DataFrame(rows)


def e10_encoding(X, y, yc):
    rows = []
    for name, enc in {"one-hot (rare levels grouped)": "onehot", "ordinal codes": "ordinal",
                      "target encoding (City, Compound)": "target"}.items():
        rows.append({"encoding": name, "model": "Linear Regression", **cv_reg(reg_pipe(lin(), encoding=enc), X, y)})
        rows.append({"encoding": name, "model": "XGBoost", **cv_reg(reg_pipe(xgb(), encoding=enc), X, y)})
        rows.append({"encoding": name, "model": "Logistic Regression", **cv_clf(clf_pipe(logreg(), encoding=enc), X, yc)})
    return pd.DataFrame(rows)


def main():
    import json
    from .config import MODELS_DIR
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    X, y, yc = train, train["Price"], train["Price_Band"]
    k = json.loads((MODELS_DIR / "metadata.json").read_text())["n_clusters"]
    jobs = {
        "E01_missing_values": lambda: e01_missing(X, y, yc),
        "E02_outliers": lambda: e02_outliers(X, y),
        "E03_scaling": lambda: e03_scaling(X, y, yc),
        "E04_features": lambda: e04_features(X, y, yc),
        "E05_pca": lambda: e05_pca(X, y, yc),
        "E07_ensemble": lambda: e07_ensemble(X, y, yc),
        "E08_initialization": lambda: e08_init(X, k),
        "E09_clustering": lambda: e09_clustering(X, k),
        "E10_encoding": lambda: e10_encoding(X, y, yc),
    }
    for name, fn in jobs.items():
        t0 = time.perf_counter()
        res = fn()
        res.to_csv(EXPERIMENTS_DIR / f"{name}.csv", index=False)
        print(f"\n=== {name} ({time.perf_counter() - t0:.0f}s)\n{res.round(4).to_string(index=False)}")
    depth, prune = tree_depth_study(X, y, yc)
    depth.to_csv(EXPERIMENTS_DIR / "tree_depth_study.csv", index=False)
    prune.to_csv(EXPERIMENTS_DIR / "tree_pruning_study.csv", index=False)
    print(depth.round(4).to_string(index=False))
    print(prune.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
