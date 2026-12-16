"""Reusable sklearn preprocessing pipelines and model factories.

All learned steps (imputers, encoders, scalers, cappers, PCA) are fitted on the
training data only, because they live inside a Pipeline that is fitted by
cross-validation / the final fit on the training split.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler,
                                   TargetEncoder)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
try:  # XGBoost is optional: the project still runs (with Random Forest) if it is missing.
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False

from .config import (CATEGORICAL_HIGH, CATEGORICAL_LOW, CLUSTER_CATEGORICAL, CLUSTER_NUMERIC,
                     NUMERIC_BASE, NUMERIC_ENGINEERED, SEED)

ORIGINAL_CATEGORICAL = ["Type", "Furnished", "Payment_Option", "Delivery_Date", "Delivery_Term",
                        "City", "Compound"]


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Cap numeric features at fences learned on the training data (winsorising).

    method='iqr'   : [Q1 - k*IQR, Q3 + k*IQR]
    method='zscore': [mean - z*std, mean + z*std]
    Capping keeps every row (valid extreme properties are not deleted).
    """

    def __init__(self, method: str = "iqr", k: float = 1.5, z: float = 3.0):
        self.method, self.k, self.z = method, k, z

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.method == "iqr":
            q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
            iqr = q3 - q1
            self.lower_, self.upper_ = q1 - self.k * iqr, q3 + self.k * iqr
        else:
            mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
            self.lower_, self.upper_ = mu - self.z * sd, mu + self.z * sd
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _scaler(name):
    return {"standard": StandardScaler(), "minmax": MinMaxScaler(), None: "passthrough",
            "none": "passthrough"}[name]


def feature_lists(features: str = "engineered"):
    if features == "original":
        return list(NUMERIC_BASE), [c for c in ORIGINAL_CATEGORICAL if c not in CATEGORICAL_HIGH], \
            list(CATEGORICAL_HIGH)
    return NUMERIC_BASE + NUMERIC_ENGINEERED, list(CATEGORICAL_LOW), list(CATEGORICAL_HIGH)


def build_preprocessor(num_impute: str = "median", cat_impute: str = "constant",
                       scaler: str | None = "standard", encoding: str = "onehot",
                       features: str = "engineered", outliers: str | None = None,
                       task: str = "regression") -> ColumnTransformer:
    """Build the ColumnTransformer used by the supervised models.

    num_impute : 'median' | 'mean' | 'knn'
    cat_impute : 'constant' (explicit 'Missing' category) | 'most_frequent'
    encoding   : 'onehot' | 'ordinal' | 'target' (target encoding only for high-cardinality cols)
    outliers   : None | 'iqr' | 'zscore' (capping of numeric inputs)
    """
    num_cols, cat_low, cat_high = feature_lists(features)

    num_steps = []
    if num_impute == "knn":
        num_steps.append(("impute", Pipeline([("pre", StandardScaler()), ("knn", KNNImputer(n_neighbors=5))])))
    elif num_impute != "none":  # 'none' leaves NaN for models that handle it natively (XGBoost)
        num_steps.append(("impute", SimpleImputer(strategy=num_impute)))
    if outliers:
        num_steps.append(("cap", OutlierCapper(method=outliers)))
    num_steps.append(("scale", _scaler(scaler)))

    cat_imputer = (SimpleImputer(strategy="constant", fill_value="Missing")
                   if cat_impute == "constant" else SimpleImputer(strategy="most_frequent"))

    if encoding == "ordinal":
        low_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        high_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        low_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if encoding == "target":
            high_enc = TargetEncoder(target_type="continuous" if task == "regression" else "auto",
                                     random_state=SEED)
        else:
            high_enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                     sparse_output=False)

    def cat_pipe(enc):
        steps = [("impute", cat_imputer), ("encode", enc)]
        if encoding in ("ordinal", "target") and scaler not in (None, "none"):
            steps.append(("scale", _scaler(scaler)))
        return Pipeline(steps)

    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat_low", cat_pipe(low_enc), cat_low),
        ("cat_high", cat_pipe(high_enc), cat_high),
    ], verbose_feature_names_out=False)


def build_cluster_preprocessor(scaler: str | None = "standard") -> ColumnTransformer:
    """Features for clustering: property characteristics only (no Price / Price_Band)."""
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("cap", OutlierCapper("iqr")),
                          ("scale", _scaler(scaler))]), CLUSTER_NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         CLUSTER_CATEGORICAL),
    ], verbose_feature_names_out=False)


# --------------------------------------------------------------------------- model factories
def regressors():
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=SEED),
        "AdaBoost": AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=6, random_state=SEED),
                                      random_state=SEED),
        "Random Forest": RandomForestRegressor(random_state=SEED, n_jobs=1),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist")
    return models


def classifiers():
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "AdaBoost": AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3, random_state=SEED),
                                       random_state=SEED),
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=1),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(random_state=SEED, n_jobs=1, tree_method="hist",
                                          eval_metric="mlogloss")
    return models


# Search spaces (keys refer to the 'model' step of the pipeline).
REG_GRIDS = {
    "Linear Regression": {"model__fit_intercept": [True, False]},
    "Decision Tree": {"model__max_depth": [4, 6, 8, 10, 12, 16, None],
                      "model__min_samples_leaf": [1, 5, 10, 20, 40],
                      "model__ccp_alpha": [0.0, 1e-4, 1e-3]},
    "AdaBoost": {"model__n_estimators": [50, 100, 200, 300],
                 "model__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
                 "model__estimator__max_depth": [3, 6, 8]},
    "Random Forest": {"model__n_estimators": [150, 300],
                      "model__max_depth": [12, 16, 20],   # bounded depth keeps the saved model < 100 MB (GitHub limit)
                      "model__min_samples_leaf": [2, 5, 10],
                      "model__max_features": [0.3, 0.5, "sqrt"]},
    "XGBoost": {"model__n_estimators": [300, 600, 900],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [4, 6, 8],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.7, 1.0],
                "model__min_child_weight": [1, 5]},
}
CLF_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10, 100],
                            "model__class_weight": [None, "balanced"]},
    "Decision Tree": {"model__max_depth": [4, 6, 8, 10, 12, None],
                      "model__min_samples_leaf": [1, 5, 10, 20, 40],
                      "model__criterion": ["gini", "entropy"],
                      "model__ccp_alpha": [0.0, 1e-4, 1e-3]},
    "AdaBoost": {"model__n_estimators": [50, 100, 200, 300],
                 "model__learning_rate": [0.05, 0.1, 0.5, 1.0],
                 "model__estimator__max_depth": [1, 2, 3, 4]},
    "Random Forest": {"model__n_estimators": [150, 300],
                      "model__max_depth": [12, 16, 20],   # bounded depth keeps the saved model < 100 MB (GitHub limit)
                      "model__min_samples_leaf": [2, 5, 10],
                      "model__max_features": [0.3, 0.5, "sqrt"]},
    "XGBoost": {"model__n_estimators": [300, 600],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [4, 6, 8],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.7, 1.0]},
}


def make_reg_pipeline(model, **pre_kwargs):
    """Preprocessing + regressor, trained on log(price) and returning EGP."""
    pipe = Pipeline([("pre", build_preprocessor(task="regression", **pre_kwargs)), ("model", model)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def make_clf_pipeline(model, **pre_kwargs):
    return Pipeline([("pre", build_preprocessor(task="classification", **pre_kwargs)), ("model", model)])
