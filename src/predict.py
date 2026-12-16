"""Inference helpers shared by the Streamlit app (no training happens here)."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from .cleaning import validate_input
from .config import BAND_LABELS, MODELS_DIR, RESULTS_DIR

SHAP_MODELS = ("XGBoost", "Random Forest", "Decision Tree")


class Artifacts:
    """Everything saved by src.train, loaded once (no retraining at app start)."""

    def __init__(self, models_dir=MODELS_DIR):
        self.meta = json.loads((models_dir / "metadata.json").read_text())
        self.regressors = joblib.load(models_dir / "regressors.joblib")
        self.classifiers = joblib.load(models_dir / "classifiers.joblib")
        self.clusterer = joblib.load(models_dir / "clusterer.joblib")
        self.profiles = pd.read_csv(RESULTS_DIR / "cluster_profiles.csv")
        self.known = self.meta["known_categories"]

    def predict(self, raw: pd.DataFrame, reg_name: str | None = None, clf_name: str | None = None):
        """Validate -> prepare -> predict. Returns (result_df or None, errors, warnings)."""
        X, errors, warnings = validate_input(raw, self.known)
        if errors:
            return None, errors, warnings
        reg_name = reg_name or self.meta["best_regressor"]
        clf_name = clf_name or self.meta["best_classifier"]
        price = np.clip(self.regressors[reg_name].predict(X), 0, None)
        proba = self.classifiers[clf_name].predict_proba(X)
        cluster = self.clusterer["kmeans"].predict(self.clusterer["preprocessor"].transform(X))
        names = dict(zip(self.profiles["Cluster"], self.profiles["Name"]))

        out = raw.reset_index(drop=True).copy()
        out["Predicted_Price_EGP"] = np.round(price, -3)
        out["Predicted_Band"] = [BAND_LABELS[i] for i in proba.argmax(axis=1)]
        for i, lab in enumerate(BAND_LABELS):
            out[f"P({lab})"] = proba[:, i].round(3)
        out["Cluster"] = cluster
        out["Cluster_Name"] = [names.get(c, str(c)) for c in cluster]
        out["Regression_Model"] = reg_name
        out["Classification_Model"] = clf_name
        return out, errors, warnings

    def prepared(self, raw: pd.DataFrame) -> pd.DataFrame:
        X, errors, _ = validate_input(raw, self.known)
        if errors:
            raise ValueError("; ".join(errors))
        return X


def shap_explain(model, X: pd.DataFrame, task: str = "regression", class_index: int = 2):
    """SHAP values for a tree-based pipeline.

    Regression values are in log(price) units (the model is trained on log1p(price)).
    Returns (shap_matrix, feature_names, base_value).
    """
    import shap

    pipe = model.regressor_ if task == "regression" else model
    pre, est = pipe.named_steps["pre"], pipe.named_steps["model"]
    Z = pre.transform(X)
    names = [n.replace("_infrequent_sklearn", "_other") for n in pre.get_feature_names_out()]
    explainer = shap.TreeExplainer(est)
    values = explainer.shap_values(Z)
    base = explainer.expected_value
    if task != "regression":
        if isinstance(values, list):
            values = values[class_index]
        elif values.ndim == 3:
            values = values[:, :, class_index]
        base = np.atleast_1d(base)[class_index]
    return np.asarray(values), names, float(np.atleast_1d(base)[0])
