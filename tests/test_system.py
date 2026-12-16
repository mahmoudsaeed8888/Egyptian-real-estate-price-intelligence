"""System tests for cleaning, validation and saved-model inference.

Run:  python -m pytest tests      (or simply:  python tests/test_system.py)
Requires the trained models (python -m src.train).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cleaning import prepare, validate_input  # noqa: E402
from src.config import INPUT_COLUMNS, SAMPLES_DIR  # noqa: E402
from src.predict import Artifacts  # noqa: E402

A = Artifacts()


def test_cleaning_normalises_spellings_and_unknowns():
    df = pd.DataFrame({"Type": ["twin house", "Standalone Villa", "Unknown"], "Level": ["Ground", "10+", "Highest"],
                       "Bedrooms": ["3.0", "10+", ""], "Area": ["150", "10", "x"], "City": ["Madinaty", "(View phone number)", "Mars"],
                       "Delivery_Date": ["Ready to move", "2025", "soon"], "Compound": ["Not in Compound", "Unknown", "Mivida"]})
    out = prepare(df)
    assert out["Type"].tolist()[:2] == ["Twin House", "Stand Alone Villa"] and pd.isna(out["Type"].iat[2])
    assert out["Level_Num"].tolist() == [0, 10, 11]
    assert out["Bedrooms"].iat[1] == 10 and np.isnan(out["Bedrooms"].iat[2])
    assert np.isnan(out["Area"].iat[1])                      # 10 m² is impossible -> missing
    assert pd.isna(out["City"].iat[1])                        # scraping junk -> missing
    assert out["Region"].iat[2] == "Other Governorates"       # unknown city still gets a region
    assert out["Years_To_Delivery"].tolist() == [0, 3, 1]
    assert out["Is_Compound"].tolist()[0] == "No" and pd.isna(out["Is_Compound"].iat[1])


def test_reordered_columns_and_extra_columns():
    sample = pd.read_csv(SAMPLES_DIR / "sample_input.csv", dtype=str)
    shuffled = sample[list(reversed(sample.columns))].assign(extra=1)
    shuffled.columns = [c.upper() if c == "City" else c for c in shuffled.columns]
    r1, e1, _ = A.predict(sample)
    r2, e2, w2 = A.predict(shuffled)
    assert not e1 and not e2
    assert np.allclose(r1["Predicted_Price_EGP"], r2["Predicted_Price_EGP"])
    assert any("Ignored extra columns" in w for w in w2)


def test_messy_input_is_handled_with_warnings():
    messy = pd.read_csv(SAMPLES_DIR / "sample_messy_input.csv", dtype=str)
    res, errors, warnings = A.predict(messy)
    assert not errors and res is not None and len(res) == len(messy)
    assert res["Predicted_Price_EGP"].notna().all() and (res["Predicted_Price_EGP"] >= 0).all()
    text = " ".join(warnings)
    assert "unseen value" in text and "non-numeric" in text and "outside" in text


def test_wrong_file_gives_clear_error():
    bad = pd.read_csv(SAMPLES_DIR / "sample_wrong_columns.csv", dtype=str)
    res, errors, _ = A.predict(bad)
    assert res is None and errors and "expected columns" in errors[0]


def test_every_model_predicts():
    sample = pd.read_csv(SAMPLES_DIR / "sample_input.csv", dtype=str).head(5)
    for reg in A.regressors:
        for clf in A.classifiers:
            res, errors, _ = A.predict(sample, reg, clf)
            assert not errors
            probs = res[[c for c in res.columns if c.startswith("P(")]].sum(axis=1)
            assert np.allclose(probs, 1, atol=1e-2)


def test_missing_columns_only_warn():
    one = pd.DataFrame([{"Type": "Apartment", "Area": 120, "City": "Nasr City"}])
    res, errors, warnings = A.predict(one)
    assert not errors and res is not None
    assert any("Missing columns" in w for w in warnings)
    assert set(INPUT_COLUMNS) - set(one.columns)


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} tests passed")
