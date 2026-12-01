import numpy as np

from churn.data import load, load_raw
from churn.features import BINARY, CATEGORICAL, NUMERIC_CLASSIFIER, design


def test_raw_shape():
    raw = load_raw()
    assert raw.shape == (7043, 21)
    assert raw["customerID"].is_unique


def test_clean_has_no_missing_and_correct_flags():
    df = load()
    assert df["TotalCharges"].notna().all()
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()
    assert df["churned"].sum() == 1869
    for col in BINARY:
        assert set(df[col].unique()) <= {0, 1}


def test_design_matrix_columns_and_order():
    df = load()
    X = design(df, NUMERIC_CLASSIFIER)
    assert list(X.columns[:3]) == NUMERIC_CLASSIFIER
    n_dummies = sum(len(v) - 1 for v in CATEGORICAL.values())
    assert X.shape[1] == len(NUMERIC_CLASSIFIER) + n_dummies + len(BINARY)
    assert np.isfinite(X.values).all()
