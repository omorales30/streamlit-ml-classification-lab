import pandas as pd
import pytest

from src.lab import run, synthetic, validate


def test_all_models_and_cv_evaluate_holdout():
    result = run(synthetic(), trees=10)
    assert len(result.table) == 4
    assert result.table["auc"].between(0, 1).all()
    assert sum(map(sum, result.matrix)) == 100
    assert len(result.curves) == 4


def test_synthetic_is_reproducible():
    pd.testing.assert_frame_equal(synthetic(12), synthetic(12))


def test_missing_and_duplicate_rejected():
    data = synthetic()
    data.iloc[0, 0] = None
    with pytest.raises(ValueError, match="missing"):
        validate(data, "target")
    data = pd.concat([synthetic(), synthetic().iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicates"):
        validate(data, "target")


def test_one_class_rejected():
    data = synthetic()
    data["target"] = 0
    with pytest.raises(ValueError, match="two classes"):
        validate(data, "target")


def test_rejects_duplicate_features_even_with_different_targets():
    data = synthetic()
    data.iloc[1, :-1] = data.iloc[0, :-1]
    data.iloc[1, -1] = 1 - data.iloc[0, -1]
    with pytest.raises(ValueError, match="duplicates"):
        validate(data, "target")


def test_rejects_nonnumeric_and_infinite_features():
    data = synthetic()
    data["feature_1"] = "not-a-number"
    with pytest.raises(ValueError, match="numeric"):
        validate(data, "target")
    data = synthetic()
    data.iloc[0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        validate(data, "target")


@pytest.mark.parametrize("folds,trees,c", [(1, 10, 1), (3, 9, 1), (3, 10, 0)])
def test_rejects_invalid_hyperparameters(folds, trees, c):
    with pytest.raises(ValueError, match="hyperparameter"):
        run(synthetic(), folds=folds, trees=trees, c=c)
