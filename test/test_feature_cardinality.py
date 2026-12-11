import numpy as np
import pandas as pd
import pytest

from schemist.features import (
    calculate_2d_features,
    calculate_fingerprints,
)
from schemist.tables import featurizer


INPUTS = [
    "CCO",
    "invalid_smiles",
    None,
    "CC",
    "CCO",
]

VALIDITY = [True, False, False, True, True]


@pytest.mark.parametrize(
    "normalized,histogram_normalized",
    [
        (False, False),
        (True, False),
        (True, True),
    ],
)
def test_2d_feature_cardinality(
    normalized,
    histogram_normalized,
):
    features, valid = calculate_2d_features(
        strings=INPUTS,
        normalized=normalized,
        histogram_normalized=histogram_normalized,
    )

    assert features.shape == (5, 200)
    assert valid.tolist() == VALIDITY

    assert np.isnan(features[1]).all()
    assert np.isnan(features[2]).all()

    np.testing.assert_allclose(
        features[0],
        features[4],
        equal_nan=True,
    )


def test_2d_features_all_invalid():
    features, valid = calculate_2d_features(
        strings=[None, "invalid_smiles"],
    )

    assert features.shape == (2, 200)
    assert valid.tolist() == [False, False]
    assert np.isnan(features).all()


def test_2d_features_empty():
    features, valid = calculate_2d_features(
        strings=[],
    )

    assert features.shape == (0, 200)
    assert len(valid) == 0


@pytest.mark.parametrize("on_bits", [True, False])
def test_fingerprint_cardinality(on_bits):
    features, valid = calculate_fingerprints(
        strings=INPUTS,
        on_bits=on_bits,
    )

    assert features.shape[0] == len(INPUTS)
    assert list(valid) == VALIDITY

    np.testing.assert_array_equal(
        features[0],
        features[4],
    )


@pytest.mark.parametrize("on_bits", [True, False])
def test_fingerprint_all_invalid(on_bits):
    features, valid = calculate_fingerprints(
        strings=[None, "invalid_smiles"],
        on_bits=on_bits,
    )

    assert features.shape[0] == 2
    assert list(valid) == [False, False]


@pytest.mark.parametrize("on_bits", [True, False])
def test_fingerprint_empty(on_bits):
    features, valid = calculate_fingerprints(
        strings=[],
        on_bits=on_bits,
    )

    assert features.shape[0] == 0
    assert len(valid) == 0


@pytest.mark.parametrize("feature_type", ["2d", "fp"])
def test_feature_error_tally(feature_type):
    df = pd.DataFrame({"smiles": INPUTS})

    errors, features = featurizer(
        df,
        feature_type=feature_type,
    )

    column = f"meta_feature_valid_{feature_type}"

    assert len(features) == len(df)
    assert features[column].tolist() == VALIDITY
    assert errors[column] == 2
