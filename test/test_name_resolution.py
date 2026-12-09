
import pytest

from schemist.converting import converting as conv
from schemist.converting.utils import (
    _strip_counterions,
    _strip_stereo,
)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("kanamycin sulfate", "kanamycin"),
        ("Kanamycin Sulfate", "Kanamycin"),
        (
            "rifampicin hydrochloride monohydrate",
            "rifampicin",
        ),
        ("compound disodium salt", "compound"),
        ("compound sodium salt", "compound"),
        ("compound dihydrochloride", "compound"),
        (
            "  compound   sulfate  monohydrate  ",
            "compound",
        ),
        ("iron (III) chloride", "iron (III) chloride"),
        (
            "iron (III) chloride hexahydrate",
            "iron (III) chloride",
        ),
        ("copper sulfate monohydrate", "copper sulfate"),
        ("magnesium citrate", "magnesium citrate"),
        ("calcium carbonate", "calcium carbonate"),
        ("benzyl acetate", "benzyl acetate"),
        ("phenyl sulfate", "phenyl sulfate"),
        ("tert-butyl acetate", "tert-butyl acetate"),
        ("methylprednisolone sodium salt", "methylprednisolone"),
        ("L-alanine hydrochloride", "L-alanine"),
        ("(R)-compound hydrochloride", "(R)-compound"),
        ("ethyl acetate", "ethyl acetate"),
        ("sodium acetate", "sodium acetate"),
        ("methyl phosphate", "methyl phosphate"),
        ("sodium chloride", "sodium chloride"),
        ("sulfate", "sulfate"),
        ("", ""),
    ],
)
def test_strip_counterions(name, expected):
    assert _strip_counterions(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "kanamycin sulfate",
        "compound hydrochloride monohydrate",
        "(R)-ibuprofen",
        "L-alanine",
        "(2R,3S)-2,3-dihydroxybutanoic acid",
    ],
)
def test_normalisation_idempotence(name):
    for fn in (
        _strip_counterions,
        _strip_stereo,
    ):
        assert fn(fn(name)) == fn(name)


@pytest.mark.parametrize(
    "mode, expected_queries",
    [
        (
            "exact",
            ["L-alanine hydrochloride"],
        ),
        (
            "parent",
            [
                "L-alanine hydrochloride",
                "L-alanine",
            ],
        ),
        (
            "relaxed",
            [
                "L-alanine hydrochloride",
                "L-alanine",
                "alanine",
            ],
        ),
    ],
)
def test_name_resolution_candidates(
    monkeypatch,
    mode,
    expected_queries,
):
    calls = []

    def lookup(name, **kwargs):
        calls.append(name)
        return None

    monkeypatch.setattr(
        conv,
        "_lookup_name_smiles",
        lookup,
    )

    conv.CONVERTER_REGISTRY[
        ("name", "smiles")
    ](
        "L-alanine hydrochloride",
        mode=mode,
    )

    assert calls == expected_queries


def test_name_resolution_original_name_priority(
    monkeypatch,
):
    calls = []

    def lookup(name, **kwargs):
        calls.append(name)
        return "CN.Cl"

    monkeypatch.setattr(
        conv,
        "_lookup_name_smiles",
        lookup,
    )

    result = conv.CONVERTER_REGISTRY[
        ("name", "smiles")
    ](
        "compound hydrochloride",
        mode="relaxed",
    )

    assert result == "CN.Cl"
    assert calls == ["compound hydrochloride"]


def test_name_resolution_parent_fallback(
    monkeypatch,
):
    calls = []

    def lookup(name, **kwargs):
        calls.append(name)

        if name == "compound":
            return "CCO"

        return None

    monkeypatch.setattr(
        conv,
        "_lookup_name_smiles",
        lookup,
    )

    result = conv.CONVERTER_REGISTRY[
        ("name", "smiles")
    ](
        "compound hydrochloride",
        mode="parent",
    )

    assert result == "CCO"
    assert calls == [
        "compound hydrochloride",
        "compound",
    ]


def test_name_resolution_deduplication(monkeypatch):
    calls = []

    def lookup(name, **kwargs):
        calls.append(name)
        return None

    monkeypatch.setattr(
        conv,
        "_lookup_name_smiles",
        lookup,
    )

    conv.CONVERTER_REGISTRY[
        ("name", "smiles")
    ](
        "aspirin",
        mode="relaxed",
    )

    assert calls == ["aspirin"]
