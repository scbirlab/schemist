import pytest

from schemist.converting.utils import _strip_stereo
from schemist.converting.converting import _name_candidates


@pytest.mark.parametrize(
    "name, expected",
    [
        ("METHOTREXATE(+/-)", "METHOTREXATE"),
        ("ALBUTEROL (+/-)", "ALBUTEROL"),
        ("ALBUTEROL (+/−)", "ALBUTEROL"),
        ("ALBUTEROL (+-)", "ALBUTEROL"),
        ("ALBUTEROL (±)", "ALBUTEROL"),
        ("(RS)-ALBUTEROL", "ALBUTEROL"),
        ("(R,S)-ALBUTEROL", "ALBUTEROL"),
        ("rac-ALBUTEROL", "ALBUTEROL"),
        ("(racemic)-ALBUTEROL", "ALBUTEROL"),
        ("(R)-ALBUTEROL", "ALBUTEROL"),
        ("D-GLUCOSE", "GLUCOSE"),
        ("ALBUTEROL", "ALBUTEROL"),
    ],
)
def test_strip_stereo(name, expected):
    assert _strip_stereo(name) == expected


def test_exact_name_candidates():
    name = "PROPRANOLOL HYDROCHLORIDE (+/-)"

    assert _name_candidates(name, mode="exact") == [
        name,
    ]


def test_parent_name_candidates():
    name = "PROPRANOLOL HYDROCHLORIDE"

    assert _name_candidates(name, mode="parent") == [
        name,
        "PROPRANOLOL",
    ]


def test_parent_preserves_stereo():
    name = "PROPRANOLOL HYDROCHLORIDE (+/-)"

    assert _name_candidates(name, mode="parent") == [
        name,
    ]


def test_relaxed_name_candidates():
    name = "PROPRANOLOL HYDROCHLORIDE (+/-)"

    assert _name_candidates(name, mode="relaxed") == [
        name,
        "PROPRANOLOL HYDROCHLORIDE",
        "PROPRANOLOL",
    ]


def test_relaxed_name_candidates_reverse_order():
    name = "PROPRANOLOL (+/-) HYDROCHLORIDE"

    assert _name_candidates(name, mode="relaxed") == [
        name,
        "PROPRANOLOL (+/-)",
        "PROPRANOLOL HYDROCHLORIDE",
        "PROPRANOLOL",
    ]


def test_no_duplicate_candidates():
    assert _name_candidates(
        "ALBUTEROL", mode="relaxed"
    ) == ["ALBUTEROL"]


def test_invalid_name_mode():
    with pytest.raises(ValueError):
        _name_candidates("ALBUTEROL", mode="invalid")
