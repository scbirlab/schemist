import pytest

from schemist.converting.utils import _normalize_name


@pytest.mark.parametrize(
    "name, expected",
    [
        ("METHOTREXATE(+/-)", "METHOTREXATE"),
        ("ALBUTEROL (±)", "ALBUTEROL"),
        ("(±)-PROPRANOLOL", "PROPRANOLOL"),
        ("rac-PROPRANOLOL", "PROPRANOLOL"),
        ("(+)-PROPRANOLOL", "(+)-PROPRANOLOL"),
        ("(-)-PROPRANOLOL", "(-)-PROPRANOLOL"),
        ("(S)-PROPRANOLOL", "(S)-PROPRANOLOL"),
        ("L-ALANINE", "L-ALANINE"),
        (
            "ALBUTEROL (+/-) (10 mM in DMSO)",
            "ALBUTEROL",
        ),
        (
            "ALBUTEROL (10 mM in DMSO) (+/-)",
            "ALBUTEROL",
        ),
        (
            "SUCRALFATE SODIUM (10% w/v in DMSO)",
            "SUCRALFATE SODIUM",
        ),
        (
            "L-ALANINE (10 mM in DMSO)",
            "L-ALANINE",
        ),
        ("IRON (III) CHLORIDE", "IRON (III) CHLORIDE"),
    ],
)
def test_normalize_name(name, expected):
    assert _normalize_name(name) == expected

    # Normalisation should be idempotent.
    assert _normalize_name(expected) == expected
