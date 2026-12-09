import pytest

from schemist.converting.utils import _strip_formulation


@pytest.mark.parametrize(
    "name, expected",
    [
        (
            "SUCRALFATE SODIUM (10% w/v in DMSO)",
            "SUCRALFATE SODIUM",
        ),
        (
            "RIFAMPICIN (10 mM in DMSO)",
            "RIFAMPICIN",
        ),
        (
            "AMPICILLIN (100 mg/mL)",
            "AMPICILLIN",
        ),
        (
            "GENTAMICIN SULFATE (50 mg/ml in water)",
            "GENTAMICIN SULFATE",
        ),
        (
            "VITAMIN B12 (CYANOCOBALAMIN)",
            "VITAMIN B12 (CYANOCOBALAMIN)",
        ),
        (
            "ALBUTEROL (+/-)",
            "ALBUTEROL (+/-)",
        ),
        (
            "IRON (III) CHLORIDE",
            "IRON (III) CHLORIDE",
        ),
        (
            "(R)-ALANINE",
            "(R)-ALANINE",
        ),
    ],
)
def test_strip_formulation(name, expected):
    assert _strip_formulation(name) == expected
