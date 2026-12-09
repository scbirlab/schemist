import pytest

from schemist.converting.utils import _normalize_name, _strip_counterions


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


@pytest.mark.parametrize(
    "name, expected",
    [
        (
            "(-)-Eseroline fumarate salt",
            "(-)-Eseroline",
        ),
        (
            "Metoprolol-(+,-) (+)-tartrate salt",
            "Metoprolol",
        ),
        (
            "Hydroxytacrine maleate (R,S)",
            "Hydroxytacrine (R,S)",
        ),
        (
            "Clomiphene citrate (Z,E)",
            "Clomiphene (Z,E)",
        ),
        (
            "Mebhydroline 1,5-naphtalenedisulfonate",
            "Mebhydrolin",
        ),
        (
            "CHLOROPHYLLIDE Cu COMPLEX Na SALT",
            "CHLOROPHYLLIDE Cu COMPLEX",
        ),
        (
            "Propranolol hydrochloride monohydrate",
            "Propranolol",
        ),
        (
            "(S)-Propranolol hydrochloride",
            "(S)-Propranolol",
        ),
        (
            "Morpholinoethylamino-3-benzocyclohepta-"
            "(5,6-c)-pyridazine dihydrochloride",
            "Morpholinoethylamino-3-benzocyclohepta-"
            "(5,6-c)-pyridazine",
        ),
        (
            "Iron (III) oxide",
            "Iron (III) oxide",
        ),
        (
            "Tyloxapol",
            "Tyloxapol",
        ),
    ],
)
def test_parent_name_normalization(name, expected):
    assert _strip_counterions(
        _normalize_name(name)
    ) == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        (
            "CHLOROPHYLLIDE Cu COMPLEX Na SALT",
            "CHLOROPHYLLIDE Cu COMPLEX",
        ),
        (
            "CHLOROPHYLLIDE Cu COMPLEX",
            "CHLOROPHYLLIDE Cu COMPLEX",
        ),
        (
            "COPPER GLUCONATE",
            "COPPER GLUCONATE",
        ),
        (
            "IRON SULFATE",
            "IRON SULFATE",
        ),
    ],
)
def test_preserve_metal_compounds(name, expected):
    assert _strip_counterions(name) == expected
