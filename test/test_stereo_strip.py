import pytest
from schemist.converting.utils import _strip_stereo


@pytest.mark.parametrize(
    "name, expected",
    [
        ("(R)-ibuprofen", "ibuprofen"),
        ("(2R,3S)-2,3-dihydroxybutanoic acid",
         "2,3-dihydroxybutanoic acid"),
        ("(2E,4Z)-hexa-2,4-diene", "hexa-2,4-diene"),
        ("L-alanine", "alanine"),
        ("D-glucose", "glucose"),
        ("rac-ibuprofen", "ibuprofen"),
        ("(+)-limonene", "limonene"),
        ("cis-2-butene", "2-butene"),
        ("N,N-dimethylacetamide", "N,N-dimethylacetamide"),
        ("2-(4-isobutylphenyl)propanoic acid",
         "2-(4-isobutylphenyl)propanoic acid"),
        ("", ""),
    ],
)
def test_strip_stereo(name, expected):
    assert _strip_stereo(name) == expected
