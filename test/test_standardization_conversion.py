import pytest

from rdkit import Chem

from schemist.cleaning import clean_smiles
from schemist.converting import (
    convert_string_representation,
)


IBUPROFEN = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
IBUPROFEN_SODIUM = "CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.[Na+]"

PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"

MIXTURE = f"{PARACETAMOL}.{CAFFEINE}"
EXCLUDED = "N[Pt](N)(Cl)Cl"

MODES = ("none", "fragment", "chembl")


@pytest.fixture
def chembl_standardizer():
    return pytest.importorskip(
        "chembl_structure_pipeline.standardizer"
    )


def canonical_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return Chem.MolToSmiles(mol)


def inchikey(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return Chem.MolToInchiKey(mol)


# ---------------------------------------------------------
# Public conversion API
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "standardization",
    MODES,
)
@pytest.mark.parametrize(
    "smiles",
    [
        IBUPROFEN_SODIUM,
        MIXTURE,
        "[13CH3]CO",
        "C[C@H](N)C(=O)O",
    ],
)
def test_convert_matches_clean(
    smiles,
    standardization,
    request,
):
    if standardization == "chembl":
        request.getfixturevalue("chembl_standardizer")

    expected = clean_smiles(
        smiles,
        standardization=standardization,
    )

    observed = convert_string_representation(
        smiles,
        input_representation="smiles",
        output_representation="smiles",
        standardization=standardization,
    )

    assert observed is not None
    assert observed == expected


@pytest.mark.parametrize(
    "standardization",
    MODES,
)
def test_multiple_outputs_share_parent(
    standardization,
    request,
):
    if standardization == "chembl":
        request.getfixturevalue("chembl_standardizer")

    result = convert_string_representation(
        IBUPROFEN_SODIUM,
        input_representation="smiles",
        output_representation=["smiles", "inchikey", "inchi"],
        standardization=standardization,
    )

    smiles = result["smiles"]

    assert smiles is not None

    mol = Chem.MolFromSmiles(smiles)

    assert result["inchikey"] == Chem.MolToInchiKey(mol)
    assert result["inchi"] == Chem.MolToInchi(mol)


def test_convert_preserves_chembl_mixture(
    chembl_standardizer,
):
    result = convert_string_representation(
        MIXTURE,
        input_representation="smiles",
        output_representation=["smiles", "inchikey"],
        standardization="chembl",
    )

    assert result["smiles"] == canonical_smiles(MIXTURE)

    assert result["inchikey"] == inchikey(MIXTURE)

    mol = Chem.MolFromSmiles(result["smiles"])

    assert len(Chem.GetMolFrags(mol)) == 2


# ---------------------------------------------------------
# Alternative input representations
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "standardization",
    MODES,
)
def test_inchi_input_standardization(
    standardization,
    request,
):
    if standardization == "chembl":
        request.getfixturevalue("chembl_standardizer")

    mol = Chem.MolFromSmiles(IBUPROFEN_SODIUM)

    inchi = Chem.MolToInchi(mol)

    from_smiles = convert_string_representation(
        IBUPROFEN_SODIUM,
        input_representation="smiles",
        output_representation="inchikey",
        standardization=standardization,
    )

    from_inchi = convert_string_representation(
        inchi,
        input_representation="inchi",
        output_representation="inchikey",
        standardization=standardization,
    )

    assert from_smiles is not None
    assert from_inchi == from_smiles


def test_name_input_standardization(
    monkeypatch,
    tmp_path,
    chembl_standardizer,
):
    from schemist.converting import converting as conv

    def lookup(name, **kwargs):
        return IBUPROFEN_SODIUM

    monkeypatch.setattr(
        conv,
        "_lookup_name_smiles",
        lookup,
    )

    result = convert_string_representation(
        "test compound sodium standardization",
        input_representation="name",
        output_representation=["smiles", "inchikey"],
        standardization="chembl",
        mode="exact",
        cache_dir=str(tmp_path),
    )

    assert result["smiles"] == canonical_smiles(
        IBUPROFEN
    )

    assert result["inchikey"] == inchikey(
        IBUPROFEN
    )


# ---------------------------------------------------------
# Batch cardinality and failure propagation
# ---------------------------------------------------------


def test_chembl_batch_cardinality(
    chembl_standardizer,
):
    inputs = [
        IBUPROFEN_SODIUM,
        None,
        MIXTURE,
        IBUPROFEN_SODIUM,
        "not_a_smiles",
        EXCLUDED,
        PARACETAMOL,
        MIXTURE,
    ]

    expected = [
        canonical_smiles(IBUPROFEN),
        None,
        canonical_smiles(MIXTURE),
        canonical_smiles(IBUPROFEN),
        None,
        None,
        canonical_smiles(PARACETAMOL),
        canonical_smiles(MIXTURE),
    ]

    result = convert_string_representation(
        inputs,
        input_representation="smiles",
        output_representation=["smiles", "inchikey"],
        standardization="chembl",
        return_batch=True,
    )

    smiles = list(result["smiles"])
    inchikeys = list(result["inchikey"])

    assert len(smiles) == len(inputs)
    assert len(inchikeys) == len(inputs)

    assert smiles == expected

    assert inchikeys == [
        None if s is None else inchikey(s)
        for s in expected
    ]


def test_chembl_singleton_batch(
    chembl_standardizer,
):
    result = convert_string_representation(
        [IBUPROFEN_SODIUM],
        output_representation=["smiles", "inchikey"],
        standardization="chembl",
        return_batch=True,
    )

    assert list(result["smiles"]) == [
        canonical_smiles(IBUPROFEN)
    ]

    assert list(result["inchikey"]) == [
        inchikey(IBUPROFEN)
    ]


def test_chembl_empty_batch(
    chembl_standardizer,
):
    result = convert_string_representation(
        [],
        output_representation=["smiles", "inchikey"],
        standardization="chembl",
        return_batch=True,
    )

    assert list(result["smiles"]) == []
    assert list(result["inchikey"]) == []


# ---------------------------------------------------------
# Backwards compatibility
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "smiles",
    [
        IBUPROFEN_SODIUM,
        MIXTURE,
        "[13CH3]CO",
    ],
)
def test_default_conversion_equals_fragment(smiles):
    kwargs = {
        "input_representation": "smiles",
        "output_representation": ["smiles", "inchikey"],
    }

    default = convert_string_representation(
        smiles,
        **kwargs,
    )

    fragment = convert_string_representation(
        smiles,
        standardization="fragment",
        **kwargs,
    )

    assert default == fragment


def test_default_conversion_retains_salt_output():
    result = convert_string_representation(
        "CN.Cl",
        output_representation="smiles",
        return_all_fragments=True,
    )

    assert result == {
        "smiles": "CN",
        "smiles_salt": "Cl",
    }


# ---------------------------------------------------------
# Cache isolation
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "order",
    [
        ("none", "fragment", "chembl"),
        ("chembl", "fragment", "none"),
        ("fragment", "none", "chembl"),
    ],
)
def test_standardization_cache_isolation(
    order,
    tmp_path,
    chembl_standardizer,
):
    expected_smiles = {
        "none": canonical_smiles(IBUPROFEN_SODIUM),
        "fragment": canonical_smiles(
            "CC(C)Cc1ccc(C(C)C(=O)[O-])cc1"
        ),
        "chembl": canonical_smiles(IBUPROFEN),
    }

    # Ensure all three policies genuinely produce
    # different molecular structures.
    assert len(set(expected_smiles.values())) == 3

    def convert(mode):
        return convert_string_representation(
            IBUPROFEN_SODIUM,
            input_representation="smiles",
            output_representation=[
                "smiles",
                "inchikey",
            ],
            standardization=mode,
            cache_dir=str(tmp_path),
        )

    # Populate and revisit the same cache.
    for mode in (*order, *reversed(order), *order):
        result = convert(mode)

        assert result["smiles"] == expected_smiles[mode]

        assert result["inchikey"] == inchikey(
            expected_smiles[mode]
        )


def test_name_lookup_cache_isolation(
    tmp_path,
    monkeypatch,
    chembl_standardizer,
):
    from schemist.converting import converting as conv

    def lookup(name, **kwargs):
        return IBUPROFEN_SODIUM

    monkeypatch.setattr(
        conv,
        "_lookup_name_smiles",
        lookup,
    )

    expected = {
        "none": canonical_smiles(IBUPROFEN_SODIUM),
        "fragment": canonical_smiles(
            "CC(C)Cc1ccc(C(C)C(=O)[O-])cc1"
        ),
        "chembl": canonical_smiles(IBUPROFEN),
    }

    for mode in (*MODES, *reversed(MODES), *MODES):
        result = convert_string_representation(
            "test compound sodium cache isolation",
            input_representation="name",
            output_representation=[
                "smiles",
                "inchikey",
            ],
            standardization=mode,
            mode="exact",
            cache_dir=str(tmp_path),
        )

        assert result["smiles"] == expected[mode]

        assert result["inchikey"] == inchikey(
            expected[mode]
        )
    

@pytest.mark.parametrize(
    "kwargs",
    [
        {"standardization": "unknown"},
        {
            "standardization": "fragment",
            "skip_desalt": True,
        },
        {
            "standardization": "chembl",
            "skip_desalt": True,
        },
        {
            "standardization": "chembl",
            "protonate": True,
        },
        {
            "standardization": "chembl",
            "return_all_fragments": True,
        },
    ],
)
@pytest.mark.parametrize(
    "inputs",
    [
        "CN.Cl",
        ["CN.Cl", "CCO"],
        [],
    ],
    ids=["scalar", "batch", "empty"],
)
def test_invalid_standardization_configuration(
    inputs,
    kwargs,
):
    with pytest.raises(ValueError):
        convert_string_representation(
            inputs,
            **kwargs,
        )