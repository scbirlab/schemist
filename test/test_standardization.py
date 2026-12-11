import pytest

from rdkit import Chem

from schemist.cleaning import (
    clean_mol,
    clean_smiles,
    sanitize_smiles_to_mol,
)


IBUPROFEN = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
IBUPROFEN_SODIUM = "CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.[Na+]"

LIDOCAINE = "CCN(CC)CC(=O)Nc1c(C)cccc1C"
LIDOCAINE_HCL = "CC[NH+](CC)CC(=O)Nc1c(C)cccc1C.[Cl-]"

PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"

MIXTURE = f"{PARACETAMOL}.{CAFFEINE}"
DUPLICATE = f"{PARACETAMOL}.{PARACETAMOL}"

EXCLUDED = "N[Pt](N)(Cl)Cl"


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


def n_fragments(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return len(Chem.GetMolFrags(mol))


# ---------------------------------------------------------
# Backwards compatibility
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "smiles, expected",
    [
        ("CN.Cl", "CN"),
        ("CC(=O)[O-].[Na+]", "CC(=O)[O-]"),
        ("CCO", "CCO"),
        ("C/C=C/C", "C/C=C/C"),
        ("C/C=C\\C", "C/C=C\\C"),
    ],
)
def test_default_standardization(smiles, expected):
    assert clean_smiles(smiles) == canonical_smiles(expected)


@pytest.mark.parametrize(
    "smiles",
    [
        "CN.Cl",
        IBUPROFEN_SODIUM,
        LIDOCAINE_HCL,
        MIXTURE,
        DUPLICATE,
        "[13CH3]CO",
        "C[C@H](N)C(=O)O",
    ],
)
def test_default_equals_fragment(smiles):
    assert clean_smiles(smiles) == clean_smiles(
        smiles,
        standardization="fragment",
    )


@pytest.mark.parametrize(
    "smiles",
    [
        "CN.Cl",
        IBUPROFEN_SODIUM,
        LIDOCAINE_HCL,
        MIXTURE,
        DUPLICATE,
        "[13CH3]CO",
    ],
)
def test_skip_desalt_equals_none(smiles):
    assert clean_smiles(
        smiles,
        skip_desalt=True,
    ) == clean_smiles(
        smiles,
        standardization="none",
    )


@pytest.mark.parametrize(
    "smiles",
    [
        IBUPROFEN_SODIUM,
        LIDOCAINE_HCL,
        MIXTURE,
        DUPLICATE,
        "[13CH3]CO",
    ],
)
def test_none_preserves_structure(smiles):
    assert clean_smiles(
        smiles,
        standardization="none",
    ) == canonical_smiles(smiles)


# ---------------------------------------------------------
# Salts and charge neutralization
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "smiles, expected",
    [
        (IBUPROFEN_SODIUM, IBUPROFEN),
        (LIDOCAINE_HCL, LIDOCAINE),
        (f"{PARACETAMOL}.O", PARACETAMOL),
        (f"{PARACETAMOL}.CCO", PARACETAMOL),
    ],
    ids=[
        "sodium-carboxylate",
        "hydrochloride",
        "hydrate",
        "ethanol-solvate",
    ],
)
def test_chembl_removes_salts_and_solvents(
    smiles,
    expected,
    chembl_standardizer,
):
    result = clean_smiles(
        smiles,
        standardization="chembl",
    )

    assert result == canonical_smiles(expected)


def test_chembl_neutralizes_carboxylate(
    chembl_standardizer,
):
    fragment = clean_smiles(
        IBUPROFEN_SODIUM,
        standardization="fragment",
    )

    chembl = clean_smiles(
        IBUPROFEN_SODIUM,
        standardization="chembl",
    )

    assert Chem.GetFormalCharge(
        Chem.MolFromSmiles(fragment)
    ) == -1

    assert Chem.GetFormalCharge(
        Chem.MolFromSmiles(chembl)
    ) == 0

    assert chembl == canonical_smiles(IBUPROFEN)


def test_chembl_preserves_permanent_charge(
    chembl_standardizer,
):
    smiles = "C[N+](C)(C)CCO.[Cl-]"

    result = clean_smiles(
        smiles,
        standardization="chembl",
    )

    assert result == canonical_smiles(smiles)

    mol = Chem.MolFromSmiles(result)

    nitrogen = [
        atom
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 7
    ]

    assert len(nitrogen) == 1
    assert nitrogen[0].GetFormalCharge() == 1

    assert len(Chem.GetMolFrags(mol)) == 2

# ---------------------------------------------------------
# Isotopes
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "smiles, expected",
    [
        ("[13CH3]CO", "CCO"),
        ("CC[18OH]", "CCO"),
        ("[2H]C([2H])([2H])O", "CO"),
    ],
    ids=[
        "carbon-13",
        "oxygen-18",
        "deuterium",
    ],
)
def test_chembl_removes_isotopes(
    smiles,
    expected,
    chembl_standardizer,
):
    result = clean_smiles(
        smiles,
        standardization="chembl",
    )

    assert result == canonical_smiles(expected)

    mol = Chem.MolFromSmiles(result)

    assert all(
        atom.GetIsotope() == 0
        for atom in mol.GetAtoms()
    )


@pytest.mark.parametrize(
    "standardization",
    ["none", "fragment"],
)
def test_other_backends_preserve_isotopes(
    standardization,
):
    result = clean_smiles(
        "[13CH3]CO",
        standardization=standardization,
    )

    mol = Chem.MolFromSmiles(result)

    assert any(
        atom.GetIsotope() == 13
        for atom in mol.GetAtoms()
    )


# ---------------------------------------------------------
# Mixtures and duplicated fragments
# ---------------------------------------------------------


def test_chembl_preserves_mixture(
    chembl_standardizer,
):
    result = clean_smiles(
        MIXTURE,
        standardization="chembl",
    )

    assert result == canonical_smiles(MIXTURE)
    assert n_fragments(result) == 2


def test_fragment_discards_part_of_mixture():
    result = clean_smiles(
        MIXTURE,
        standardization="fragment",
    )

    assert n_fragments(result) == 1

    assert result in {
        canonical_smiles(PARACETAMOL),
        canonical_smiles(CAFFEINE),
    }


def test_chembl_preserves_mixture_after_desalting(
    chembl_standardizer,
):
    result = clean_smiles(
        f"{MIXTURE}.O",
        standardization="chembl",
    )

    assert result == canonical_smiles(MIXTURE)
    assert n_fragments(result) == 2


@pytest.mark.parametrize(
    "smiles",
    [
        DUPLICATE,
        f"{DUPLICATE}.O",
        f"{DUPLICATE}.{PARACETAMOL}",
    ],
)
def test_chembl_collapses_identical_fragments(
    smiles,
    chembl_standardizer,
):
    result = clean_smiles(
        smiles,
        standardization="chembl",
    )

    assert result == canonical_smiles(PARACETAMOL)
    assert n_fragments(result) == 1


def test_none_preserves_duplicate_fragments():
    result = clean_smiles(
        DUPLICATE,
        standardization="none",
    )

    assert n_fragments(result) == 2


# ---------------------------------------------------------
# Stereochemistry
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "first, second",
    [
        (
            "C[C@H](N)C(=O)O",
            "C[C@@H](N)C(=O)O",
        ),
        (
            "C/C=C/C",
            "C/C=C\\C",
        ),
    ],
    ids=[
        "enantiomers",
        "geometric-isomers",
    ],
)
def test_chembl_preserves_stereoisomers(
    first,
    second,
    chembl_standardizer,
):
    first_result = clean_smiles(
        first,
        standardization="chembl",
    )

    second_result = clean_smiles(
        second,
        standardization="chembl",
    )

    assert first_result == canonical_smiles(first)
    assert second_result == canonical_smiles(second)

    assert first_result != second_result

    assert inchikey(first_result) != inchikey(
        second_result
    )


# ---------------------------------------------------------
# Invalid and excluded structures
# ---------------------------------------------------------


def test_chembl_excluded_structure(
    chembl_standardizer,
):
    mol = Chem.MolFromSmiles(EXCLUDED)

    assert mol is not None

    standardized = (
        chembl_standardizer.standardize_mol(mol)
    )

    _, excluded = chembl_standardizer.get_parent_mol(
        standardized
    )

    # Confirm this is genuinely excluded upstream.
    assert excluded

    # ScheMIST must not silently return it as a parent.
    assert clean_smiles(
        EXCLUDED,
        standardization="chembl",
    ) is None


@pytest.mark.parametrize(
    "standardization",
    ["none", "fragment", "chembl"],
)
@pytest.mark.parametrize(
    "smiles",
    [
        "not_a_smiles",
        "C1CC",
        "C(C",
    ],
)
def test_invalid_smiles(
    smiles,
    standardization,
    request,
):
    if standardization == "chembl":
        request.getfixturevalue("chembl_standardizer")

    assert clean_smiles(
        smiles,
        standardization=standardization,
    ) is None


@pytest.mark.parametrize(
    "standardization",
    ["none", "fragment", "chembl"],
)
def test_missing_molecule(
    standardization,
    request,
):
    if standardization == "chembl":
        request.getfixturevalue("chembl_standardizer")

    assert clean_mol(
        None,
        standardization=standardization,
    ) is None


# ---------------------------------------------------------
# Idempotency
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "smiles",
    [
        IBUPROFEN_SODIUM,
        LIDOCAINE_HCL,
        MIXTURE,
        DUPLICATE,
        "[13CH3]CO",
        "[2H]C([2H])([2H])O",
        "C[C@H](N)C(=O)O",
        "C/C=C/C",
        "C[N+](C)(C)CCO.[Cl-]",
    ],
)
def test_chembl_idempotency(
    smiles,
    chembl_standardizer,
):
    first = clean_smiles(
        smiles,
        standardization="chembl",
    )

    assert first is not None

    second = clean_smiles(
        first,
        standardization="chembl",
    )

    assert first == second


# ---------------------------------------------------------
# Direct agreement with the upstream ChEMBL backend
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "smiles",
    [
        IBUPROFEN,
        IBUPROFEN_SODIUM,
        LIDOCAINE,
        LIDOCAINE_HCL,
        PARACETAMOL,
        CAFFEINE,
        MIXTURE,
        DUPLICATE,
        f"{PARACETAMOL}.O",
        f"{MIXTURE}.O",
        "[13CH3]CO",
        "[2H]C([2H])([2H])O",
        "C[C@H](N)C(=O)O",
        "C[C@@H](N)C(=O)O",
        "C/C=C/C",
        "C/C=C\\C",
        "C[N+](C)(C)CCO.[Cl-]",
        "[Na+].[Cl-]",
        EXCLUDED,
    ],
)
def test_chembl_matches_upstream(
    smiles,
    chembl_standardizer,
):
    mol = sanitize_smiles_to_mol(smiles)

    assert mol is not None

    standardized = (
        chembl_standardizer.standardize_mol(
            Chem.Mol(mol)
        )
    )

    parent, excluded = (
        chembl_standardizer.get_parent_mol(
            standardized
        )
    )

    observed = clean_smiles(
        smiles,
        standardization="chembl",
    )

    if excluded:
        assert observed is None
        return

    Chem.SanitizeMol(parent)
    parent = Chem.RemoveHs(parent)

    expected = Chem.MolToSmiles(parent)

    assert observed == expected

    assert inchikey(observed) == Chem.MolToInchiKey(
        parent
    )


# ---------------------------------------------------------
# Configuration errors
# ---------------------------------------------------------


def test_unknown_standardization():
    with pytest.raises(ValueError):
        clean_smiles(
            "CCO",
            standardization="unknown",
        )


@pytest.mark.parametrize(
    "standardization",
    ["fragment", "chembl"],
)
def test_conflicting_skip_desalt(standardization):
    with pytest.raises(ValueError):
        clean_smiles(
            "CCO",
            skip_desalt=True,
            standardization=standardization,
        )


def test_chembl_rejects_protonation():
    with pytest.raises(ValueError):
        clean_smiles(
            "CCO",
            standardization="chembl",
            protonate=True,
        )


def test_chembl_rejects_fragment_reporting():
    with pytest.raises(ValueError):
        clean_smiles(
            "CN.Cl",
            standardization="chembl",
            return_all_fragments=True,
        )


# ---------------------------------------------------------
# Optional dependency
# ---------------------------------------------------------


def test_chembl_dependency_is_optional(monkeypatch):
    import builtins
    import sys

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith("chembl_structure_pipeline"):
            raise ModuleNotFoundError(
                "chembl_structure_pipeline"
            )

        return original_import(name, *args, **kwargs)

    for module in tuple(sys.modules):
        if module.startswith("chembl_structure_pipeline"):
            monkeypatch.delitem(
                sys.modules,
                module,
                raising=False,
            )

    monkeypatch.setattr(
        builtins,
        "__import__",
        guarded_import,
    )

    # Neither the default backend nor none should need
    # the optional ChEMBL dependency.
    assert clean_smiles("CN.Cl") == "CN"

    assert clean_smiles(
        "CN.Cl",
        standardization="fragment",
    ) == "CN"

    assert clean_smiles(
        "CN.Cl",
        standardization="none",
    ) == "CN.Cl"

    # Explicitly requesting the unavailable backend
    # should raise an informative dependency error.
    with pytest.raises(
        ImportError,
        match=r"schemist\[chembl\]",
    ):
        clean_smiles(
            "CN.Cl",
            standardization="chembl",
        )


@pytest.mark.parametrize(
    "standardization",
    ["none", "fragment", "chembl"],
)
def test_standardization_removes_explicit_hydrogens(
    standardization,
    request,
):
    if standardization == "chembl":
        request.getfixturevalue("chembl_standardizer")

    mol = Chem.AddHs(
        Chem.MolFromSmiles("CCO")
    )

    group = clean_mol(
        mol,
        standardization=standardization,
        keep_H=False,
    )

    assert group is not None

    assert group.parent.GetNumAtoms() == 3

    assert all(
        atom.GetAtomicNum() != 1
        for atom in group.parent.GetAtoms()
    )


@pytest.mark.parametrize(
    "standardization",
    ["none", "fragment"],
)
def test_standardization_keeps_explicit_hydrogens(
    standardization,
):
    mol = Chem.AddHs(
        Chem.MolFromSmiles("CCO")
    )

    group = clean_mol(
        mol,
        standardization=standardization,
        keep_H=True,
    )

    assert group is not None

    assert group.parent.GetNumAtoms() == mol.GetNumAtoms()


def test_skip_desalt_removes_explicit_hydrogens():
    mol = Chem.AddHs(
        Chem.MolFromSmiles("CCO.Cl")
    )

    group = clean_mol(
        mol,
        skip_desalt=True,
    )

    assert group is not None

    assert Chem.MolToSmiles(group.parent) == "CCO.Cl"
