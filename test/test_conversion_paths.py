
import pytest

from rdkit import Chem

from schemist.converting import (
    CONVERTER_REGISTRY,
    CONVERTER_COSTS,
    _FROM_FUNCTIONS,
    _TO_FUNCTIONS,
    convert_string_representation,
)
from schemist.converting import converting as conv


def test_registry_cost_consistency():
    assert CONVERTER_REGISTRY.keys() == CONVERTER_COSTS.keys()
    assert all(
        cost > 0
        for cost in CONVERTER_COSTS.values()
    )


@pytest.mark.parametrize("representation", _FROM_FUNCTIONS)
def test_input_representations_reachable(representation):
    path = conv._find_path(representation, "mol")
    assert path
    assert path[0][0] == representation
    assert path[-1][1] == "mol"


@pytest.mark.parametrize("representation", _TO_FUNCTIONS)
def test_output_representations_reachable(representation):
    path = conv._find_path("mol", representation)
    assert path
    assert path[0][0] == "mol"
    assert path[-1][1] == representation


def test_required_public_representations():
    # Explicit assertions are necessary: registry-derived
    # parametrisation cannot detect disappearing formats.
    assert {
        "aa_seq",
        "smiles",
        "inchi",
        "name",
        "pubchem_id",
        "chembl_id",
    }.issubset(_FROM_FUNCTIONS)

    assert {
        "smiles",
        "inchikey",
        "nonstandard_inchikey",
        "mnemonic",
        "hash",
        "id",
        "permuted_smiles",
        "formula",
        "inchikey14",
    }.issubset(_TO_FUNCTIONS)


def test_cheapest_path_not_fewest_edges(monkeypatch):
    costs = {
        ("a", "d"): 10,
        ("a", "b"): 1,
        ("b", "c"): 1,
        ("c", "d"): 1,
    }

    monkeypatch.setattr(
        conv,
        "CONVERTER_COSTS",
        costs,
    )

    assert conv._find_path("a", "d") == [
        ("a", "b"),
        ("b", "c"),
        ("c", "d"),
    ]


def test_path_tie_breaking(monkeypatch):
    costs = {
        ("a", "b"): 1,
        ("a", "c"): 1,
        ("b", "d"): 1,
        ("c", "d"): 1,
    }

    monkeypatch.setattr(
        conv,
        "CONVERTER_COSTS",
        costs,
    )

    assert conv._find_path("a", "d") == [
        ("a", "b"),
        ("b", "d"),
    ]


def test_unreachable_path():
    with pytest.raises(NotImplementedError):
        conv._find_path("formula", "mol")


def test_identity_path():
    assert conv._find_path("smiles", "SMILES") == []


def test_local_conversion_path():
    assert conv._find_path("smiles", "formula") == [
        ("smiles", "mol"),
        ("mol", "formula"),
    ]


def test_mnemonic_conversion():
    result = convert_string_representation(
        "CCO",
        output_representation="mnemonic",
    )
    assert isinstance(result, str)
    assert result


def test_formula():
    assert convert_string_representation(
        "CCO",
        output_representation="formula",
    ) == "C2H6O"


def test_inchikey14():
    outputs = convert_string_representation(
        "CCO",
        output_representation=[
            "inchikey",
            "inchikey14",
        ],
    )

    assert len(outputs["inchikey14"]) == 14
    assert outputs["inchikey14"] == (
        outputs["inchikey"].split("-")[0]
    )


def test_permuted_smiles_preserves_identity():
    original = "CC(=O)Oc1ccccc1C(=O)O"

    result = convert_string_representation(
        original,
        output_representation="permuted_smiles",
    )

    assert Chem.MolToInchiKey(
        Chem.MolFromSmiles(result)
    ) == Chem.MolToInchiKey(
        Chem.MolFromSmiles(original)
    )


@pytest.fixture(
    params=["name", "pubchem_id", "chembl_id"]
)
def remote_salt(request, monkeypatch):
    representation = request.param

    if representation == "name":
        monkeypatch.setattr(
            conv,
            "_lookup_name_smiles",
            lambda *args, **kwargs: "CN.Cl",
        )
        value = "mock compound hydrochloride"

    elif representation == "pubchem_id":
        monkeypatch.setattr(
            conv,
            "_pubchem_smiles_lookup",
            lambda query, **kwargs: [
                "CN.Cl" for _ in query.split(",")
            ],
        )
        value = "2244"

    else:
        monkeypatch.setattr(
            conv,
            "_lookup_chembl_smiles",
            lambda query, **kwargs: [
                "CN.Cl" for _ in query.split(",")
            ],
        )
        value = "CHEMBL25"

    return representation, value


def test_remote_default_desalting(remote_salt):
    representation, value = remote_salt

    assert convert_string_representation(
        value,
        input_representation=representation,
    ) == "CN"


def test_remote_skip_desalt(remote_salt):
    representation, value = remote_salt

    assert convert_string_representation(
        value,
        input_representation=representation,
        skip_desalt=True,
    ) == "CN.Cl"


def test_remote_removed_fragments(remote_salt):
    representation, value = remote_salt

    result = convert_string_representation(
        value,
        input_representation=representation,
        return_all_fragments=True,
    )

    assert result == {
        "smiles": "CN",
        "smiles_salt": "Cl",
    }


def test_remote_output_specific_kwargs(remote_salt):
    representation, value = remote_salt

    result = convert_string_representation(
        value,
        input_representation=representation,
        output_representation="id",
        n=12,
        prefix="test:",
    )

    assert isinstance(result, str)
    assert result.startswith("test:")
    assert len(result.removeprefix("test:")) == 12


def test_invalid_name_mode():
    with pytest.raises(ValueError, match="mode"):
        convert_string_representation(
            "aspirin",
            input_representation="name",
            mode="invalid",
        )



def test_pubchem_dataframe_conversion(monkeypatch):
    import pandas as pd
    from schemist.tables import converter

    def lookup(query, **kwargs):
        mapping = {
            "1": "CC",
            "2": "CCO",
        }
        return [
            mapping.get(cid)
            for cid in query.split(",")
        ]

    monkeypatch.setattr(
        conv,
        "_pubchem_smiles_lookup",
        lookup,
    )

    df = pd.DataFrame({
        "cid": [1, None, 2, 1],
    })

    errors, result = converter(
        df,
        column="cid",
        input_representation="pubchem_id",
        output_representation="smiles",
    )

    assert len(result) == len(df)
    assert result["smiles"].fillna("").tolist() == [
        "CC",
        "",
        "CCO",
        "CC",
    ]
    assert errors["smiles"] == 1
