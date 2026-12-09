"""Regression tests for conversion cardinality and alignment."""

import pandas as pd
import pytest

from schemist.converting import (
    convert_string_representation,
)
from schemist.converting import converting as conv
from schemist.tables import converter


@pytest.mark.parametrize(
    "inputs, expected",
    [
        ([], []),
        (["CCO"], ["C2H6O"]),
        ([None], [None]),
        (
            [None] * 1000,
            [None] * 1000,
        ),
        (
            ["CCO"] * 1000,
            ["C2H6O"] * 1000,
        ),
        (
            ["CCO", None, "invalid_smiles", "CCO", "CC"],
            ["C2H6O", None, None, "C2H6O", "C2H6"],
        ),
    ],
)
def test_conversion_batch_cardinality(inputs, expected):
    result = convert_string_representation(
        inputs,
        input_representation="smiles",
        output_representation="formula",
        return_batch=True,
    )

    assert isinstance(result, list)
    assert len(result) == len(inputs)
    assert result == expected


@pytest.mark.parametrize(
    "value",
    ["CCO", ["CCO"]],
)
def test_singleton_scalar_compatibility(value):
    assert convert_string_representation(
        value,
        output_representation="formula",
    ) == "C2H6O"


def test_singleton_missing_scalar():
    assert convert_string_representation(
        None,
        output_representation="formula",
    ) is None


def test_singleton_multiple_outputs():
    result = convert_string_representation(
        ["CCO"],
        output_representation=["formula", "smiles"],
        return_batch=True,
    )

    assert result == {
        "formula": ["C2H6O"],
        "smiles": ["CCO"],
    }


def test_singleton_removed_fragments():
    result = convert_string_representation(
        ["CN.Cl"],
        output_representation="smiles",
        return_all_fragments=True,
        return_batch=True,
    )

    assert result == {
        "smiles": ["CN"],
        "smiles_salt": ["Cl"],
    }


def test_failed_intermediate_batch(monkeypatch, tmp_path):

    monkeypatch.setattr(
        conv,
        "_pubchem_smiles_lookup",
        lambda query, **kwargs: [
            "CCO" for _ in query.split(",")
        ],
    )

    def failed_lookup(*args, **kwargs):
        raise RuntimeError("Simulated batch lookup failure")

    monkeypatch.setattr(
        conv,
        "_inchikey2pubchem_name_id",
        failed_lookup,
    )

    def unexpected_lookup(*args, **kwargs):
        pytest.fail(
            "Should not request ChEMBL IDs for missing CIDs."
        )

    monkeypatch.setattr(
        conv,
        "_lookup_chembl_from_pubchem",
        unexpected_lookup,
    )

    df = pd.DataFrame({
        "cid": [123] * 1000,
    })

    errors, result = converter(
        df,
        column="cid",
        input_representation="pubchem_id",
        output_representation="chembl_id",
        prefix="molecule_",
        cache_dir=str(tmp_path),
    )

    assert len(result) == 1000
    assert result.index.equals(df.index)
    assert result["molecule_chembl_id"].isna().all()
    assert errors["molecule_chembl_id"] == 1000


def test_chained_conversion_alignment(monkeypatch, tmp_path):
    from rdkit import Chem

    smiles_by_cid = {
        "1": "CC",
        "2": "CCO",
    }

    cid_by_inchikey = {
        Chem.MolToInchiKey(
            Chem.MolFromSmiles(smiles)
        ): cid
        for cid, smiles in smiles_by_cid.items()
    }

    chembl_by_cid = {
        "1": "CHEMBL1",
        "2": "CHEMBL2",
    }

    def lookup_smiles(query, **kwargs):
        return [
            smiles_by_cid.get(cid)
            for cid in query.split(",")
        ]

    def lookup_pubchem(query, **kwargs):
        return [
            {
                "pubchem_id": cid_by_inchikey.get(key),
                "pubchem_name": None,
            }
            for key in query.split(",")
        ]

    def lookup_chembl(query, **kwargs):
        return [
            chembl_by_cid.get(cid)
            for cid in query.split(",")
        ]

    monkeypatch.setattr(
        conv,
        "_pubchem_smiles_lookup",
        lookup_smiles,
    )

    monkeypatch.setattr(
        conv,
        "_inchikey2pubchem_name_id",
        lookup_pubchem,
    )

    monkeypatch.setattr(
        conv,
        "_lookup_chembl_from_pubchem",
        lookup_chembl,
    )

    df = pd.DataFrame(
        {"cid": [1, None, 2, 1, 999, 2]},
        index=[10, 20, 30, 40, 50, 60],
    )

    errors, result = converter(
        df,
        column="cid",
        input_representation="pubchem_id",
        output_representation="chembl_id",
        prefix="molecule_",
        cache_dir=str(tmp_path),
    )

    assert result.index.equals(df.index)
    assert len(result) == len(df)

    assert result["molecule_chembl_id"].fillna("").tolist() == [
        "CHEMBL1",
        "",
        "CHEMBL2",
        "CHEMBL1",
        "",
        "CHEMBL2",
    ]

    assert errors["molecule_chembl_id"] == 2


@pytest.mark.parametrize(
    "malformed_result",
    [
        [],
        [None],
        [None, None, None],
        "CCO",
    ],
)
def test_invalid_converter_cardinality(
    monkeypatch,
    malformed_result,
):
    monkeypatch.setitem(
        conv.CONVERTER_REGISTRY,
        ("smiles", "mol"),
        lambda *args, **kwargs: malformed_result,
    )

    with pytest.raises(
        ValueError,
        match="Conversion smiles -> mol",
    ):
        conv._x2x0(
            ["CCO", "CCO"],
            input_representation="smiles",
            output_representation="mol",
            return_batch=True,
        )


def test_vectorized_multivalued_outputs():
    @conv._vectorize
    def mock_lookup(value):
        return ["CHEMBL1", "CHEMBL2"]

    assert mock_lookup("CCO") == [
        "CHEMBL1",
        "CHEMBL2",
    ]

    assert mock_lookup(["CCO"]) == [
        ["CHEMBL1", "CHEMBL2"],
    ]

    assert mock_lookup(["CCO", None, "CC"]) == [
        ["CHEMBL1", "CHEMBL2"],
        None,
        ["CHEMBL1", "CHEMBL2"],
    ]


@pytest.mark.parametrize(
    "values",
    [
        [],
        ["CCO"],
        [None],
        ["invalid_smiles"],
    ],
)
def test_small_dataframe_cardinality(values):

    df = pd.DataFrame({"smiles": values})

    errors, result = converter(
        df,
        output_representation=["formula", "inchikey"],
        prefix="molecule_",
    )

    assert len(result) == len(df)
    assert result.index.equals(df.index)

    assert "molecule_formula" in result.columns
    assert "molecule_inchikey" in result.columns


def test_format_local_conversion_path():
    assert conv._format_conversion_path(
        "smiles",
        "formula",
    ) == "smiles -> mol -> formula (cost=2)"


def test_format_identity_conversion_path():
    assert conv._format_conversion_path(
        "smiles",
        "SMILES",
    ) == "smiles (cost=0)"


def test_format_composite_conversion_path():
    assert conv._format_conversion_path(
        "mol",
        "chembl_id",
    ) == (
        "mol -> inchikey -> "
        "(pubchem_id, pubchem_name) -> "
        "pubchem_id -> chembl_id (cost=31)"
    )


def test_cli_conversion_path_reporting(capsys):
    from schemist.cli import _report_conversion_paths

    _report_conversion_paths(
        "pubchem_id",
        ["formula", "chembl_id"],
    )

    captured = capsys.readouterr()

    assert captured.out == ""

    assert (
        "Input: pubchem_id -> smiles -> mol (cost=11)"
        in captured.err
    )

    assert "Molecular cleaning" in captured.err

    assert (
        "Output: mol -> formula (cost=1)"
        in captured.err
    )

    assert (
        "Output: mol -> inchikey -> "
        "(pubchem_id, pubchem_name) -> "
        "pubchem_id -> chembl_id (cost=31)"
        in captured.err
    )