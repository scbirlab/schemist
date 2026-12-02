
import inspect
import json

import pytest
import requests

from schemist.converting import converting as conv
from schemist.converting import rest_lookup as rest


def response(payload, status=200):
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps(payload).encode("utf-8")
    r.headers["Content-Type"] = "application/json"
    return r


def parse(fn, query, payload, status=200):
    # Bypass HTTP and caching decorators, testing the
    # actual response parser in isolation.
    return inspect.unwrap(fn)(
        query,
        response(payload, status),
    )


@pytest.mark.parametrize(
    "value, expected",
    [
        (2244, "2244"),
        (2244.0, "2244"),
        ("2244", "2244"),
        ("CID:2244", "2244"),
        ("cid: 2244 ", "2244"),
        ("0002244", "2244"),
        ("2244.00", "2244"),
        (None, None),
        (float("nan"), None),
        ("nan", None),
        ("", None),
        ("invalid", None),
        ("CID:", None),
        ("1,2", None),
        (-1, None),
        (0, None),
        (True, None),
        (2244.5, None),
    ],
)
def test_clean_cid(value, expected):
    assert rest._clean_cid(value) == expected


def test_pubchem_response_alignment():
    payload = {
        "PropertyTable": {
            "Properties": [
                {"CID": 2, "SMILES": "CCO"},
                {"CID": 1, "SMILES": "CC"},
            ]
        }
    }

    result = parse(
        rest._pubchem_id2smiles,
        "1,2,3,1",
        payload,
    )

    assert result == [
        "CC",
        "CCO",
        None,
        "CC",
    ]


def test_pubchem_fault():
    assert parse(
        rest._pubchem_id2smiles,
        "1,2,3",
        {
            "Fault": {
                "Code": "PUGREST.NotFound"
            }
        },
        status=404,
    ) == [None, None, None]


def test_pubchem_legacy_smiles_field():
    payload = {
        "PropertyTable": {
            "Properties": [
                {
                    "CID": 1,
                    "IsomericSMILES": "C/C=C/C",
                }
            ]
        }
    }

    assert parse(
        rest._pubchem_id2smiles,
        "1",
        payload,
    ) == ["C/C=C/C"]


def test_pubchem_batch_alignment(monkeypatch):
    calls = []

    def lookup(query, **kwargs):
        calls.append(query)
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

    result = conv.CONVERTER_REGISTRY[
        ("pubchem_id", "smiles")
    ]([
        1,
        None,
        "CID:2",
        1.0,
        "invalid",
        float("nan"),
    ])

    assert list(result) == [
        "CC",
        None,
        "CCO",
        "CC",
        None,
        None,
    ]

    assert calls == ["1,2"]


def test_pubchem_failed_batch_subdivision(monkeypatch):
    calls = []

    def lookup(query, **kwargs):
        calls.append(query)
        keys = query.split(",")

        # Simulate an API rejecting the complete batch
        # if it contains an unknown CID.
        if "999" in keys:
            return [None] * len(keys)

        return [
            {"1": "CC", "2": "CCO"}[key]
            for key in keys
        ]

    monkeypatch.setattr(
        conv,
        "_pubchem_smiles_lookup",
        lookup,
    )

    result = conv.CONVERTER_REGISTRY[
        ("pubchem_id", "smiles")
    ]([1, 999, 2])

    assert list(result) == [
        "CC",
        None,
        "CCO",
    ]

    assert calls[0] == "1,999,2"


def test_chembl_response_alignment():
    payload = {
        "molecules": [
            {
                "molecule_chembl_id": "CHEMBL2",
                "molecule_structures": None,
            },
            {
                "molecule_chembl_id": "CHEMBL1",
                "molecule_structures": {
                    "canonical_smiles": "CCO"
                },
            },
        ]
    }

    result = parse(
        rest._chembl2smiles,
        "CHEMBL1,CHEMBL2,CHEMBL3,CHEMBL1",
        payload,
    )

    assert result == [
        "CCO",
        None,
        None,
        "CCO",
    ]


def test_chembl_name_nullable_fields():
    payload = {
        "molecules": [
            {
                "pref_name": None,
                "molecule_structures": None,
            },
            {
                "pref_name": "TEST COMPOUND",
                "molecule_structures": None,
            },
            {
                "pref_name": "TEST COMPOUND",
                "molecule_structures": {
                    "canonical_smiles": "CCO"
                },
            },
        ]
    }

    assert parse(
        rest._chembl_name2smiles,
        "test compound",
        payload,
    ) == "CCO"


def test_chembl_name_no_matching_structure():
    payload = {
        "molecules": [
            {
                "pref_name": "TEST COMPOUND",
                "molecule_structures": None,
            }
        ]
    }

    assert parse(
        rest._chembl_name2smiles,
        "test compound",
        payload,
    ) is None


def test_name_query_encoding(monkeypatch):
    calls = []

    def chembl(query, **kwargs):
        calls.append(("chembl", query))
        return None

    def pubchem(query, **kwargs):
        calls.append(("pubchem", query))
        return None

    def opsin(query, **kwargs):
        calls.append(("opsin", query))
        return "CCO"

    monkeypatch.setattr(
        conv,
        "_chembl_name2smiles_lookup",
        chembl,
    )
    monkeypatch.setattr(
        conv,
        "_pubchem_name2smiles_lookup",
        pubchem,
    )
    monkeypatch.setattr(
        conv,
        "_opsin_name2smiles_lookup",
        opsin,
    )

    assert conv._lookup_name_smiles(
        "test compound"
    ) == "CCO"

    assert calls == [
        ("chembl", "test compound"),
        ("pubchem", "test%20compound"),
        ("opsin", "test%20compound"),
    ]


@pytest.mark.parametrize(
    "exception",
    [
        requests.exceptions.Timeout,
        requests.exceptions.ConnectionError,
        requests.exceptions.HTTPError,
    ],
)
def test_name_lookup_network_fallback(
    monkeypatch,
    exception,
):
    def fail(*args, **kwargs):
        raise exception("Simulated service failure")

    monkeypatch.setattr(
        conv,
        "_chembl_name2smiles_lookup",
        fail,
    )
    monkeypatch.setattr(
        conv,
        "_pubchem_name2smiles_lookup",
        lambda *args, **kwargs: "CCO",
    )

    assert conv._lookup_name_smiles(
        "ethanol"
    ) == "CCO"


def test_name_lookup_short_circuit(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail(
            "Provider called after successful lookup"
        )

    monkeypatch.setattr(
        conv,
        "_chembl_name2smiles_lookup",
        lambda *args, **kwargs: "CCO",
    )
    monkeypatch.setattr(
        conv,
        "_pubchem_name2smiles_lookup",
        unexpected,
    )
    monkeypatch.setattr(
        conv,
        "_opsin_name2smiles_lookup",
        unexpected,
    )

    assert conv._lookup_name_smiles(
        "ethanol"
    ) == "CCO"
