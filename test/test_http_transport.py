import requests
import pytest

from schemist.converting.rest_lookup import (
    _pubchem_name2smiles,
    _name2opsin_smiles,
)


def test_pubchem_name_post(monkeypatch, tmp_path):
    calls = []

    def request(**kwargs):
        calls.append(kwargs)

        response = requests.Response()
        response.status_code = 200
        response.url = kwargs["url"]
        response._content = (
            b'{"PropertyTable":{"Properties":'
            b'[{"SMILES":"CCO"}]}}'
        )
        return response

    monkeypatch.setattr(requests, "request", request)

    name = "EXAMPLE (+/-)"

    result = _pubchem_name2smiles(
        name,
        cache_dir=str(tmp_path),
        wait=0,
        quiet=True,
    )

    assert result == "CCO"
    assert calls[0]["method"] == "POST"
    assert calls[0]["data"]["name"] == name
    assert "json" not in calls[0]


@pytest.mark.parametrize("status", [400, 404])
def test_opsin_unresolved(
    status, monkeypatch, tmp_path
):
    def request(**kwargs):
        response = requests.Response()
        response.status_code = status
        response.url = kwargs["url"]
        response._content = b"Unable to parse name"
        return response

    monkeypatch.setattr(requests, "request", request)

    assert _name2opsin_smiles(
        "UNKNOWN",
        cache_dir=str(tmp_path),
        wait=0,
        quiet=True,
    ) is None
