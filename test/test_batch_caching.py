import pytest
from requests.exceptions import Timeout

from schemist.converting.caching import cached_batch_lookup


@pytest.fixture
def lookup():
    calls = []

    def fetch(query, **kwargs):
        keys = query.split(",")
        calls.append(keys)

        return [
            None if key == "UNKNOWN" else key.lower()
            for key in keys
        ]

    return fetch, calls


def test_batch_lookup_deduplicates(tmp_path, lookup):
    fetch, calls = lookup

    result = cached_batch_lookup(
        ["A", "A", "B", None, "C", "B"],
        fetch=fetch,
        namespace="test",
        chunksize=2,
        cache_dir=tmp_path,
    )

    assert result == ["a", "a", "b", None, "c", "b"]
    assert calls == [["A", "B"], ["C"]]


def test_batch_lookup_reuses_individual_cache(
    tmp_path, lookup
):
    fetch, calls = lookup

    kwargs = {
        "fetch": fetch,
        "namespace": "test",
        "cache_dir": tmp_path,
    }

    assert cached_batch_lookup(
        ["A", "B", "C"], **kwargs
    ) == ["a", "b", "c"]

    assert cached_batch_lookup(
        ["C", "D", "A", "D"],
        chunksize=1,
        **kwargs,
    ) == ["c", "d", "a", "d"]

    assert calls == [["A", "B", "C"], ["D"]]


def test_batch_lookup_warm_cache(tmp_path, lookup):
    fetch, calls = lookup

    kwargs = {
        "fetch": fetch,
        "namespace": "test",
        "cache_dir": tmp_path,
    }

    cached_batch_lookup(["A", "B"], **kwargs)
    calls.clear()

    assert cached_batch_lookup(
        ["B", "A", "B"], **kwargs
    ) == ["b", "a", "b"]

    assert calls == []


def test_batch_lookup_missing(tmp_path, lookup):
    fetch, calls = lookup

    result = cached_batch_lookup(
        [None, None],
        fetch=fetch,
        namespace="test",
        cache_dir=tmp_path,
    )

    assert result == [None, None]
    assert calls == []


def test_batch_lookup_empty(tmp_path, lookup):
    fetch, calls = lookup

    assert cached_batch_lookup(
        [],
        fetch=fetch,
        namespace="test",
        cache_dir=tmp_path,
    ) == []

    assert calls == []


def test_batch_lookup_unresolved(tmp_path, lookup):
    fetch, calls = lookup

    kwargs = {
        "fetch": fetch,
        "namespace": "test",
        "cache_dir": tmp_path,
    }

    assert cached_batch_lookup(
        ["A", "UNKNOWN", "UNKNOWN"], **kwargs
    ) == ["a", None, None]

    assert cached_batch_lookup(
        ["A", "UNKNOWN"], **kwargs
    ) == ["a", None]

    assert calls == [
        ["A", "UNKNOWN"],
        ["UNKNOWN"],
    ]


def test_batch_lookup_namespaces(tmp_path, lookup):
    fetch, calls = lookup

    for namespace in ("first", "second"):
        cached_batch_lookup(
            ["A"],
            fetch=fetch,
            namespace=namespace,
            cache_dir=tmp_path,
        )

    assert calls == [["A"], ["A"]]


def test_batch_lookup_failure_not_cached(
    tmp_path, lookup
):
    fetch, calls = lookup

    def failing_fetch(query, **kwargs):
        raise Timeout("Temporary network failure")

    with pytest.raises(Timeout):
        cached_batch_lookup(
            ["A"],
            fetch=failing_fetch,
            namespace="test",
            cache_dir=tmp_path,
        )

    assert cached_batch_lookup(
        ["A"],
        fetch=fetch,
        namespace="test",
        cache_dir=tmp_path,
    ) == ["a"]

    assert calls == [["A"]]


def test_batch_lookup_cardinality(tmp_path, lookup):
    fetch, calls = lookup

    def malformed_fetch(query, **kwargs):
        return ["a"]

    with pytest.raises(ValueError):
        cached_batch_lookup(
            ["A", "B"],
            fetch=malformed_fetch,
            namespace="test",
            cache_dir=tmp_path,
        )

    assert cached_batch_lookup(
        ["A", "B"],
        fetch=fetch,
        namespace="test",
        cache_dir=tmp_path,
    ) == ["a", "b"]

    assert calls == [["A", "B"]]


def test_inchikey2pubchem_individual_cache(
    tmp_path, monkeypatch
):
    from schemist.converting import converting as conv

    calls = []

    def fetch(query, **kwargs):
        keys = query.split(",")
        calls.append(keys)

        return [
            {
                "pubchem_id": f"CID:{ord(key)}",
                "pubchem_name": key.lower(),
            }
            for key in keys
        ]

    monkeypatch.setattr(
        conv,
        "_inchikey2pubchem_name_id",
        fetch,
    )

    converter = conv.CONVERTER_REGISTRY[
        ("inchikey", ("pubchem_id", "pubchem_name"))
    ]

    result = converter(
        ["A", "A", None, "B"],
        cache_dir=tmp_path,
    )

    assert result == [
        {"pubchem_id": "CID:65", "pubchem_name": "a"},
        {"pubchem_id": "CID:65", "pubchem_name": "a"},
        {"pubchem_id": None, "pubchem_name": None},
        {"pubchem_id": "CID:66", "pubchem_name": "b"},
    ]

    result = converter(
        ["B", "C", "A", "C"],
        cache_dir=tmp_path,
    )

    assert [r["pubchem_id"] for r in result] == [
        "CID:66",
        "CID:67",
        "CID:65",
        "CID:67",
    ]

    assert calls == [["A", "B"], ["C"]]