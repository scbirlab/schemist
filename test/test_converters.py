import pytest
from rdkit.Chem import MolFromSmiles
from schemist.converting import CONVERTER_REGISTRY, CONVERTER_COSTS

LOCAL_FROM_MOL = [
    e for e in CONVERTER_REGISTRY
    if e[0] == "mol" and CONVERTER_COSTS[e] == 1 and isinstance(e[1], str)
]

@pytest.mark.parametrize("edge", LOCAL_FROM_MOL, ids=lambda e: "->".join(e))
def test_local_converter_cardinality_and_nulls(edge):
    mols = [MolFromSmiles(s) for s in ("CCO", "c1ccccc1", "CC(=O)O")] + [None]
    out = list(CONVERTER_REGISTRY[edge](mols))
    assert len(out) == len(mols)
    assert out[-1] is None
    assert all(v is not None for v in out[:-1])


REMOTE_FROM_NAMES = [
    e for e in CONVERTER_REGISTRY
    if 
        e[0] == "name"
        and CONVERTER_COSTS[e] >= 10 
        and isinstance(e[1], str)
]
@pytest.mark.integration
@pytest.mark.parametrize("edge", REMOTE_FROM_NAMES, ids=lambda e: "->".join(e))
def test_name_converter_cardinality_and_nulls(tmpdir, edge):
    mols = ["aspirin", "rifampin", "kanamycin sulfate", None]
    out = list(CONVERTER_REGISTRY[edge](mols, cache_dir=tmpdir))
    assert len(out) == len(mols)
    assert out[-1] is None
    assert all(v is not None for v in out[:-1])


REMOTE_FROM_PUBCHEM = [
    e for e in CONVERTER_REGISTRY
    if 
        e[0] == "pubchem_id"
        and CONVERTER_COSTS[e] >= 10 
        and isinstance(e[1], str)
]
@pytest.mark.integration
@pytest.mark.parametrize("edge", REMOTE_FROM_PUBCHEM, ids=lambda e: "->".join(e))
def test_pubchem_converter_cardinality_and_nulls(tmpdir, edge):
    mols = [815, 123, None]
    out = list(CONVERTER_REGISTRY[edge](mols, cache_dir=tmpdir))
    assert len(out) == len(mols)
    assert out[-1] is None
    assert all(v is not None for v in out[:-1])


REMOTE_FROM_INCHIKEY = [
    e for e in CONVERTER_REGISTRY
    if 
        e[0] == "inchikey"
        and CONVERTER_COSTS[e] >= 10 
        and isinstance(e[1], str)
]
@pytest.mark.integration
@pytest.mark.parametrize("edge", REMOTE_FROM_INCHIKEY, ids=lambda e: "->".join(e))
def test_remote_inchikey_converter_cardinality_and_nulls(tmpdir, edge):
    mols = [
        "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",  # aspirin
        "RYYVLZVUVIJVGH-UHFFFAOYSA-N",  # caffeine
        None,
    ]
    out = list(CONVERTER_REGISTRY[edge](mols, cache_dir=tmpdir))
    assert len(out) == len(mols)
    assert out[-1] is None
    assert all([v is not None for v in out[:-1]])
