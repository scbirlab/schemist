import pytest
from rdkit.Chem import MolFromSmiles
from schemist.converting import CONVERTER_REGISTRY, CONVERTER_COSTS

LOCAL_FROM_MOL = [
    e for e in CONVERTER_REGISTRY
    if e[0] == "mol" and CONVERTER_COSTS[e] == 1 and isinstance(e[1], str)
]
print(LOCAL_FROM_MOL)

@pytest.mark.parametrize("edge", LOCAL_FROM_MOL, ids=lambda e: "->".join(e))
def test_local_converter_cardinality_and_nulls(edge):
    mols = [MolFromSmiles(s) for s in ("CCO", "c1ccccc1", "CC(=O)O")] + [None]
    out = list(CONVERTER_REGISTRY[edge](mols))
    assert len(out) == len(mols)
    assert out[-1] is None
    assert all(v is not None for v in out[:-1])


REMOTE_FROM_SMILES = [
    e for e in CONVERTER_REGISTRY
    if e[0] == "smiles" and CONVERTER_COSTS[e] == 10 and isinstance(e[1], str)
]

@pytest.mark.parametrize("edge", REMOTE_FROM_SMILES, ids=lambda e: "->".join(e))
def test_local_converter_cardinality_and_nulls(edge):
    mols = ["CCO", "c1ccccc1", "CC(=O)O", None]
    out = list(CONVERTER_REGISTRY[edge](mols))
    assert len(out) == len(mols)
    assert out[-1] is None
    assert all(v is not None for v in out[:-1])

