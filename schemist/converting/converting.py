"""Converting between chemical representation formats."""

from typing import TYPE_CHECKING, Any
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache, wraps
import heapq
from inspect import Parameter, signature
from itertools import count
from urllib.parse import quote

from carabiner import cast, print_err
from carabiner.cast import flatten
from carabiner.decorators import return_none_on_error, vectorize

try:
    from itertools import batched
except ImportError:
    from carabiner.itertools import batched

if TYPE_CHECKING:
    from rdkit.Chem import Mol
else:
    Mol = Any

from ..cleaning import clean_mol, sanitize_smiles_to_mol, DEFAULT_PH
from ..typing import StrOrIterable, OptionalStrOrIterable, OptionalMol, OptionalMolOrIterable, MolOrIterable
from .rest_lookup import (
    _clean_cid,
    _inchikey2pubchem_name_id,
    _lookup_chembl_from_pubchem,
    _inchikey2cactus_name as _lookup_cactus_name,
    _inchikey2chembl_id as _lookup_chembl_id,
    _pubchem_id2smiles as _pubchem_smiles_lookup,
    _chembl_name2smiles as _chembl_name2smiles_lookup,
    _pubchem_name2smiles as _pubchem_name2smiles_lookup,
    _name2cactus_smiles as _cactus_name2smiles_lookup,
    _name2opsin_smiles as _opsin_name2smiles_lookup,
    _chembl2smiles as _lookup_chembl_smiles
)
from .utils import _strip_counterions, _strip_stereo

CONVERTER_REGISTRY: dict[tuple[str, ...], Callable] = {}
CONVERTER_COSTS: dict[tuple[str, ...], int] = {}

_NAME_MODES = ("exact", "parent", "relaxed")


def _validate_name_mode(mode: str) -> None:
    if mode not in _NAME_MODES:
        raise ValueError(
            f"Name-to-SMILES mode must be one of "
            f"{_NAME_MODES}, got {mode}"
        )


@dataclass(frozen=True)
class Converter:
    requires: str | tuple[str, ...]
    provides: str | tuple[str, ...]
    cost: int = 1
    vectorize: bool = False
    raise_errors: bool = False
    skip_cache: bool = False
    cache_size: int = 1_000
    _fn: Callable = field(init=False, default=None)

    def __post_init__(self):
        if self.cost <= 0:
            raise ValueError(f"Converter cost must be positive, got {self.cost}")
        for _attr in ("requires", "provides"):
            if isinstance(getattr(self, _attr), tuple):
                object.__setattr__(
                    self, 
                    _attr,
                    tuple(sorted(item.casefold() for item in getattr(self, _attr)))
                )
            else:
                object.__setattr__(
                    self, 
                    _attr,
                    getattr(self, _attr).casefold()
                )

    def _set_fn(self, fn: Callable)  -> "Converter":
        if not self.skip_cache and self.requires != "mol":
            fn = lru_cache(maxsize=self.cache_size)(fn)
        if not self.raise_errors:
            fn = return_none_on_error(fn)
        if self.vectorize:
            fn = vectorize(fn)
        object.__setattr__(self, "_fn", fn)
        key = (self.requires, self.provides)
        if not key in CONVERTER_REGISTRY:
            CONVERTER_REGISTRY[key] = fn
        else:
            raise ValueError(f"Path {key} already in converter registry!")
        CONVERTER_COSTS[key] = self.cost
        return self
    
    def __call__(self, *args, **kwargs):
        if self._fn is None and callable(args[0]):
            return self._set_fn(args[0])
        else:
            return self._fn(*args, **kwargs)



@Converter(requires="aa_seq", provides="mol", vectorize=True)
def _seq2mol(s: str) -> OptionalMol:
    from rdkit.Chem import MolFromSequence
    return MolFromSequence(s, sanitize=True)


@Converter(requires="helm", provides="mol", vectorize=True)
def _helm2mol(s: str) -> OptionalMol:
    from rdkit.Chem import MolFromHELM
    return MolFromHELM(s, sanitize=True)


def mini_helm2helm(s: str) -> list[str]:

    new_s = []
    token = ''
    between_sq_brackets = False

    for letter in s:
        if letter.islower() and not between_sq_brackets:
            letter = f"[d{letter.upper()}]"

        token += letter

        if letter == '[':
            between_sq_brackets = True
        elif letter == ']':
            between_sq_brackets = False

        if not between_sq_brackets:
            new_s.append(token)
            token = ''

    return "PEPTIDE1{{{inner_helm}}}$$$$".format(inner_helm='.'.join(new_s))


@Converter(requires="minihelm", provides="mol", vectorize=True)
def _mini_helm2mol(s: str) -> Mol:
    from rdkit.Chem import MolFromHELM
    s = mini_helm2helm(s)
    return MolFromHELM(s, sanitize=True)


@Converter(requires="inchi", provides="mol", vectorize=True)
def _inchi2mol(s: str) -> Mol:
    from rdkit.Chem import MolFromInchi
    return MolFromInchi(
        s, 
        sanitize=True, 
        removeHs=True,
    )

_smiles2mol = Converter(requires="smiles", provides="mol", vectorize=True)(sanitize_smiles_to_mol)

@Converter(requires="selfies", provides="mol", vectorize=True)
def _selfies2mol(s: str) -> Mol:
    import selfies as sf
    return sanitize_smiles_to_mol(sf.decoder(s))


@Converter(requires="mol", provides="clogp", vectorize=True)
def _mol2clogp(
    m: Mol
) -> float:
    from rdkit.Chem import Crippen
    return Crippen.MolLogP(m)


@Converter(requires="mol", provides="nonstandard_inchikey", vectorize=True)
def _mol2nonstandard_inchikey(
    m: Mol
) -> str:
    from rdkit.Chem import MolToInchiKey
    return MolToInchiKey(
        m, 
        options="/FixedH /SUU /RecMet /KET /15T",
    )


@Converter(requires="nonstandard_inchikey", provides="hash", vectorize=True)
def _inchikey2hash(
    inchikey: str
) -> str:
    import nemony as nm
    return nm.hash(inchikey)


@Converter(requires="nonstandard_inchikey", provides="id", vectorize=True)
def _inchikey2id(
    inchikey: str, 
    n: int = 8,
    prefix: str = "id:"
) -> str:
    return f"{prefix}{str(int(_inchikey2hash(inchikey), 16))[:n]}"


@Converter(requires="mol", provides="smiles", vectorize=True)
def _mol2isomeric_canonical_smiles(
    m: Mol
) -> str:
    from rdkit.Chem import MolToSmiles
    return MolToSmiles(
        m,
        isomericSmiles=True,
        canonical=True,
    )


@Converter(requires="mol", provides="inchi", vectorize=True)
def _mol2inchi(
    m: Mol
) -> str:
    from rdkit.Chem import MolToInchi
    return MolToInchi(m)


@Converter(requires="mol", provides="inchikey", vectorize=True)
def _mol2inchikey(
    m: Mol
) -> str:
    from rdkit.Chem import MolToInchiKey
    return MolToInchiKey(m)


@Converter(requires="mol", provides="permuted_smiles", vectorize=True)
def _mol2random_smiles(
    m: Mol
) -> str:
    from rdkit.Chem import MolToSmiles
    return MolToSmiles(
        m,
        isomericSmiles=True,
        doRandom=True,
    )


@Converter(requires="nonstandard_inchikey", provides="mnemonic", vectorize=True)
def _inchikey2mnemonic(
    inchikey: str
) -> str:
    import nemony as nm
    return nm.encode(inchikey)


@Converter(requires="inchikey", provides="inchikey14", vectorize=True)
def _inchikey2inchikey14(inchikey: str) -> str | None:
    return inchikey.strip().split("-")[0] or None


@Converter(requires="mol", provides="mwt", vectorize=True)
def _mol2mwt(
    m: Mol
) -> float:
    from rdkit.Chem import Descriptors
    return Descriptors.MolWt(m)


@Converter(requires="mol", provides="exact_mwt", vectorize=True)
def _mol2mwt(
    m: Mol
) -> float:
    from rdkit.Chem import Descriptors
    return Descriptors.ExactMolWt(m)


@Converter(requires="mol", provides="min_charge", vectorize=True)
def _mol2min_charge(
    m: Mol
) -> float:
    from rdkit.Chem import Descriptors
    return Descriptors.MinPartialCharge(m)


@Converter(requires="mol", provides="max_charge", vectorize=True)
def _mol2max_charge(
    m: Mol
) -> float:
    from rdkit.Chem import Descriptors
    return Descriptors.MaxPartialCharge(m)


@Converter(requires="mol", provides="tpsa", vectorize=True)
def _mol2tpsa(
    m: Mol
) -> float:
    from rdkit.Chem import rdMolDescriptors
    return rdMolDescriptors.CalcTPSA(m)


def _lookup_name_smiles(
    name: str,
    cache_dir: str | None = None
) -> str | None:
    import requests
    quoted = quote(name, safe="")
    fns = (
        # _cactus_name2smiles_lookup,  # sometimes inaccurate
        (_pubchem_name2smiles_lookup, quoted),
        (_chembl_name2smiles_lookup, name),  # slower, and often 500s without cache
        (_opsin_name2smiles_lookup, quoted),
    )
    for fn, p in fns:
        try:
            smiles = fn(
                p,
                cache_dir=cache_dir,
            )
        except requests.exceptions.RequestException as e:
            print_err(
                f"[WARNING] {fn.__name__} failed "
                f"for {name}: {e}"
            )
            continue
        if smiles:
            return smiles
    return None


def _name_candidates(
    name: str,
    mode: str = "exact",
) -> list[str]:
    """Generate candidate names in decreasing order of specificity."""

    _validate_name_mode(mode)

    name = name.strip()
    if not name:
        return []

    candidates = [name]

    if mode in ("parent", "relaxed"):
        parent = _strip_counterions(name)
        candidates.append(parent)

    if mode == "relaxed":
        # Remove stereochemical annotations while retaining salts.
        stereo_free = _strip_stereo(name)
        candidates.append(stereo_free)

        # Remove stereo and salt descriptors in both orders.
        candidates.extend((
            _strip_counterions(stereo_free),
            _strip_stereo(parent),
            _strip_counterions(_strip_stereo(parent)),
        ))

    # Deduplicate, preserving lookup order.
    return list(dict.fromkeys(
        candidate for candidate in candidates if candidate
    ))


@Converter(
    requires="name",
    provides="smiles",
    raise_errors=False,
    vectorize=True,
    skip_cache=True,
    cost=20,
)
def _name2smiles(
    name: str,
    mode: str = "exact",
    cache_dir: str | None = None,
    **kwargs,
) -> str | None:

    if not isinstance(name, str):
        return None

    for candidate in _name_candidates(name, mode=mode):
        smiles = _lookup_name_smiles(
            candidate,
            cache_dir=cache_dir,
        )
        if smiles:
            return smiles

    return None


@Converter(requires="inchikey", provides=("pubchem_id", "pubchem_name"), skip_cache=True, cost=10)
def _inchikey2pubchem(
    inchikey: StrOrIterable,
    chunksize: int = 16,
    cache_dir: str | None = None,
) -> list[dict[str, None | int | str]]:
    inchikeys = cast(inchikey, to=list)
    results = [
        {"pubchem_id": None, "pubchem_name": None} 
        for _ in inchikeys
    ]
    # only look up real keys, but keep results aligned with the input
    valid = [(i, key) for i, key in enumerate(inchikeys) if key is not None]
    for chunk in batched(valid, chunksize):
        found = _inchikey2pubchem_name_id(
            ",".join(str(key) for _, key in chunk),
            cache_dir=cache_dir,
        )
        for (i, _), val in zip(chunk, found):
            results[i] = val
    return results


@Converter(requires="pubchem_id", provides="smiles", skip_cache=True, cost=10)
def _pubchem2smiles(
    pubchem_id: StrOrIterable,
    chunksize: int = 16,
    cache_dir: str | None = None,
    **kwargs
) -> list[str | None]:
    ids = [
        _clean_cid(cid)
        for cid in cast(pubchem_id, to=list)
    ]

    results = [None for _ in ids]

    # only look up real keys, but keep results aligned with the input
    valid = [(i, key) for i, key in enumerate(ids) if key is not None]
    for chunk in batched(valid, chunksize):
        found = _pubchem_smiles_lookup(
            ",".join(_clean_cid(key) for _, key in chunk),
            cache_dir=cache_dir,
        )
        for (i, _), val in zip(chunk, found):
            results[i] = val
    return results


@Converter(requires="pubchem_id", provides="chembl_id", skip_cache=True, cost=10)
def _pubchem2chembl(
    pubchem_id: StrOrIterable,
    chunksize: int = 16,
    cache_dir: str | None = None,
    **kwargs
) -> list[str | None]:
    import requests

    ids = [
        _clean_cid(cid)
        for cid in cast(pubchem_id, to=list)
    ]

    results = [None for _ in ids]

    # only look up real keys, but keep results aligned with the input
    valid = [(i, key) for i, key in enumerate(ids) if key is not None]
    for chunk in batched(valid, chunksize):
        query = ",".join(key for _, key in chunk)
        try:
            found = _lookup_chembl_from_pubchem(
                query,
                cache_dir=cache_dir,
            )
        except requests.exceptions.RequestException as e:
            print_err(
                f"[WARN] ChEMBL lookup failed "
                f"for {query}: {e}"
            )
            continue
        for (i, _), val in zip(chunk, found, strict=True):
            results[i] = val
    return results


@Converter(requires="chembl_id", provides="smiles", skip_cache=True, cost=20)
def _chembl2smiles(
    chembl: StrOrIterable,
    chunksize: int = 16,
    cache_dir: str | None = None
) -> list[str | None]:
    ids = cast(chembl, to=list)
    results = [None for _ in ids]
    # only look up real keys, but keep results aligned with the input
    valid = [(i, key) for i, key in enumerate(ids) if key is not None]
    for chunk in batched(valid, chunksize):
        found = _lookup_chembl_smiles(
            ",".join(str(key) for _, key in chunk),
            cache_dir=cache_dir,
        )
        for (i, _), val in zip(chunk, found):
            results[i] = val
    return results


@Converter(requires=("pubchem_id", "pubchem_name"), provides="pubchem_id", skip_cache=True, cost=10)
def _inchikey2pubchem_id(
    d: Iterable[Mapping[str, str]]
) -> list[str | None]:
    return flatten([
        val['pubchem_id'] 
        for val in d
    ])


@Converter(requires=("pubchem_id", "pubchem_name"), provides="pubchem_name", skip_cache=True, cost=10)
def _inchikey2pubchem_name(
    d: Iterable[Mapping[str, str]]
) -> list[str | None]:
    return flatten([
        val['pubchem_name'] 
        for val in d
    ])


@Converter(requires="inchikey", provides="chembl_id", vectorize=True, cost=80)
def _inchikey2chembl_id(
    inchikey: str,
    cache_dir: str | None = None,
) -> str | None:
    if inchikey is None:
        return None
    chembl_ids = [
        val["chembl_id"] 
        for val in _lookup_chembl_id(inchikey, cache_dir=cache_dir)
    ]
    return flatten(chembl_ids) if chembl_ids else None


@Converter(requires="inchikey", provides="cactus_name", vectorize=True, cost=20)
def _inchikey2cactus_name(
    inchikey: StrOrIterable,
    cache_dir: str | None = None,
) -> OptionalStrOrIterable:
    if inchikey is None:
        return None
    return _lookup_cactus_name(inchikey, cache_dir=cache_dir)


@Converter(requires="mol", provides="scaffold", vectorize=True)
def _mol2scaffold(
    m: Mol,
    achiral: bool = False
) -> str:
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
    return MurckoScaffoldSmiles(
        mol=m, 
        includeChirality=not achiral,
    )


@Converter(requires="mol", provides="formula", vectorize=True)
def _mol2formula(
    m: Mol
) -> str:
    from rdkit.Chem import rdMolDescriptors
    return rdMolDescriptors.CalcMolFormula(
        mol=m,
    )


@Converter(requires="smiles", provides="selfies", vectorize=True)
def _mol2selfies(
    smiles: StrOrIterable
) -> str:
    import selfies as sf
    s = sf.encoder(smiles)
    return s if s != -1 else None


def _reachable(start: str, reverse: bool = False) -> tuple[str, ...]:
    """Representations reachable from ``start`` (or, if ``reverse``, that can reach it)."""
    seen = [start]
    for node in seen:  # appending while iterating gives a breadth-first walk
        for _from, to in CONVERTER_REGISTRY:
            if reverse:
                _from, to = to, _from
            if _from == node and to not in seen:
                seen.append(to)
    return tuple(seen[1:])


_TO_FUNCTIONS: tuple[str,...] = tuple(v for v in _reachable("mol") if isinstance(v, str))  # valid output_representation
_FROM_FUNCTIONS: tuple[str,...] = tuple(v for v in _reachable("mol", reverse=True) if isinstance(v, str))  # valid input_representation


def _find_path(source: str, target: str) -> list[tuple[str, str]]:
    """Cheapest chain of registered conversions from ``source`` to ``target``.

    Dijkstra over ``CONVERTER_REGISTRY``, with ``Converter.cost`` as the edge
    weight. Ties are broken by the order edges were first reached, which follows
    registration order. Returns the edges to apply, in order; empty if
    ``source == target``.

    """
    source = source.casefold()
    target = target.casefold()
    dist: dict = {source: 0}
    came_from: dict = {source: None}
    done: set = set()
    tie = count()  # stops the heap comparing str with tuple nodes
    heap = [(0, next(tie), source)]

    while heap:
        d, _, node = heapq.heappop(heap)
        if node in done:
            continue
        if node == target:
            break
        done.add(node)
        for (requires, provides), cost in CONVERTER_COSTS.items():
            if requires != node:
                continue
            new_d = d + cost
            if provides not in dist or new_d < dist[provides]:
                dist[provides] = new_d
                came_from[provides] = node
                heapq.heappush(heap, (new_d, next(tie), provides))

    if target not in dist:
        raise NotImplementedError(
            f"No method to convert {source!r} to {target!r}. "
            f"Reachable from {source!r}: {sorted(map(str, dist))}"
        )

    path = []
    node = target
    while came_from[node] is not None:
        path.append((came_from[node], node))
        node = came_from[node]
    return path[::-1]


def _accepted_kwargs(fn: Callable, kwargs: Mapping) -> dict:
    """Keep only the keyword arguments that ``fn`` can take.

    ``signature`` follows ``__wrapped__`` back through the cache, error and
    vectorize wrappers to the original function. Functions with ``**kwargs``
    accept everything.

    """
    params = signature(fn).parameters
    if any(p.kind is Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _x2x0(
    x: Iterable,
    input_representation: str = "smiles",
    output_representation: str = "smiles",
    **kwargs
):
    for edge in _find_path(input_representation, output_representation):
        fn = CONVERTER_REGISTRY[edge]
        x = fn(x, **_accepted_kwargs(fn, kwargs))
    return x


def _x2mol(
    strings: StrOrIterable,
    input_representation: str = "smiles",
    **kwargs
) -> OptionalMolOrIterable:
    return _x2x0(
        strings,
        input_representation=input_representation,
        output_representation="mol",
        **kwargs,
    )


def _mol2x(
    mols: MolOrIterable,
    output_representation: str = "smiles",
    **kwargs
) -> OptionalStrOrIterable:
    return _x2x0(
        mols,
        input_representation="mol",
        output_representation=output_representation,
        **kwargs,
    )


def convert_string_representation(
    strings: StrOrIterable,
    input_representation: str = "smiles", 
    output_representation: StrOrIterable = "smiles", 
    skip_desalt: bool = False,
    return_all_fragments: bool = False,
    keep_H: bool = False,
    protonate: bool = False,
    protonation_pH: float = DEFAULT_PH,
    **kwargs
) -> OptionalStrOrIterable | dict[str, OptionalStrOrIterable]:
    
    r"""Convert between string representations of chemical structures.

    Every input representation is parsed to a ``Mol`` and cleaned with
    :func:`schemist.cleaning.clean_mol` (desalting, explicit-hydrogen removal,
    optional protonation) before conversion, so all outputs describe the same
    cleaned structure.

    Parameters
    ==========
    strings : str or Iterable[str]
        Input structures.
    input_representation : str, optional
        One of the keys of ``_FROM_FUNCTIONS``. Default: ``"smiles"``.
    output_representation : str or Iterable[str], optional
        One or more keys of ``_TO_FUNCTIONS``. Default: ``"smiles"``.
    skip_desalt, keep_H, protonate, protonation_pH
        Passed to :func:`schemist.cleaning.clean_mol`.
    return_all_fragments : bool, optional
        Also return the removed fragments as dot-separated SMILES under the key
        ``"smiles_salt"``. Forces dictionary output. Default: ``False``.
    **kwargs
        Passed to the applicable input and output converters.
        For name inputs, ``mode`` controls name resolution:
        ``exact`` uses the original name, ``parent`` permits
        counterion removal, and ``relaxed`` additionally permits
        removal of stereochemical descriptors. Relaxed matching
        may change chemical identity.

    Returns
    =======
    Iterable or dict
        Converted strings, or a dict of them keyed by output representation.

    Examples
    ========
    >>> list(convert_string_representation(["CN.Cl", "C/C=C\\C"], output_representation="inchikey"))
    ['BAVYZALUXZFZLV-UHFFFAOYSA-N', 'IAQRGUVFOMOMEM-ARJAWSKDSA-N']
    >>> convert_string_representation("CN.Cl", skip_desalt=True)
    'CN.Cl'
    >>> convert_string_representation("CN.Cl", output_representation="smiles", return_all_fragments=True)
    {'smiles': 'CN', 'smiles_salt': 'Cl'}
    >>> out = convert_string_representation(
    ...     ["CN.Cl", "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"],
    ...     input_representation="inchi",
    ...     output_representation="smiles",
    ...     return_all_fragments=True,
    ... )
    >>> {k: list(v) for k, v in out.items()}
    {'smiles': [None, 'CCO'], 'smiles_salt': [None, None]}

    """
    if input_representation.casefold() == "name":
        _validate_name_mode(kwargs.get("mode", "exact"))
    mols = cast(_x2mol(cast(strings, to=list), input_representation, **kwargs), to=list)
    groups = [
        clean_mol(
            mol,
            skip_desalt=skip_desalt,
            keep_H=keep_H,
            protonate=protonate,
            protonation_pH=protonation_pH,
        )
        for mol in mols
    ]
    mols = [None if g is None else g.parent for g in groups]

    if return_all_fragments and isinstance(output_representation, str):
        output_representation = [output_representation]

    if not isinstance(output_representation, str) and isinstance(output_representation, Iterable):
        outstrings = {
            rep_name: _mol2x(mols, rep_name, **kwargs) 
            for rep_name in output_representation
        }
        if return_all_fragments:
            salts = [None if g is None else g.other_smiles for g in groups]
            # match vectorize: a single input gives scalar outputs
            outstrings["smiles_salt"] = salts[0] if len(salts) == 1 else salts
    elif isinstance(output_representation, str):
        outstrings = _mol2x(mols, output_representation, **kwargs) 
    else:
        raise TypeError(f"Specified output representation must be a string or iterable")

    return outstrings


def _convert_input_to_smiles(f: Callable) -> Callable:

    @wraps(f)
    def _f(
        strings: StrOrIterable,
        *args,
        input_representation: str = "smiles",
        **kwargs
    ) -> OptionalStrOrIterable:
        
        smiles = convert_string_representation(
            cast(strings, to=list), 
            input_representation=input_representation,
            output_representation="smiles", 
        )
        return f(strings=smiles, *args, **kwargs)

    return _f
