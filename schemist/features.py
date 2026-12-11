"""Tools for generating chemical features."""

from typing import TYPE_CHECKING, Any
from collections.abc import Callable, Iterable, Mapping
from functools import cache, lru_cache, wraps
from statistics import fmean, pstdev

from carabiner.cast import cast
from carabiner.decorators import return_none_on_error, vectorize

import numpy as np
from numpy.typing import NDArray
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

if TYPE_CHECKING:
    from pandas import DataFrame
    from rdkit.Chem import Mol
    try:
        from rdkit.Chem.AllChem import FingeprintGenerator64 as FingerprintGenerator64
    except ImportError: # typo in some rdkit versions
        from rdkit.Chem.rdFingerprintGenerator import FingerprintGenerator64
else:
    DataFrame, FingerprintGenerator64, Mol = Any, Any, Any

from .cleaning import clean_smiles
from .conformers import embed_mol_conformers
from .converting import _x2mol, _mol2x, _smiles2mol, _convert_input_to_smiles
from .typing import StrOrIterable


def _feature_matrix(f: Callable[[...], DataFrame]) -> Callable[[...], DataFrame | tuple[NDArray, ...]]:

    @wraps(f)
    def _f(
        prefix: str | None = None,
        *args, 
        **kwargs
    ) -> DataFrame | tuple[NDArray, ...]:
        import pandas as pd
        feature_matrix = f(*args, **kwargs)

        if prefix is not None and isinstance(feature_matrix, pd.DataFrame):
            new_cols = {col: f"{prefix}_{col}" 
                        for col in feature_matrix.columns 
                        if not col.startswith('_meta')}
            feature_matrix = feature_matrix.rename(columns=new_cols)

        return feature_matrix

    return _f


def _get_descriptastorus_features(
    smiles: Iterable[str],
    generator: str = "RDKit2DHistogramNormalized",
) -> tuple[NDArray, list[str]]:
    from descriptastorus.descriptors import MakeGenerator

    generator = MakeGenerator((generator,))
    columns = [col for col, _ in generator.GetColumns()]

    smiles = cast(clean_smiles(smiles), to=list)
    mols = cast(_smiles2mol(smiles), to=list)

    valid_indices = [
        i
        for i, mol in enumerate(mols)
        if mol is not None
    ]

    # First column is the validity indicator.
    features = np.full(
        (len(smiles), len(columns)),
        np.nan,
        dtype=float,
    )
    features[:, 0] = 0.

    if valid_indices:
        results = generator.processMols(
            [mols[i] for i in valid_indices],
            [smiles[i] for i in valid_indices],
        )

        features[valid_indices] = np.asarray(
            results,
            dtype=float,
        )

    return features, columns


@_feature_matrix
@_convert_input_to_smiles
def calculate_2d_features(
    strings: StrOrIterable, 
    normalized: bool = True, 
    histogram_normalized: bool = True,
    return_dataframe: bool = False,
    *args, **kwargs
) -> DataFrame | tuple[NDArray, NDArray]:

    """Calculate 2d features from string representation.

    Parameters
    ----------
    strings : str
        Input string representation(s).
    input_representation : str
        Representation type
    normalized : bool, optional
        Whether to return normalized features. Default: `True`.
    histogram_normalized : bool, optional
        Whether to return histogram normalized features (faster). Default: `True`.
    return_dataframe : bool, optional
        Whether to retrun a Pandas DataFrame instead of a numpy Array. Default: `False`.

    Returns
    -------
    DataFrame, Tuple of numpy Arrays
        If `return_dataframe = True`, a DataFrame with named feature columns, and 
        the final column called `"meta_feature_valid"` being the validity indicator.
        Otherwise returns a tuple of Arrays with the first being the matrix of 
        features and the second being the vector of validity indicators.

    Examples
    --------
    >>> features, validity = calculate_2d_features(strings='CCC')
    >>> features[:,:3]
    array([[4.22879602e-01, 1.30009101e-04, 2.00014001e-05]])
    >>> validity
    array([1.])
    >>> features, validity = calculate_2d_features(strings=['CCC', 'CCCO'])
    >>> features[:,:3]
    array([[4.22879602e-01, 1.30009101e-04, 2.00014001e-05],
           [7.38891722e-01, 6.00042003e-04, 5.00035002e-05]])
    >>> validity
    array([1., 1.])
    >>> calculate_2d_features(strings=['CCC', 'CCCO'], return_dataframe=True).meta_feature_valid
    CCC     True
    CCCO    True
    Name: meta_feature_valid, dtype: bool
    >>> ## Unusal valence
    >>> s = "O=S(=O)(OCC1OC(OC2(COS(=O)(=O)O[AlH3](O)O)OC(COS(=O)(=O)O[AlH3](O)O)C(OS(=O)(=O)O[AlH3](O)O)C2OS(=O)(=O)O[AlH3](O)O)C(OS(=O)(=O)O[AlH3](O)O)C(OS(=O)(=O)O[AlH3](O)O)C1OS(=O)(=O)O[AlH3](O)O)O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O"
    >>> calculate_2d_features(strings=s)[0].shape
    (1, 200)
    >>> s = 'CCc1c(C(=O)N2CC(c3nnc4c3CCC4)C2)nc(C)c1C(=O)OC'
    >>> calculate_2d_features(strings=s)[1]
    array([1.])

    """  
    import pandas as pd

    if normalized:
        if histogram_normalized:
            generator_name = "RDKit2DHistogramNormalized"
        else:
            generator_name = "RDKit2DNormalized"
    else:
        generator_name = "RDKit2D"
    
    strings = cast(strings, to=list)
    feature_matrix, columns = _get_descriptastorus_features(
        strings,
        generator=generator_name,
    )

    if return_dataframe:
        feature_matrix = pd.DataFrame(
            feature_matrix, 
            index=strings,
            columns=columns,
        )

        feature_matrix = (
            feature_matrix
            .rename(columns={f"{generator_name}_calculated": "meta_feature_valid0"})
            .assign(
                meta_feature_type=generator_name, 
                meta_feature_valid=lambda x: (x['meta_feature_valid0'] == 1.),
            )
            .drop(columns=['meta_feature_valid0'])
        )
        return feature_matrix
    else:
        return feature_matrix[:,1:], feature_matrix[:,0]


@cache
def _rdkit3d_descriptor_keys() -> tuple[str, ...]:
    """Stable ordered key list for RDKit 3D descriptors.

    We derive it from a simple reference mol once, then reuse.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Descriptors3D import CalcMolDescriptors3D

    m = Chem.MolFromSmiles("CCC")
    m = Chem.AddHs(m)
    params = AllChem.ETKDGv4()
    params.randomSeed = 0
    status = AllChem.EmbedMolecule(m, params)
    if status != 0:
        raise RuntimeError("Failed to embed reference mol for RDKit3D key discovery.")
    d: Mapping[str, float] = CalcMolDescriptors3D(m)  # dict[str, float]
    # Sort to ensure deterministic column order
    return tuple(sorted(d))


SMILES_TO_3D_CACHE_SIZE: int = 49_152  # ~1 kB per entry, so ~50 MB when full


def _resolve_n_conformers(
    mol: Mol,
    n_conformers: int | str,
    max_conformers: int,
    min_conformers: int = 3,
) -> int:
    """Number of conformers to embed.

    With `n_conformers="auto"`, uses ``clip(1 + n_rotatable_bonds, 3, max_conformers)``.
    An integer `n_conformers` is used as-is.

    Examples
    --------
    >>> from rdkit import Chem
    >>> _resolve_n_conformers(Chem.MolFromSmiles("c1ccccc1"), "auto", 10)
    3
    >>> _resolve_n_conformers(Chem.MolFromSmiles("CCCCCC"), "auto", 10)
    4
    >>> _resolve_n_conformers(Chem.MolFromSmiles("CCCCCCCCCCCCCCCC"), "auto", 10)
    10
    >>> _resolve_n_conformers(Chem.MolFromSmiles("CCCCCCCCCCCCCCCC"), "auto", 2)
    2
    >>> _resolve_n_conformers(Chem.MolFromSmiles("CCCCCC"), 7, 10)
    7
    >>> _resolve_n_conformers(Chem.MolFromSmiles("CCCCCC"), "many", 10)
    Traceback (most recent call last):
        ...
    ValueError: n_conformers must be a positive int or "auto", got 'many'.

    """
    if isinstance(n_conformers, str) and n_conformers == "auto":
        from rdkit.Chem.rdMolDescriptors import CalcNumRotatableBonds
        n = 1 + CalcNumRotatableBonds(mol)
        return int(min(max(n, min_conformers), max_conformers))
    if isinstance(n_conformers, int) and not isinstance(n_conformers, bool) and n_conformers > 0:
        return n_conformers
    raise ValueError(
        f'n_conformers must be a positive int or "auto", got {n_conformers!r}.'
    )


@lru_cache(maxsize=SMILES_TO_3D_CACHE_SIZE)
def _smiles_to_3d(
    smiles: str,
    n_conformers: int | str,
    max_conformers: int,
    prune_rms_thresh: float,
    minimize: bool,
    with_std: bool,
    n_threads: int,
    seed: int,
) -> tuple[float, ...]:
    """Cached core of `smiles_to_3d`; returns a flat, immutable tuple.

    Layout: means for each key, then (if `with_std`) stds for each key,
    then validity as 0./1.

    """
    from rdkit.Chem.rdchem import AtomValenceException
    from rdkit.Chem.Descriptors3D import CalcMolDescriptors3D

    keys = _rdkit3d_descriptor_keys()
    n_out = len(keys) * (2 if with_std else 1)
    invalid = (0., ) * n_out + (0., )

    mol = _smiles2mol(clean_smiles(smiles))
    if mol is None:
        return invalid
    n = _resolve_n_conformers(mol, n_conformers, max_conformers)

    try:
        mol, cids = embed_mol_conformers(
            mol,
            n_conformers=n,
            seed=seed,
            etkdg_version=4,
            prune_rms_thresh=prune_rms_thresh,
            minimize=minimize,
            max_iters=200,  # RDKit's default
            n_threads=n_threads,
        )
        descs = [CalcMolDescriptors3D(mol, confId=i) for i in cids]
    except (ValueError, RuntimeError, AtomValenceException):
        # RuntimeError: no conformers, or MMFF94 cannot minimize them.
        return invalid

    values = [[float(d.get(key, 0.)) for d in descs] for key in keys]
    out = [fmean(v) for v in values]
    if with_std:
        out += [pstdev(v) for v in values]  # 0. for a single conformer
    return tuple(out) + (1., )


def smiles_to_3d(
    smiles: str,
    n_conformers: int | str = "auto",
    max_conformers: int = 10,
    prune_rms_thresh: float = 0.5,
    minimize: bool = False,
    with_std: bool | None = None,
    n_threads: int = 1,
    seed: int = 42,
    **kwargs
) -> dict[str, float | bool]:
    """Conformer-averaged RDKit 3D descriptors for one SMILES string.

    Embeds conformers with ETKDGv4 (via `schemist.conformers.embed_mol_conformers`),
    optionally MMFF-minimizes them, computes
    `CalcMolDescriptors3D` per conformer, and returns the unweighted mean
    (and population std) over conformers.

    Parameters
    ----------
    smiles : str
        Input SMILES. Cleaned (and desalted) with `clean_smiles`.
    n_conformers : int or "auto", optional
        Conformers to embed. `"auto"` uses
        ``clip(1 + n_rotatable_bonds, 3, max_conformers)``. An int overrides
        `"auto"` and `max_conformers`. Default: `"auto"`.
    max_conformers : int, optional
        Cap on conformers for `"auto"`. Default: 10.
    prune_rms_thresh : float, optional
        Heavy-atom RMSD (Å) below which embedded conformers are pruned as
        duplicates. Aggregation is over survivors. Set <0 to disable.
        Default: 0.5.
    minimize : bool, optional
        MMFF-minimize conformers before computing descriptors. Molecules
        MMFF94 has no parameters for are then invalid. Default: `False`.
    with_std : bool, optional
        Also return `{descriptor}_std` columns. These are always present when
        `True`, and 0 when only one conformer survives. Default: `True`
        unless `n_conformers == 1`.
    n_threads : int, optional
        Threads for embedding and minimization; 0 uses all cores. Results
        do not depend on this. Default: 1.
    seed : int, optional
        Embedding random seed. Default: 42.

    Returns
    -------
    dict
        Descriptor means (and stds), plus `"meta_feature_valid"`. On
        embedding failure all descriptors are 0 and validity is `False`.

    Examples
    --------
    >>> d = smiles_to_3d("CCCO")
    >>> d["meta_feature_valid"]
    True
    >>> len(d)
    23
    >>> len(smiles_to_3d("CCCO", n_conformers=1))
    12
    >>> len(smiles_to_3d("CCCO", n_conformers=1, with_std=True))
    23
    >>> smiles_to_3d("CCCO", n_conformers=1, with_std=True)["PMI1_std"]
    0.0
    >>> bad = smiles_to_3d("not a smiles")
    >>> bad["meta_feature_valid"], len(bad), bad["PMI1"]
    (False, 23, 0.0)

    Without MMFF94 parameters, a molecule cannot be minimized, so it is
    invalid rather than silently left unminimized:

    >>> smiles_to_3d("C[Si](C)(C)O[B](O)O")["meta_feature_valid"]
    True
    >>> smiles_to_3d("C[Si](C)(C)O[B](O)O", minimize=True)["meta_feature_valid"]
    False
    >>> smiles_to_3d("CCCO", n_threads=1) == smiles_to_3d("CCCO", n_threads=0)
    True
    >>> _smiles_to_3d.cache_info().maxsize == SMILES_TO_3D_CACHE_SIZE
    True

    """
    if with_std is None:
        with_std = not (isinstance(n_conformers, int) and n_conformers == 1)
    with_std = bool(with_std)
    keys = _rdkit3d_descriptor_keys()
    values = _smiles_to_3d(
        smiles,
        n_conformers=n_conformers,
        max_conformers=int(max_conformers),
        prune_rms_thresh=float(prune_rms_thresh),
        minimize=bool(minimize),
        with_std=with_std,
        n_threads=int(n_threads),
        seed=int(seed),
    )
    all_keys = keys + (tuple(f"{key}_std" for key in keys) if with_std else ())
    result = dict(zip(all_keys, values[:-1]))
    result["meta_feature_valid"] = bool(values[-1])
    return result


@_feature_matrix
@_convert_input_to_smiles
def calculate_3d_features(
    strings: StrOrIterable,
    seed: int = 42,
    return_dataframe: bool = False,
    *args, **kwargs
) -> DataFrame | tuple[NDArray, NDArray]:

    """Calculate 3d features from string representation.

    Parameters
    ----------
    strings : str
        Input string representation(s).
    input_representation : str
        Representation type
    seed : int
        Seed for reproducible randomness
    **kwargs
        Passed to `smiles_to_3d`: `n_conformers` (default `"auto"`),
        `max_conformers`, `prune_rms_thresh`, `minimize`, `with_std`,
        `n_threads`.
    return_dataframe : bool, optional
        Whether to retrun a Pandas DataFrame instead of a numpy Array. Default: `False`.

    Returns
    -------
    DataFrame, Tuple of numpy Arrays
        If `return_dataframe = True`, a DataFrame with named feature columns, and 
        the final column called `"meta_feature_valid"` being the validity indicator.
        Otherwise returns a tuple of Arrays with the first being the matrix of 
        features and the second being the vector of validity indicators.

    Examples
    --------
    >>> features, validity = calculate_3d_features(strings='CCC')
    >>> features.shape
    (1, 22)
    >>> sum(validity)
    1
    >>> features, validity = calculate_3d_features(strings=['CCC', 'CCCO'])
    >>> features.shape
    (2, 22)
    >>> sum(validity)
    2
    >>> calculate_3d_features(strings=['CCC', 'CCCO'], n_conformers=1)[0].shape
    (2, 11)
    >>> a = calculate_3d_features(strings='CCCCCCO', seed=1)[0]
    >>> b = calculate_3d_features(strings='CCCCCCO', seed=2)[0]
    >>> bool((a == b).all())
    False
    >>> calculate_3d_features(strings=['CCC', 'CCCO'], return_dataframe=True).meta_feature_valid
    CCC     True
    CCCO    True
    Name: meta_feature_valid, dtype: bool
    >>> ## Unusal valence
    >>> s = "O=S(=O)(OCC1OC(OC2(COS(=O)(=O)O[AlH3](O)O)OC(COS(=O)(=O)O[AlH3](O)O)C(OS(=O)(=O)O[AlH3](O)O)C2OS(=O)(=O)O[AlH3](O)O)C(OS(=O)(=O)O[AlH3](O)O)C(OS(=O)(=O)O[AlH3](O)O)C1OS(=O)(=O)O[AlH3](O)O)O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O.O[AlH3](O)O"
    >>> features, validity = calculate_3d_features(strings=s)
    >>> features.shape
    (1, 22)
    >>> bool(validity[0])
    False
    >>> s = 'CCc1c(C(=O)N2CC(c3nnc4c3CCC4)C2)nc(C)c1C(=O)OC'
    >>> sum(calculate_3d_features(strings=s)[1])
    1

    """ 
    
    import pandas as pd
    
    strings = cast(strings, to=list)
    descriptors = [
        smiles_to_3d(s, seed=seed, **kwargs)
        for s in strings
    ]
            
    feature_matrix = pd.DataFrame(descriptors).fillna(0.)
    if return_dataframe:
        feature_matrix.index = strings
        feature_matrix = (
            feature_matrix
            .assign(meta_feature_type="RDKit3D")
        )
        return feature_matrix
    else:
        feature_matrix = pd.concat([
            feature_matrix[["meta_feature_valid"]],
            feature_matrix[[col for col in feature_matrix if col != "meta_feature_valid"]],
        ], axis=1).values
        return feature_matrix[:,1:], feature_matrix[:,0]


def _fast_fingerprint(
    generator: FingerprintGenerator64, 
    mol: Mol,
    to_np: bool = True
) -> str | NDArray:

    try:
        fp_string = generator.GetFingerprint(mol).ToBitString()
    except:
        return None
    else:
        if to_np:
            return np.frombuffer(fp_string.encode(), 'u1') - ord('0')
        else:
            return fp_string
    

@_feature_matrix
@_convert_input_to_smiles
def calculate_fingerprints(
    strings: StrOrIterable, 
    radius: int = 2,
    *args,
    achiral: bool = False, 
    on_bits: bool = True,
    fp_type: str = "morgan",
    return_dataframe: bool = False,
    **kwargs
) -> DataFrame | tuple[NDArray, ...]:
    
    """Calculate the binary fingerprint of string representation(s).

    Only Morgan fingerprints are allowed.

    Parameters
    ----------
    strings : str
        Input string representation(s).
    input_representation : str
        Representation type
    fp_type : str, opional
        Which fingerprint type to calculate. Default: `'morgan'`.
    radius : int, optional
        Atom radius for fingerprints. Default: `2`.
    achiral : bool, optional
        Whether to take chirality into account. Default: `False`.
    on_bits : bool, optional
        Whether to return the non-zero indices instead of the full binary vector. Default: `True`.
    return_dataframe : bool, optional
        Whether to retrun a Pandas DataFrame instead of a numpy Array. Default: `False`.

    Returns
    -------
    DataFrame, Tuple of numpy Arrays
        If `return_dataframe = True`, a DataFrame with named feature columns, and 
        the final column called `"meta_feature_valid"` being the validity indicator.
        Otherwise returns a tuple of Arrays with the first being the matrix of 
        features and the second being the vector of validity indicators.

    Raises
    ------
    NotImplementedError
        If `fp_type` is not `'morgan'`.
    
    Examples
    --------
    >>> bits, validity = calculate_fingerprints(strings='CCC')
    >>> bits.tolist()
    [['80;294;1057;1344']]
    >>> sum(validity)  # doctest: +NORMALIZE_WHITESPACE
    1 
    >>> bits, validity = calculate_fingerprints(strings=['CCC', 'CCCO'])
    >>> bits.tolist()
    [['80;294;1057;1344'], ['80;222;294;473;794;807;1057;1277']]
    >>> sum(validity)  # doctest: +NORMALIZE_WHITESPACE
    2
    >>> np.sum(calculate_fingerprints(strings=['CCC', 'CCCO'], on_bits=False)[0], axis=-1).tolist()
    [4, 8]
    >>> calculate_fingerprints(strings=['CCC', 'CCCO'], return_dataframe=True).meta_feature_valid
    CCC     True
    CCCO    True
    Name: meta_feature_valid, dtype: bool

    """
    import pandas as pd
    from rdkit.Chem.AllChem import GetMorganGenerator

    if fp_type.casefold() == 'morgan':
        generator_class = GetMorganGenerator
    else:
        raise NotImplementedError(f"Fingerprint type {fp_type} not supported!")
    
    fp_generator = generator_class(
        radius=radius, 
        includeChirality=not achiral,
    )
    try:
        fp_size = fp_generator.GetOptions().fpSize
    except AttributeError:  # 'FingerprintGenerator64' object has no attribute 'GetOptions' in older rdkit versions (e.g.2022.9.5)
        test_smiles = "CCCC"
        fp_size = _fast_fingerprint(
            fp_generator, 
            _smiles2mol(test_smiles), 
            to_np=True,
        ).size
    strings = cast(strings, to=list)
    mols = (_smiles2mol(s) for s in strings)
    fp_strings = [
        _fast_fingerprint(
            fp_generator,
            mol,
            to_np=on_bits,
        )
        if mol is not None
        else None
        for mol in mols
    ]

    validity = [
        fp is not None
        for fp in fp_strings
    ]

    if on_bits:
        feature_matrix = np.asarray(
            [
                [
                    ";".join(
                        map(str, np.flatnonzero(fp))
                    )
                    if fp is not None
                    else ""
                ]
                for fp in fp_strings
            ],
            dtype=str,
        ).reshape(-1, 1)

    else:
        feature_matrix = np.zeros(
            (len(fp_strings), fp_size),
            dtype=np.uint8,
        )

        for i, fp in enumerate(fp_strings):
            if fp is not None:
                feature_matrix[i] = [
                    int(digit)
                    for digit in fp
                ]

    if return_dataframe:
        if feature_matrix.ndim == 1:  # on_bits only
            feature_matrix = pd.DataFrame(
                feature_matrix, 
                columns=['fp_bits'],
                index=strings,
            )
        else:
            feature_matrix = pd.DataFrame(
                feature_matrix,
                columns=[f"fp_{i}" for i, _ in enumerate(feature_matrix.T)],
                index=strings,
            )
        return feature_matrix.assign(
            meta_feature_type=fp_type.casefold(), 
            meta_feature_valid=validity,
        )
    else:
        return feature_matrix, validity


_FEATURE_CALCULATORS = {
    "2d": calculate_2d_features, 
    "3d": calculate_3d_features, 
    "fp": calculate_fingerprints,
}

def calculate_feature(
    feature_type: str | Iterable[str] | None = "all",
    *args, 
    return_dataframe: bool = False,
    **kwargs
) -> DataFrame | tuple[NDArray, ...]:
    
    """Calculate the binary fingerprint or descriptor vector of string representation(s).
    
    Examples
    ========
    >>> calculate_feature("2d", strings=['CCC', 'CCO'])[0].shape
    (2, 200)
    >>> calculate_feature("3d", strings=['CCC', 'CCO'])[0].shape
    (2, 22)
    >>> calculate_feature("fp", on_bits=False, strings=['CCC', 'CCO'])[0].shape
    (2, 2048)
    >>> calculate_feature("all", on_bits=False, strings=['CCC', 'CCO'])[0].shape
    (2, 2270)

    """
    if feature_type == "all":
        feature_type = list(_FEATURE_CALCULATORS)
    feature_type = cast(feature_type, to=list)
    featurizers = {
        _type: _FEATURE_CALCULATORS[_type] 
        for _type in feature_type
    }
    dfs = {
        _type: fn(
            *args, 
            return_dataframe=return_dataframe, 
            **kwargs,
        ) for _type, fn in featurizers.items()
    }
    if return_dataframe:
        import pandas as pd
        return pd.concat([
            _df.drop(columns=["meta_feature_valid", "meta_feature_type"])
            for _df in dfs.values()
        ] + [
            _df[["meta_feature_valid"]].rename(columns={"meta_feature_valid": f"meta_feature_valid_{_type}"})
            for _type, _df in dfs.items()
        ], axis=1)
    else:
        return np.concatenate([
            _df[0] for _df in dfs.values()
        ], axis=1), np.stack([
            _df[1] for _df in dfs.values()
        ], axis=0).astype(int)
