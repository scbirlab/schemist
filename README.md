# ⬢⬢⬢ schemist

[![Python tests](https://github.com/scbirlab/schemist/actions/workflows/python-test.yml/badge.svg)](https://github.com/scbirlab/schemist/actions/workflows/python-test.yml)
[![CLI tests](https://github.com/scbirlab/schemist/actions/workflows/cli-test.yml/badge.svg)](https://github.com/scbirlab/schemist/actions/workflows/cli-test.yml)
[![PyPI](https://img.shields.io/pypi/v/schemist)](https://pypi.org/project/schemist/)
[![Python versions](https://img.shields.io/pypi/pyversions/schemist)](https://pypi.org/project/schemist/)
[![Documentation](https://readthedocs.org/projects/schemist/badge/?version=latest)](https://schemist.readthedocs.io/)
[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-md-dark.svg)](https://huggingface.co/spaces/scbirlab/chem-converter)

**schemist** is a Python toolkit for working with tables of chemical structures.

Built around RDKit and pandas, it provides composable command-line utilities and a Python API for cleaning, converting, featurizing, and organizing chemical datasets.

Schemist brings together the routine operations needed to turn disparate chemical data into consistent, annotated, analysis-ready datasets:

- **Clean** and standardize molecular structures, including salt removal and optional protonation.
- **Convert** between molecular representations, chemical names, and database identifiers.
- **Featurize** molecules using 2D descriptors, conformer-averaged 3D descriptors, and fingerprints.
- **Split** datasets into random or scaffold-disjoint partitions for machine learning.
- **Collate** and deduplicate chemical libraries while retaining references to source records.
- **Generate** peptides and apply predefined chemical reactions.

Schemist is designed to work with chemical datasets rather than individual molecules alone. Most command-line operations support streaming tabular data, allowing them to be composed into larger workflows without writing custom Python scripts.

## Contents

- [Quick start](#quick-start)
- [Installation](#installation)
- [Command-line interface](#command-line-interface)
  - [Cleaning](#cleaning)
  - [Conversion](#conversion)
  - [Chemical names and database identifiers](#chemical-names-and-database-identifiers)
  - [Molecular features](#molecular-features)
  - [Dataset splitting](#dataset-splitting)
  - [Library collation and deduplication](#library-collation-and-deduplication)
  - [Peptides and reactions](#peptides-and-reactions)
- [Python API](#python-api)
- [Data handling](#data-handling)
- [Development and testing](#development-and-testing)
- [Documentation](#documentation)
- [License](#license)

## Quick start

Install the package:

```bash
pip install schemist
```

Suppose `compounds.csv` contains a column named `smiles`:

```csv
compound_id,smiles
1,CCO
2,CC(=O)O
3,c1ccccc1
4,CC(=O)Oc1ccccc1C(=O)O
```

Standardize the structures, generate molecular identifiers, calculate molecular descriptors, and assign scaffold-based train/test splits:

```bash
schemist clean compounds.csv -f CSV \
  | schemist convert -f CSV --to inchikey formula \
  | schemist featurize -f CSV --feature 2d \
  | schemist split -f CSV --type scaffold --train 0.8 --test 0.2 \
  > processed.csv
```

The resulting table contains the original compound information, standardized structures, molecular identifiers, molecular descriptors, and dataset assignments.

Starting with chemical names instead of structures?

```csv
compound_id,name
1,aspirin
2,rifampicin
3,kanamycin sulfate
4,isoniazid
```

Retrieve structures and calculate physicochemical properties:

```bash
schemist convert compounds.csv \
  --column name \
  --representation name \
  --to smiles inchikey formula mwt clogp tpsa \
  --cache-dir .cache/schemist \
  -o annotated.csv
```

Commands can be chained through standard Unix pipes, incorporated into workflow managers such as Nextflow, or used independently.

## Installation

### From PyPI

```bash
pip install schemist
```

Schemist requires Python 3.11 or newer.

### Optional dependencies

To enable pH-dependent molecular protonation using Dimorphite-DL:

```bash
pip install "schemist[protonate]"
```

### From source

```bash
git clone https://github.com/scbirlab/schemist.git
cd schemist
pip install .
```

### Development installation

```bash
pip install -e ".[dev]"
```

Schemist targets modern RDKit releases.

## Command-line interface

```bash
schemist --help
schemist <command> --help
```

| Command | Description |
|---|---|
| `clean` | Sanitize, standardize, and canonicalize chemical structures |
| `convert` | Convert molecular representations, retrieve structures, and calculate molecular properties |
| `featurize` | Generate 2D descriptors, 3D descriptors, or fingerprints |
| `split` | Create random or scaffold-disjoint dataset splits |
| `collate` | Merge heterogeneous chemical libraries using a catalog |
| `dedup` | Identify and collapse duplicate structures |
| `enumerate` | Enumerate or sample peptide sequences |
| `react` | Apply predefined chemical reactions |

Common command-line options include:

| Option | Description |
|---|---|
| `--column`, `-c` | Name of the input structure column; defaults to `smiles` for most commands |
| `--representation`, `-r` | Molecular representation of the input column |
| `--output`, `-o` | Output file; defaults to standard output |
| `--format`, `-f` | Explicitly specify the table format |
| `--prefix`, `-p` | Prefix generated column names, where supported |

### Cleaning

Canonicalize and desalt SMILES:

```bash
schemist clean compounds.csv -o cleaned.csv
```

By default, structures are sanitized, their parent fragments are selected, explicit hydrogens are removed, and canonical isomeric SMILES are generated.

Charges are not automatically neutralized.

Preserve salts, solvents, and other disconnected fragments:

```bash
schemist clean compounds.csv \
  --skip-desalt \
  -o cleaned.csv
```

Retain removed fragments in a separate column:

```bash
schemist clean compounds.csv \
  --salt-column \
  -o cleaned.csv
```

For example:

| Input SMILES | Cleaned SMILES | Removed fragments |
|---|---|---|
| `CN.Cl` | `CN` | `Cl` |
| `CC(=O)[O-].[Na+]` | `CC(=O)[O-]` | `[Na+]` |
| `CCO` | `CCO` | |

#### Protonation

Set the predicted dominant protonation state at a specified pH:

```bash
schemist clean compounds.csv \
  --protonate \
  --pH 7.4 \
  -o protonated.csv
```

Protonation requires the optional `schemist[protonate]` dependency.

The same cleaning options are available when converting between molecular representations.

| Option | Default | Description |
|---|---|---|
| `--skip-desalt` | Off | Retain all molecular fragments |
| `--salt-column` | Off | Record removed fragments in a separate column |
| `--keep-H` | Off | Retain explicit hydrogens |
| `--protonate` | Off | Predict the dominant protonation state |
| `--pH` | `7.4` | pH used for protonation |

### Conversion

Convert SMILES to alternative molecular representations:

```bash
schemist convert compounds.csv \
  --to smiles inchikey scaffold selfies \
  -o converted.csv
```

Calculate selected physicochemical properties:

```bash
schemist convert compounds.csv \
  --to formula mwt clogp tpsa min_charge max_charge \
  -o properties.csv
```

Multiple representations and properties can be generated in a single operation.

#### Supported representations

| Representation | Identifier | Input | Output |
|---|---|:---:|:---:|
| Canonical isomeric SMILES | `smiles` | ✓ | ✓ |
| Randomized SMILES | `permuted_smiles` | | ✓ |
| SELFIES | `selfies` | ✓ | ✓ |
| InChI | `inchi` | ✓ | ✓ |
| Standard InChIKey | `inchikey` | | ✓ |
| Nonstandard InChIKey | `nonstandard_inchikey` | | ✓ |
| InChIKey connectivity block | `inchikey14` | | ✓ |
| Bemis–Murcko scaffold | `scaffold` | | ✓ |
| Molecular hash | `hash` | | ✓ |
| Mnemonic identifier | `mnemonic` | | ✓ |
| Generated compound identifier | `id` | | ✓ |
| Chemical name | `name` | ✓ | |
| PubChem compound identifier | `pubchem_id` | ✓ | ✓ |
| PubChem compound name | `pubchem_name` | | ✓ |
| ChEMBL compound identifier | `chembl` | ✓ | ✓ |
| NCI/Cactus chemical name | `cactus_name` | | ✓ |
| Amino-acid sequence | `aa_seq` | ✓ | |
| HELM peptide notation | `helm` | ✓ | |
| Mini-HELM peptide notation | `minihelm` | ✓ | |

#### Molecular properties

| Property | Identifier |
|---|---|
| Molecular formula | `formula` |
| Exact molecular weight | `mwt` |
| Calculated octanol–water partition coefficient | `clogp` |
| Topological polar surface area | `tpsa` |
| Minimum partial charge | `min_charge` |
| Maximum partial charge | `max_charge` |

#### Molecular identifiers

Generate structure-derived identifiers for a compound collection:

```bash
schemist convert compounds.csv \
  --to id hash mnemonic inchikey inchikey14 \
  -o identified.csv
```

Converter-specific options can be supplied as `key=value` pairs.

For example, generate compound identifiers containing 12 digits:

```bash
schemist convert compounds.csv \
  --to id \
  --options n=12 prefix=CMPD- \
  -o identified.csv
```

Shortened identifiers and hashes are useful for organizing datasets but should not be assumed to be collision-free. Use a full structural representation or identifier when chemical identity must be established unambiguously.

#### Conversion architecture

Schemist represents supported conversions internally as a directed, weighted graph.

Each converter declares the representation it requires, the representation it produces, and its relative conversion cost. Conversion paths are selected automatically, favoring inexpensive local transformations over unnecessary remote database requests.

Input structures are converted to RDKit molecules and standardized before generating the requested outputs. Consequently, multiple representations and properties generated together describe the same standardized structure.

The graph-based design allows new representations to be added without implementing every possible pairwise conversion independently.

### Chemical names and database identifiers

Schemist supports retrieving chemical structures from names and database identifiers, as well as annotating structures with external identifiers.

| Service | Functionality |
|---|---|
| PubChem | Retrieve structures from compound names and CIDs; look up names and CIDs from structures |
| ChEMBL | Retrieve structures from ChEMBL IDs and preferred compound names |
| UniChem | Resolve structures to ChEMBL identifiers |
| OPSIN | Resolve systematic chemical names |
| NCI Chemical Identifier Resolver (Cactus) | Retrieve chemical names |

#### Convert chemical names to structures

```bash
schemist convert compounds.csv \
  --column compound_name \
  --representation name \
  --to smiles inchikey \
  -o structures.csv
```

Name resolution queries ChEMBL, PubChem, and OPSIN in turn until a structure is found.

Three name resolution modes are available:

| Mode | Behaviour |
|---|---|
| `exact` | Search using the original chemical name |
| `parent` | Additionally attempt to remove common salt and hydrate suffixes |
| `relaxed` | Additionally attempt to remove recognized stereochemical descriptors |

For example:

```bash
schemist convert compounds.csv \
  --column compound_name \
  --representation name \
  --options mode=parent \
  --to smiles formula \
  -o structures.csv
```

The default mode is `exact`.

Parent and relaxed matching are heuristic fallback strategies. They can resolve names that would otherwise remain unmatched, but may change the chemical identity of the retrieved compound. Relaxed matching should be used cautiously when stereochemistry is important.

Name resolution and structural cleaning are separate operations. To retain all fragments of a retrieved structure, also specify `--skip-desalt`.

#### Convert PubChem compound identifiers

```bash
schemist convert compounds.csv \
  --column pubchem_cid \
  --representation pubchem_id \
  --to smiles inchikey formula \
  -o structures.csv
```

PubChem identifiers can be supplied as numeric CIDs or in `CID:2244` format.

#### Convert ChEMBL compound identifiers

```bash
schemist convert compounds.csv \
  --column chembl_id \
  --representation chembl \
  --to smiles inchikey mwt \
  -o structures.csv
```

#### Annotate structures with database identifiers

```bash
schemist convert compounds.csv \
  --to pubchem_id pubchem_name chembl cactus_name \
  -o annotated.csv
```

Database cross-referencing operates on the standardized molecular structure. The identifier returned may therefore differ from that of the original input compound, particularly for salts or modified protonation states.

Database coverage is incomplete, and not every valid chemical structure will have an associated database record.

#### Caching

Remote lookups are cached on disk to avoid repeated requests.

```bash
schemist convert compounds.csv \
  --representation name \
  --column name \
  --to smiles pubchem_id chembl \
  --cache-dir .cache/schemist \
  -o annotated.csv
```

The cache can also be configured through environment variables:

```bash
export SCHEMIST_CACHE=/path/to/shared/cache
```

The cache location is selected from:

1. An explicitly supplied cache directory.
2. The `SCHEMIST_CACHE` environment variable.
3. `$XDG_CACHE_HOME/schemist`, where configured.
4. The platform-specific user cache directory.

Cache operations use file locking to coordinate concurrent processes requesting the same data. This is useful when processing overlapping chemical datasets in parallel workflows.

Remote queries include timeouts and retry handling. Local molecular conversions and descriptor calculations do not require internet access.

### Molecular features

The `featurize` command provides three feature families:

| Feature | Flag | Description |
|---|---|---|
| 2D descriptors | `--feature 2d` | RDKit descriptors via descriptastorus |
| 3D descriptors | `--feature 3d` | Conformer-averaged RDKit shape and geometry descriptors |
| Fingerprints | `--feature fp` | Morgan circular fingerprints |

#### 2D descriptors

```bash
schemist featurize compounds.csv \
  --feature 2d \
  -o features-2d.csv
```

#### Morgan fingerprints

```bash
schemist featurize compounds.csv \
  --feature fp \
  -o fingerprints.csv
```

Morgan fingerprints encode local molecular environments and are useful for molecular similarity calculations and machine learning.

#### 3D descriptors

```bash
schemist featurize compounds.csv \
  --feature 3d \
  --conformers 20 \
  --minimize \
  --std \
  --threads 4 \
  -o features-3d.csv
```

3D descriptors are calculated using RDKit ETKDGv4 conformer embedding.

By default, the number of requested conformers is determined from the number of rotatable bonds:

```
clip(1 + rotatable bonds, 3, 10)
```

Near-duplicate conformers are pruned using a heavy-atom RMSD threshold, and descriptor values are averaged over the remaining conformers.

Conformer minimization using MMFF94 is optional.

| Option | Default | Description |
|---|---|---|
| `--conformers`, `-k` | `auto` | Number of conformers per molecule, or `auto` |
| `--max-conformers` | `10` | Maximum conformers requested in automatic mode |
| `--prune-rms` | `0.5` | RMSD threshold in Å; negative values disable pruning |
| `--threads`, `-j` | `1` | Parallel threads; `0` uses all available |
| `--minimize` | Off | Minimize conformers using MMFF94 |
| `--std`, `-z` | Off | Include the population standard deviation of each descriptor across conformers |

Descriptor calculations use a fixed random seed by default.

The optional standard deviation columns describe conformational variability, rather than uncertainty in the calculated descriptor means.

#### Retaining input metadata

By default, input columns are retained in the output feature table.

To retain selected columns only:

```bash
schemist featurize compounds.csv \
  --feature 2d \
  --id compound_id \
  -o features.csv
```

Feature tables include metadata indicating the feature type and whether feature calculation was successful.

### Dataset splitting

Create reproducible random splits:

```bash
schemist split compounds.csv \
  --type random \
  --train 0.7 \
  --test 0.15 \
  --seed 42 \
  -o splits.csv
```

Create scaffold-disjoint splits:

```bash
schemist split compounds.csv \
  --type scaffold \
  --train 0.7 \
  --test 0.15 \
  -o scaffold-splits.csv
```

Two splitting strategies are available:

- **Random:** assign compounds to partitions using random sampling.
- **Scaffold:** group compounds by their Bemis–Murcko scaffolds before assigning partitions, preventing identical scaffolds from being distributed between partitions.

The remaining fraction, if any, is assigned to validation.

Split assignments are recorded in Boolean columns:

- `is_train`
- `is_test`
- `is_validation`

Scaffold splitting requires global grouping of structures. Requested split proportions are approximate because compounds sharing a scaffold are assigned together.

Scaffold splitting reduces one important source of structural overlap between training and test datasets, but does not guarantee that the partitions are chemically dissimilar.

### Library collation and deduplication

Chemical collections are frequently distributed across multiple files, formats, plate layouts, and naming conventions.

Schemist provides utilities for consolidating these collections into uniform chemical inventories.

#### Library collation

Collate chemical libraries using a catalog describing the input files and their column mappings:

```bash
schemist collate inventory.csv \
  --data-dir libraries/ \
  -o combined.csv
```

The catalog specifies source files, file formats, library names, structural representations, and mappings between source and destination columns.

Supported chemical library formats include tabular files, Excel spreadsheets, and SDF files.

Additional options support:

- File glob patterns.
- Mapping plate, well, and collection identifiers.
- Combining or splitting source column values.
- Generating structure-derived compound identifiers.
- Retaining unmapped source columns.
- Retaining or discarding invalid structures.

#### Deduplication

Deduplicate a compound table while retaining references to the original records:

```bash
schemist dedup compounds.csv \
  --column smiles \
  --indexes compound_id \
  -o unique.csv
```

Multiple source columns can be retained:

```bash
schemist dedup compounds.csv \
  --column smiles \
  --indexes compound_id library_name plate_id well_id \
  -o unique.csv
```

Deduplication uses InChIKeys calculated from standardized structures to group compounds, reports duplicate occurrences, and can retain collapsed references to source records.

The definition of chemical equivalence used for deduplication therefore depends on the structural standardization and InChI representation.

### Peptides and reactions

#### Peptide conversion

Convert amino-acid sequences into molecular structures:

```bash
schemist convert peptides.csv \
  --column sequence \
  --representation aa_seq \
  --to smiles formula mwt clogp \
  -o peptide-structures.csv
```

Schemist also supports HELM and mini-HELM representations for peptide structures, including D-amino acids.

#### Peptide enumeration

Enumerate or sample peptides of a specified length:

```bash
schemist enumerate \
  --max-length 5 \
  --number 1000 \
  --seed 42 \
  --to smiles formula mwt \
  -o peptides.tsv
```

Enumeration supports length constraints, fixed sequence prefixes and suffixes, sampling, and D-amino acids.

Include D-amino acids in the generated sequences:

```bash
schemist enumerate \
  --min-length 3 \
  --max-length 5 \
  --include-d-aa \
  --number 1000 \
  --seed 42 \
  --to smiles \
  -o peptides.tsv
```

Peptide sequence spaces grow exponentially with sequence length. Use sampling or slicing when working with large combinatorial spaces.

#### Chemical reactions

Apply a predefined reaction to a table of molecular structures:

```bash
schemist react peptides.csv \
  --reaction N_to_C_cyclization \
  -o products.csv
```

The reaction engine uses RDKit reaction SMARTS. The predefined reaction set currently includes N-to-C peptide cyclization.

## Python API

The underlying functionality is available directly in Python.

Schemist provides functions for individual molecular structures, collections of structures, and pandas DataFrames.

### Clean molecular structures

```python
from schemist.cleaning import clean_smiles

clean_smiles("CN.Cl")
# 'CN'

clean_smiles("CN.Cl", skip_desalt=True)
# 'CN.Cl'

clean_smiles("CN.Cl", return_all_fragments=True)
# MolGroup(parent='CN', other=('Cl',))
```

Cleaning can also be applied to collections:

```python
smiles = ["CCO", "CN.Cl", "CC(=O)[O-].[Na+]"]

cleaned = list(clean_smiles(smiles))
```

### Convert molecular representations

```python
from schemist.converting import convert_string_representation

smiles = ["CCO", "CC(=O)O", "c1ccccc1"]

representations = convert_string_representation(
    smiles,
    output_representation=[
        "smiles",
        "inchikey",
        "scaffold",
        "formula",
        "mwt",
    ],
)
```

Multiple requested output representations are returned in a dictionary keyed by representation name.

### Resolve chemical names and database identifiers

```python
structures = convert_string_representation(
    ["aspirin", "rifampicin", "isoniazid"],
    input_representation="name",
    output_representation=[
        "smiles",
        "inchikey",
        "pubchem_id",
    ],
    cache_dir=".cache/schemist",
)
```

Convert PubChem CIDs to SMILES:

```python
smiles = convert_string_representation(
    [2244, 2519],
    input_representation="pubchem_id",
    output_representation="smiles",
)
```

### Work directly with DataFrames

The `schemist.tables` module exposes the table-processing functions used by the command-line interface.

```python
import pandas as pd

from schemist.tables import converter, featurizer

df = pd.DataFrame({
    "compound_id": ["A", "B", "C"],
    "smiles": ["CCO", "CC(=O)O", "c1ccccc1"],
})

errors, df = converter(
    df,
    column="smiles",
    output_representation=[
        "inchikey",
        "formula",
        "mwt",
        "clogp",
    ],
)

errors, df = featurizer(
    df,
    feature_type="2d",
)
```

These functions return an error tally and the resulting DataFrame, making them straightforward to incorporate into custom data-processing workflows.

### Generate molecular descriptors

```python
from schemist.features import (
    calculate_2d_features,
    calculate_3d_features,
    calculate_fingerprints,
)

smiles = ["CCO", "CC(=O)O", "c1ccccc1"]

descriptors_2d = calculate_2d_features(
    strings=smiles,
    return_dataframe=True,
)

descriptors_3d = calculate_3d_features(
    strings=smiles,
    n_conformers=10,
    minimize=True,
    with_std=True,
    n_threads=4,
    return_dataframe=True,
)

fingerprints = calculate_fingerprints(
    strings=smiles,
    return_dataframe=True,
)
```

For dense binary fingerprint arrays:

```python
fingerprints = calculate_fingerprints(
    strings=smiles,
    radius=2,
    on_bits=False,
)
```

For combined feature generation, use `schemist.features.calculate_feature`.

### Generate 3D conformers

```python
from schemist.conformers import embed_conformers

atomic_numbers, coordinates = embed_conformers(
    "CCO",
    n_conformers=10,
    seed=42,
)
```

The resulting arrays contain atomic numbers and conformer coordinates, including hydrogen atoms. Coordinates are expressed in Å.

The input SMILES is parsed as given, preserving the atom ordering used for conformer generation.

Conformers are embedded using ETKDG and, by default, relaxed using MMFF94. Available options include the ETKDG version, random seed, RMSD pruning threshold, minimization iterations, and thread count.

Invalid SMILES raise `ValueError`; failed conformer generation raises `RuntimeError`.

For applications working directly with RDKit molecules, `embed_mol_conformers` provides the underlying conformer generation routine.

The Python API also exposes functions for dataset splitting, chemical library collation, deduplication, peptide generation, and in-silico reactions.

## Data handling

Schemist is designed for processing tabular chemical datasets.

- **Input:** CSV, TSV, Excel, and supported chemical library formats.
- **Output:** Tabular results, written to a specified file or standard output.
- **Streaming:** Most CLI operations process tables in chunks to limit memory consumption.
- **Composition:** Standard input and output allow commands to be connected through shell pipelines.
- **Metadata:** Input identifiers and experimental measurements can be retained alongside generated chemical data.
- **Error handling:** Invalid or unprocessable structures are represented by missing results, validity indicators, or error counts, depending on the operation.
- **Caching:** Remote database lookups can be reused across invocations and parallel workflows.
- **Reproducibility:** Explicit structural representations, conversion options, and random seeds support reproducible analysis.

Operations requiring global information, such as deduplication and scaffold grouping, may require additional memory or intermediate storage.

Remote database lookups depend on the availability and contents of external services. For reproducible analyses, retain the retrieved structures and identifiers with the processed dataset rather than relying exclusively on future database queries.

## Development and testing

Install the development dependencies:

```bash
pip install -e ".[dev]"
```

Run the unit tests:

```bash
pytest test -v -m "not integration"
```

Run the doctests:

```bash
pytest schemist --doctest-modules
```

Run the integration tests:

```bash
pytest test -v -m integration
```

Integration tests require access to external chemical databases.

To exercise the command-line interface:

```bash
bash test/scripts/test.sh
```

The test suite covers molecular conversion paths, chemical identity, structural cleaning, missing values, database response parsing, name resolution, and table alignment.

## Documentation

- [API documentation](https://schemist.readthedocs.io/)
- [Source code](https://github.com/scbirlab/schemist)
- [Issue tracker](https://github.com/scbirlab/schemist/issues)
- [PyPI package](https://pypi.org/project/schemist/)
- [Interactive chemical converter](https://huggingface.co/spaces/scbirlab/chem-converter)

Schemist is developed by the [Systems Chemical Biology of Infection and Resistance Laboratory](https://github.com/scbirlab).

## License

MIT License. See [LICENSE](LICENSE).