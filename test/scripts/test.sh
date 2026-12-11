#!/usr/bin/env bash
set -euox pipefail

OUTPUT=$(mktemp -d)
trap '
    status=$?
    if [ "$status" -eq 0 ]; then
        rm -rf "$OUTPUT"
    else
        echo "Smoke test failed. Outputs retained in $OUTPUT" >&2
    fi
' EXIT

printf 'smiles\nCCO\nCC\nc1ccccc1\ninvalid_smiles\nCCO\n' \
    > "$OUTPUT/input.csv"

printf '%s\n' smiles \
    'CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.[Na+]' \
    '[13CH3]CO' \
    'invalid_smiles' \
    > "$OUTPUT/standardization.csv"

for mode in none fragment chembl
do
    schemist convert "$OUTPUT/standardization.csv" \
        --to smiles inchikey \
        --standardization "$mode" \
        -o "$OUTPUT/convert_${mode}.csv"

    schemist clean "$OUTPUT/standardization.csv" \
        --standardization "$mode" \
        -o "$OUTPUT/clean_${mode}.csv"
done

python - "$OUTPUT" <<'PY'
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem

output = Path(sys.argv[1])

expected = {
    "none": [
        "CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.[Na+]",
        "[13CH3]CO",
        "",
    ],
    "fragment": [
        "CC(C)Cc1ccc(C(C)C(=O)[O-])cc1",
        "[13CH3]CO",
        "",
    ],
    "chembl": [
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CCO",
        "",
    ],
}

for mode, smiles in expected.items():

    converted = pd.read_csv(
        output / f"convert_{mode}.csv"
    )
    cleaned = pd.read_csv(
        output / f"clean_{mode}.csv"
    )

    assert len(converted) == len(cleaned) == len(smiles), (
        f"{mode}: unexpected row count"
    )

    for command, df in (
        ("convert", converted),
        ("clean", cleaned),
    ):
        observed = df["smiles"].fillna("").tolist()

        assert observed == smiles, (
            f"{command}, {mode}: SMILES mismatch\n"
            f"Expected: {smiles}\n"
            f"Observed: {observed}"
        )

    keys = [
        Chem.MolToInchiKey(Chem.MolFromSmiles(s))
        if s else ""
        for s in smiles
    ]

    observed = converted["inchikey"].fillna("").tolist()

    assert observed == keys, (
        f"convert, {mode}: InChIKey mismatch\n"
        f"Expected: {keys}\n"
        f"Observed: {observed}"
    )

print("CLI standardization tests passed.")
PY

schemist convert "$OUTPUT/input.csv" \
    -f CSV \
    --representation smiles \
    --to inchikey formula smiles clogp mwt scaffold \
    -o "$OUTPUT/converted.csv"

schemist featurize "$OUTPUT/converted.csv" \
    --feature fp \
    -o "$OUTPUT/features-fp.csv"

schemist featurize "$OUTPUT/converted.csv" \
    --feature 2d \
    -o "$OUTPUT/features-2d.csv"

python - "$OUTPUT" <<'PY'
import sys
from pathlib import Path
import pandas as pd

output = Path(sys.argv[1])

df = pd.read_csv(output / "converted.csv")

assert len(df) == 5
assert df["formula"].fillna("").tolist() == [
    "C2H6O",
    "C2H6",
    "C6H6",
    "",
    "C2H6O",
]

assert df.loc[0, "inchikey"] == df.loc[4, "inchikey"]
assert pd.isna(df.loc[3, "inchikey"])

for filename in ("features-fp.csv", "features-2d.csv"):
    features = pd.read_csv(output / filename)
    assert len(features) == 5

print("CLI conversion smoke tests passed.")
PY

schemist convert <(head -n501 test/data/AmpC_screen_table_2k.csv) \
    -f CSV \
    --cache "$OUTPUT"/.cache \
    -2 id pubchem_id hash smiles selfies inchikey clogp mwt scaffold \
    -o "$OUTPUT"/test.csv

schemist featurize "$OUTPUT"/test.csv \
    --feature fp \
    -o "$OUTPUT"/test-features-fp.csv

schemist featurize "$OUTPUT"/test.csv \
    --feature 2d \
    -o "$OUTPUT"/test-features.csv

head -n201 "$OUTPUT"/test.csv \
| schemist featurize \
    -f CSV \
    --feature 3d \
    --std \
    --minimize \
    --conformers 2 \
    --threads 0 \
    -o "$OUTPUT"/test-features-3d-z.csv

head -n201 "$OUTPUT"/test.csv \
| schemist featurize \
    -f CSV \
    --feature 3d \
    -o "$OUTPUT"/test-features-3d.csv
