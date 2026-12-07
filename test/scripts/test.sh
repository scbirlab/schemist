#!/usr/bin/env bash
set -euox pipefail

OUTPUT=$(mktemp -d)
trap 'rm -rf "$OUTPUT"' EXIT

printf 'smiles\nCCO\nCC\nc1ccccc1\ninvalid_smiles\nCCO\n' \
    > "$OUTPUT/input.csv"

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

print("CLI smoke tests passed.")
PY
