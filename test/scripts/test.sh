#!/usr/bin/env bash
set -euox pipefail

OUTPUT=test/outputs
[ -d "$OUTPUT" ] && rm -r "$OUTPUT"
mkdir -p "$OUTPUT"

printf 'name\naspirin\nkanamycin\nkanamycin sulfate\nrifampicin\nisoniazid\nxyzz' \
| schemist convert -f CSV \
    --to smiles clogp \
    -c name \
    --representation name \
    --cache "$OUTPUT"/.cache-names \
    -o "$OUTPUT"/test-names.csv

schemist convert "$OUTPUT"/test-names.csv \
    --to smiles clogp \
    -c name \
    --representation name \
    --cache "$OUTPUT"/.cache-names \
    -o "$OUTPUT"/test-names.csv
schemist convert test/data/AmpC_screen_table_2k.csv  \
    -f CSV \
    --cache "$OUTPUT"/.cache \
    -2 id pubchem_id hash smiles selfies inchikey clogp mwt scaffold \
    -o "$OUTPUT"/test.csv

head -n201 test/outputs/test.csv \
| XDG_CACHE_HOME=$(readlink -f "$OUTPUT")/.cache-xdg \
schemist convert \
    -f CSV \
    -2 pubchem_id pubchem_name \
    -o "$OUTPUT"/test-pubchem.csv

head -n11 "$OUTPUT"/test.csv \
| SCHEMIST_CACHE="$OUTPUT"/.cache-env \
schemist convert \
    -f CSV \
    -2 chembl cactus_name \
    -o "$OUTPUT"/test-cactus.csv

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

