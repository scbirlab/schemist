#!/usr/bin/env bash
set -euox pipefail

mkdir -p test/outputs

schemist convert test/data/AmpC_screen_table_2k.csv  \
    -f CSV \
    --cache test/outputs/.cache \
    -2 id pubchem_id hash smiles selfies inchikey clogp mwt scaffold \
    -o test/outputs/test.csv

head -n201 test/outputs/test.csv \
| XDG_CACHE_HOME=$(readlink -f test/outputs)/.cache-xdg \
schemist convert \
    -f CSV \
    -2 pubchem_id pubchem_name \
    -o test/outputs/test-pubchem.csv

head -n11 test/outputs/test.csv \
| SCHEMIST_CACHE=test/outputs/.cache-env \
schemist convert \
    -f CSV \
    -2 chembl cactus_name \
    -o test/outputs/test-cactus.csv

schemist featurize test/outputs/test.csv \
    --feature fp \
    -o test/outputs/test-features-fp.csv

schemist featurize test/outputs/test.csv \
    --feature 2d \
    -o test/outputs/test-features.csv

head -n201 test/outputs/test.csv \
| schemist featurize \
    -f CSV \
    --feature 3d \
    --std \
    --minimize \
    --conformers 2 \
    --threads 0 \
    -o test/outputs/test-features-3d-z.csv

head -n201 test/outputs/test.csv \
| schemist featurize \
    -f CSV \
    --feature 3d \
    -o test/outputs/test-features-3d.csv

