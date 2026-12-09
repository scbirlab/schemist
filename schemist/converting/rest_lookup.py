"""Tools for querying PubChem."""

from functools import cache
import re

from requests import Response

from ..typing import StrOrIterable
from .http import api_get

@cache
def _chembl_re():
    return re.compile(r"CHEMBL[0-9]+")


@api_get(
    url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{query}/property/Title,InchiKey/json",
    allow_error=True,
    skip_cache=True,
)
def _inchikey2pubchem_name_id(
    query, 
    r: Response
) -> list[dict[str, None | int | str]]:

    j = r.json()
    query = query.split(",")
    defaults = {"pubchem_name": None, "pubchem_id": None}
    if "Fault" in j:
        return [defaults for _ in range(len(query))]

    compounds = j["PropertyTable"]["Properties"]
    results = []
    for inchikey in query:
        this_result = [item for item in compounds if item["InChIKey"] == inchikey]

        if len(this_result) > 0:
            this_result = this_result[0]
            name = this_result.get('Title')
            results.append({
                "pubchem_name": name.casefold() if name else None, 
                "pubchem_id": f"CID:{int(this_result.get('CID'))}",
            })
        else:
            results.append(defaults)
    return results



def _clean_cid(q) -> str | None:
    """Normalise a PubChem CID, or return None if invalid."""
    if q is None or isinstance(q, bool):
        return None

    q = str(q).strip().upper().removeprefix("CID:").strip()
    match = re.fullmatch(
        r"([0-9]+)(?:\.0+)?",
        q,
    )
    if match is None:
        return None

    cid = int(match.group(1))
    return str(cid) if cid > 0 else None



@api_get(
    url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{query}/property/IsomericSMILES/json",
    allow_error=True,
    skip_cache=True,
)
def _pubchem_id2smiles(
    query, 
    r: Response
) -> list[str | None]:

    queries = [_clean_cid(q) for q in query.split(",")]
    default = [None] * len(queries)
    if r.status_code == 404:
        return default
    j = r.json()
    if "Fault" in j:
        return default

    compounds = j["PropertyTable"]["Properties"]
    by_cid = {str(item["CID"]): item.get("SMILES") for item in compounds}
    return [
        by_cid.get(cid)
        for cid in queries
    ]


@api_get(
    url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{query}/synonyms/json",
    allow_error=True,
    skip_cache=True,
)
def _lookup_chembl_from_pubchem(
    query, 
    r: Response
) -> list[str | None]:

    queries = [_clean_cid(q) for q in query.split(",")]
    default = [None] * len(queries)
    if r.status_code == 404:
        return default
    j = r.json()
    if "Fault" in j:
        return default

    compounds = j["InformationList"]["Information"]
    by_cid = {
        str(item["CID"]): next((
            s for s in (item.get("Synonym") or []) 
            if (
                isinstance(s, str) 
                and s.startswith("CHEMBL") 
                and re.fullmatch(_chembl_re(), s)
            )
        ), None) 
        for item in compounds
        if item.get("CID") is not None
    }
    return [
        by_cid.get(cid)
        for cid in queries
    ]


@api_get(
    url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/property/IsomericSMILES,Title/json",
    query_key="name",
    method="POST",
    post_form=True,
    allow_error=True,
)
def _pubchem_name2smiles(
    query,
    r: Response,
) -> str | None:

    if r.status_code == 404:
        return None

    j = r.json()

    if "Fault" in j:
        return None

    compounds = j["PropertyTable"]["Properties"]
    if compounds:
        return compounds[0].get("SMILES")

    return None


@api_get(
    url="https://www.ebi.ac.uk/unichem/api/v1/compounds",
    default_params={
        "sourceID": 1,
        "type": "inchikey",
    },
    query_key="compound",
    method="POST",
    allow_error=True,
)
def _inchikey2chembl_id(
    query, 
    r: Response
) -> list[dict[str, None | int | str]]:

    j = r.json()
    compounds = j.get("compounds", [])
    chembl_info = [
        s for c in compounds 
        for s in c.get("sources", []) 
        if s.get("shortName", "") == "chembl"
    ]
    results = [
        info.get("compoundId") 
        for info in chembl_info
    ]
    defaults = {"chembl_id": None}
    if "Fault" in j:
        return [defaults]
    else:
        return [{"chembl_id": result} for result in results]


@api_get(
    url="https://www.ebi.ac.uk/chembl/api/data/molecule",
    query_key="molecule_chembl_id__in",
    default_params={"limit": 0, "format": "json"},
    allow_error=True,
    skip_cache=True,
)
def _chembl2smiles(
    query, 
    r: Response
):
    j = r.json()
    query = query.split(",")
    compounds = j.get("molecules", [])

    results = []
    by_id = {m["molecule_chembl_id"]: m for m in compounds}
    for q in query:
        compound = by_id.get(q)
        results.append(
            None if compound is None 
            else (compound.get("molecule_structures") or {}).get("canonical_smiles")
        )

    return results


@api_get(
    url="https://www.ebi.ac.uk/chembl/api/data/molecule",
    query_key="pref_name__iexact",
    default_params={"limit": 1,  "format": "json"},
    allow_error=True,
)
def _chembl_name2smiles(
    query, 
    r: Response
):
    if r.status_code == 404:
        return None
    j = r.json()
    compounds = j.get("molecules", [])
    query = query.strip().casefold()
    for compound in compounds:
        name = compound.get("pref_name") or ""
        if name.casefold() != query:
            continue

        structures = compound.get("molecule_structures") or {}
        smiles = structures.get("canonical_smiles")
        if smiles:
            return smiles
    return None

@api_get(
    url="https://cactus.nci.nih.gov/chemical/structure/{query}/names",
    allow_error=True,
)
def _inchikey2cactus_name(
    query, 
    r: Response
):
    if r.status_code in {500, 404}:
        return None
    return r.text.splitlines()[0].casefold()


@api_get(
    url="https://cactus.nci.nih.gov/chemical/structure/{query}/smiles",
    allow_error=True,
)
def _name2cactus_smiles(
    query,
    r: Response
):
    if r.status_code in {500, 404}:
        return None
    return r.text.splitlines()[0]


@api_get(
    url="https://www.ebi.ac.uk/opsin/ws/{query}.smi",
    allow_error=True,
    absent_codes=frozenset({400, 404}),
)
def _name2opsin_smiles(
    query,
    r: Response
):
    if r.status_code in {400, 404}:
        return None
    t = r.text.strip()
    if not text or text.startswith(
        "OPSIN has failed to process"
    ):
        return None
    return t.splitlines()[0]
