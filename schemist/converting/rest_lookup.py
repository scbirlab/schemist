"""Tools for querying PubChem."""

from urllib.parse import unquote

from requests import Response

from ..typing import StrOrIterable
from .http import api_get

_OVERLOAD_CODES = {500, 501, 503, 504}


@api_get(
    url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{query}/property/Title,InchiKey/json",
    allow_error=True,
)
def _inchikey2pubchem_name_id(
    query, 
    r: Response
) -> list[dict[str, None | int | str]]:

    j = r.json()
    query = query.split(",")
    defaults = {"pubchem_name": None, "pubchem_id": None}
    if "Fault" in j or r.status_code == 404 or r.status_code in _OVERLOAD_CODES:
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


def _clean_cid(q) -> str:
    q = str(q).strip()
    return q.split(":", 1)[1] if q.upper().startswith("CID:") else q


@api_get(
    url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{query}/property/SMILES/json",
    allow_error=True,
)
def _pubchem_id2smiles(
    query, 
    r: Response
) -> list[dict[str, None | str]]:

    queries = [_clean_cid(q) for q in query.split(",")]
    default = {"pubchem_id": None, "smiles": None}
    results = [default.copy() for _ in range(len(queries))]
    j = r.json()
    if "Fault" in j or r.status_code == 404 or r.status_code in _OVERLOAD_CODES:
        return results

    compounds = j["PropertyTable"]["Properties"]
    by_cid = {str(item["CID"]): item for item in compounds}
    results = [
        by_cid.get(q, {}).get("SMILES")
        for q in queries
    ]
    return results



@api_get(
    url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{query}/property/IsomericSMILES,Title/json",
    allow_error=True,
)
def _pubchem_name2smiles(
    query, 
    r: Response
) -> str | None:
    j = r.json()
    if not "Fault" in j:    
        compounds = j["PropertyTable"]["Properties"]
        if len(compounds) > 0:
            return compounds[0].get('SMILES')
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
    if "Fault" in j or r.status_code == 404 or r.status_code in _OVERLOAD_CODES:
        return [defaults]
    else:
        return [{"chembl_id": result} for result in results]


@api_get(
    url="https://www.ebi.ac.uk/chembl/api/data/molecule",
    query_key="molecule_chembl_id__in",
    default_params={"limit": 0, "format": "json"},
    allow_error=False,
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
            else compound.get("molecule_structures", {}).get("canonical_smiles")
        )

    return results


@api_get(
    url="https://www.ebi.ac.uk/chembl/api/data/molecule",
    query_key="pref_name__iexact",
    default_params={"limit": 0,  "format": "json"},
    allow_error=False,
)
def _chembl_name2smiles(
    query, 
    r: Response
):
    j = r.json()
    compounds = j.get("molecules", [])
    query = unquote(query)
    result = [
        m for m in compounds 
        if m.get("pref_name").casefold() == query.casefold()
    ]
    if len(result) > 0:
        return result[0].get("molecule_structures", {}).get("canonical_smiles")
    else:
        return None

@api_get(
    url="https://cactus.nci.nih.gov/chemical/structure/{query}/names",
    allow_error=False,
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
)
def _name2opsin_smiles(
    query,
    r: Response
):
    if r.status_code in {500, 404}:
        return None
    t = r.text
    if t.startswith("OPSIN has failed to process the following request"):
        return None
    return r.text.splitlines()[0]
