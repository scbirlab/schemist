"""Tools for querying PubChem."""

from collections.abc import Iterable
from time import sleep

from carabiner import print_err
from carabiner.cast import cast
from carabiner.decorators import vectorize
from requests import Response, Session

from .http import api_get
from .typing import StrOrIterable

_PUBCHEM_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{inchikey}/property/{get}/{format}"
_CACTUS_URL = "https://cactus.nci.nih.gov/chemical/structure/{inchikey}/{get}"
_CHEMBL_URL = "https://www.ebi.ac.uk/chembl/api/data"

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


@api_get(
    url="https://www.ebi.ac.uk/unichem/api/v1/compounds",
    default_params={
        "sourceID": 1,
        "type": "inchikey",
    },
    query_key="compound",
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


@vectorize
@api_get(
    url="https://cactus.nci.nih.gov/chemical/structure/{query}/names",
    allow_error=True,
)
def _inchikey2cactus_name(
    query, 
    r: Response
):
    return r.text.split('\n')[0].casefold()
