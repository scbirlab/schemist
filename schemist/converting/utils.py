from functools import lru_cache, cache
import re

_NAME_ALIASES = {
    "butylscopolammonium (n-) bromide":
        "N-Butylscopolammonium bromide",

    "mebhydroline 1,5-naphtalenedisulfonate":
        "Mebhydrolin napadisylate",
}

_REPRESENTATIVE_COMPOUNDS = {
    "ivermectin": "Ivermectin B1a",
    "polymyxin b": "Polymyxin B1",
    "polymyxin b sulfate": "Polymyxin B1",
    "spiramycin": "Spiramycin I",
}

_NON_PARENT_NAMES = frozenset({
    # Metals
    "sodium", "potassium", "lithium",
    "calcium", "magnesium", "barium",
    "strontium", "caesium", "cesium",
    "rubidium", "beryllium",
    "iron", "ferrous", "ferric",
    "copper", "cuprous", "cupric",
    "zinc", "manganese", "cobalt",
    "nickel", "chromium", "cadmium",
    "mercury", "silver", "gold",
    "aluminium", "aluminum",
    "tin", "lead", "platinum", "palladium",

    # Common elemental symbols
    "na", "k", "li", "ca", "mg",
    "ba", "sr", "cs", "rb", "be",
    "fe", "cu", "zn", "mn", "co",
    "ni", "cr", "cd", "hg", "ag",
    "au", "al", "sn", "pb", "pt", "pd",

    # Simple inorganic species
    "hydrogen", "ammonium",

    # Simple organic substituents
    "methyl", "ethyl",
    "propyl", "isopropyl",
    "butyl", "isobutyl", "sec-butyl", "tert-butyl",
    "pentyl", "hexyl", "heptyl", "octyl",
    "vinyl", "allyl",
    "phenyl", "benzyl",
    "acetyl", "benzoyl",
    "dimethyl", "diethyl",
})


_OXIDATION_STATE_RE = r"\s*\([IVX]+\)\s*$"


# Common salt/hydrate words to strip for matching
SALT_WORDS: tuple[str, ...] = (
    "sodium salt",
    "disodium salt",
    "potassium salt",
    "calcium salt",
    "magnesium salt",
    "lithium salt",
    "hydrochloride",
    "dihydrochloride",
    "trihydrochloride",
    "hydrobromide",
    "dihydrobromide",
    "sulfate",
    "sulphate",
    "mesylate",
    "tosylate",
    "maleate",
    "fumarate",
    "tartrate",
    "bitartrate",
    "oxalate",
    "succinate",
    "hydrate",
    "monohydrate",
    "dihydrate",
    "trihydrate",
    "tetrahydrate",
    "pentahydrate",
    "hexahydrate",
    "hemihydrate",
    "sesquihydrate",
    "na salt",
    "k salt",
    "ca salt",
    "mg salt",
    "li salt",
    "nh4 salt",

    # Inorganic counterions
    "chloride",
    "bromide",
    "iodide",
    "hydroiodide",
    "nitrate",
    "phosphate",
    "diphosphate",
    "carbonate",
    "bicarbonate",
    "bisulfate",
    "bisulphate",
    "hemisulfate",
    "hemisulphate",

    # Organic acid counterions
    "citrate",
    "acetate",
    "diacetate",
    "lactate",
    "malate",
    "mandelate",
    "benzoate",
    "gluconate",
    "digluconate",
    "lactobionate",
    "glucuronate",
    "aspartate",
    "glutamate",
    "orotate",
    "trifluoroacetate",
    "pamoate",
    "embonate",
    "hemifumarate",
    "hemitartrate",

    # Sulfonate counterions
    "besylate",
    "besilate",
    "esylate",
    "esilate",
    "edisylate",
    "edisilate",
    "camsylate",
    "camsilate",
    "mesilate",
    "tosilate",
    "napsylate",
    "napadisylate",
    "napadisilate",
    "isethionate",
    "methanesulfonate",
    "methanesulphonate",
    "benzenesulfonate",
    "benzenesulphonate",
    "1,5-naphthalenedisulfonate",
    "1,5-naphthalenedisulphonate",
    "1,5-naphtalenedisulfonate",
    "1,5-naphtalenedisulphonate",

    # Additional cationic counterions
    "ammonium salt",
    "meglumine",
    "tromethamine",
    "trometamol",
    "choline salt",
    "lysine salt",
    "arginine salt",
    "benzathine",
    "na salt",
    "k salt",
    "ca salt",
    "mg salt",
    "li salt",
    "nh4 salt",

    # Solvation states
    "anhydrous",
    "solvate",
    "ethanolate",
    "methanolate",
    "sesquihydrate",

    "sodium",
    "disodium",
    "trisodium",
    "potassium",
    "dipotassium",
    "calcium",
    "magnesium",
    "lithium",
    "ammonium",
    "zinc",
)

# Parenthesised stereochemical descriptors, optionally with locants.
_STEREO_DESCRIPTOR = r"(?:\d+[a-z]?)?(?:RS|SR|R|S|E|Z|D|L)"
# Common optical rotation and racemic descriptors.
_ROTATION_DESCRIPTOR = r"(?:\+\s*/\s*[-−]|\+\s*[-−]|[+\-−±])"
# Standalone stereochemical prefixes.
_STEREO_PREFIX = (
    r"^(?:D,L|DL|D|L|R|S|E|Z|RS|SR|"
    r"rac(?:emic)?|cis|trans|"
    rf"{_ROTATION_DESCRIPTOR})-\s*"
)
_FORMULATION_RE = r"""
\s*\(
    \s*
    \d+(?:\.\d+)?\s*
    (?:
        % (?:\s*[wv]\s*/\s*[wv])?
        |
        (?:nM|uM|µM|μM|mM|M)
        |
        (?:ng|ug|µg|μg|mg|g)
        \s*/\s*(?:ml|l)
    )
    (?:\s+in\s+[^()]+)?
    \s*
\)\s*$
"""

_RACEMATE_DESCRIPTOR = (
    r"(?:"
    r"\+\s*[/,]?\s*[-−]"
    r"|[-−]\s*[/,]?\s*\+"
    r"|±"
    r"|∓"
    r"|rac(?:emic)?"
    r")"
)


@cache
def _ox_state_re(p=_OXIDATION_STATE_RE):
    return re.compile(
        p,
        flags=re.IGNORECASE,
    )

def _valid_parent_name(name: str) -> bool:
    """Reject bare elements and substituent names as fallback parents."""

    name = _ox_state_re().sub("", name)
    name = name.strip().casefold()

    return bool(name) and name not in _NON_PARENT_NAMES


@cache
def _racemate_re(p=_RACEMATE_DESCRIPTOR):
    return re.compile(
        rf"-?\(\s*{_RACEMATE_DESCRIPTOR}\s*\)\s*-?"
        rf"|^{_RACEMATE_DESCRIPTOR}-\s*",
        flags=re.IGNORECASE,
    )


@lru_cache(maxsize=1_000)
def _strip_racemate(name: str) -> str:
    if not name:
        return ""

    name = _racemate_re().sub(" ", name)

    return re.sub(r"\s+", " ", name).strip()


@cache
def _formulation_re(p=_FORMULATION_RE):
    return re.compile(p, flags=re.IGNORECASE | re.VERBOSE)


@lru_cache(maxsize=1_000)
def _strip_formulation(name: str) -> str:
    if not name:
        return ""

    return _formulation_re().sub("", name).strip()

@cache
def _stereo_re(
    desc=_STEREO_DESCRIPTOR,
    prefix=_STEREO_PREFIX,
):
    STEREO_PARENS_RE = re.compile(
        rf"\(\s*(?:"
        rf"{desc}(?:\s*,\s*{desc})*"
        rf"|{_ROTATION_DESCRIPTOR}"
        rf"|rac(?:emic)?"
        rf")\s*\)\s*-?",
        flags=re.IGNORECASE,
    )

    # Standalone stereochemical prefixes.
    STEREO_PREFIX_RE = re.compile(
        prefix,
        flags=re.IGNORECASE,
    )
    return STEREO_PARENS_RE, STEREO_PREFIX_RE


@lru_cache(maxsize=1_000)
def _strip_stereo(name: str) -> str:
    if not name:
        return ""
    stereo_parens_re, stereo_prefix_re = _stereo_re()
    name = name.strip()
    name = stereo_parens_re.sub("", name).strip()
    name = stereo_prefix_re.sub("", name)

    return re.sub(r"\s+", " ", name).strip()


@cache
def _desalter_re(d=SALT_WORDS):
    words = sorted(set(d), key=len, reverse=True)
    alternatives = "|".join(map(re.escape, words))

    return re.compile(
        rf"""
        \s+

        # Optional stereochemistry of the counterion
        (?:
            \(\s*(?:[+\-−]|R|S|D|L)\s*\)
            \s*-?\s*
            |
            [DL]-\s*
        )?

        # Recognised counterion
        (?:{alternatives})

        # Optional redundant salt annotation
        (?:\s+salt)?

        # Optional terminal stereochemical annotation
        (?P<stereo>
            \s+\(
                \s*[RSEZDL]
                (?:\s*,\s*[RSEZDL])*
                \s*
            \)
        )?

        \s*$
        """,
        flags=re.IGNORECASE | re.VERBOSE,
    )


@lru_cache(maxsize=1_000)
def _strip_counterions(name: str) -> str:
    if not name:
        return ""

    name = re.sub(r"\s+", " ", name).strip()
    salt_re = _desalter_re()

    while True:
        stripped = salt_re.sub(
            lambda m: m.group("stereo") or "",
            name,
        ).strip()

        if stripped == name or not _valid_parent_name(stripped):
            return name

        name = stripped
    return None


@lru_cache(maxsize=1_000)
def parent_name(name: str) -> str:
    return _strip_stereo(_strip_counterions(name))

@lru_cache(maxsize=1_000)
def _normalize_name(name: str) -> str:
    """Remove annotations unrelated to individual molecular identity."""

    if not name:
        return ""

    name = _NAME_ALIASES.get(name.casefold(), name)
    name = re.sub(r"\s+", " ", name).strip()

    while True:
        normalized = _strip_formulation(
            _strip_racemate(name)
        )

        if normalized == name:
            return normalized

        name = normalized
