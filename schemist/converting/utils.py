from functools import lru_cache, cache
import re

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
    "hemihydrate",
    "sesquihydrate",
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
        rf"\s+(?:{alternatives})\s*$",
        flags=re.IGNORECASE,
    )


@lru_cache(maxsize=1_000)
def _strip_counterions(name: str) -> str:
    if not name:
        return ""

    name = re.sub(r"\s+", " ", name).strip()
    salt_re = _desalter_re()

    while True:
        stripped = salt_re.sub("", name).strip()

        if stripped == name or not stripped:
            return name

        name = stripped


@lru_cache(maxsize=1_000)
def parent_name(name: str) -> str:
    return _strip_stereo(_strip_counterions(name))
