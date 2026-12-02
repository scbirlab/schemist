from functools import lru_cache, cache
import re

# Common salt/hydrate words to strip for matching
SALT_WORDS: tuple[str, ...] = (
    "sodium salt", "hydrate", "dihydrate", "sodium", "maleate",
    "potassium salt", 'disodium salt', "dichloride",
    "pentahydrate",
    "hydrochloride", "hydrobromide", "sulfate", "sulphate", "mesylate",
    "tosylate", "phosphate", "nitrate", "acetate", "maleate", "fumarate",
    "tartrate", "oxalate", "succinate", "bicarbonate", "bitartrate",
    "sodium", "potassium", "calcium", "magnesium", "lithium",
    "hydrate", "monohydrate", "dihydrate", "trihydrate", 
    "hydrochloride monohydrate",
)

# Parenthesised stereochemical descriptors, optionally with locants.
_STEREO_DESCRIPTOR = r"(?:\d+[a-z]?)?(?:RS|SR|R|S|E|Z|D|L)"
_STEREO_PREFIX = r"^(?:D,L|DL|D|L|R|S|E|Z|rac|cis|trans|[+±])-\s*"

@cache
def _stereo_re(
    desc=_STEREO_DESCRIPTOR,
    prefix=_STEREO_PREFIX,
):
    STEREO_PARENS_RE = re.compile(
        rf"\(\s*(?:"
        rf"{desc}"
        rf"(?:\s*,\s*{desc})*"
        rf"|[+\-±]|rac"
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
    STEREO_PARENS_RE, STEREO_PREFIX_RE = _stereo_re()
    name = name.strip()
    name = STEREO_PARENS_RE.sub("", name)
    name = STEREO_PREFIX_RE.sub("", name)

    return re.sub(r"\s+", " ", name).strip()


@cache
def _desalter_re(d=SALT_WORDS):
    SALT_WORDS = sorted(d, key=len, reverse=True)
    SALT_RE = re.compile(r"\b(?:%s)\b" % "|".join(map(re.escape, SALT_WORDS)), flags=re.I)
    return SALT_RE


@lru_cache(maxsize=1_000)
def _strip_counterions(name: str) -> str:
    if not name:
        return ""
    x = name.lower()
    # drop stereo/flags in parentheses
    SALT_RE = _desalter_re()
    # strip salts/hydrates + "salt"
    x = SALT_RE.sub(" ", x)
    return re.sub(r"\s+", " ", x).strip()


@lru_cache(maxsize=1_000)
def parent_name(name: str) -> str:
    return _strip_stereo(_strip_counterions(name))
