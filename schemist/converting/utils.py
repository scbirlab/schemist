
from functools import cache, lru_cache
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


@cache
def _desalter_re(d=SALT_WORDS):
    SALT_WORDS = sorted(d, key=len, reverse=True)
    SALT_RE = re.compile(r"\b(?:%s)\b" % "|".join(map(re.escape, SALT_WORDS)), flags=re.I)

    STEREO_PARENS_RE = re.compile(r"\((?:\s*[rsdlze]|[+-]|rs|sr|r,s|s,r|z,e|e,z|rac)\s*[^)]*\)", re.I)
    STEREO_TOKEN_RE  = re.compile(r"\b(?:r|s|dl|d|l|rac|racemate)\b", re.I)
    return STEREO_PARENS_RE, SALT_RE, STEREO_TOKEN_RE


@lru_cache(maxsize=1_000)
def _strip_counterions(name: str) -> str:
    if not name:
        return ""
    x = name.lower()
    # drop stereo/flags in parentheses
    STEREO_PARENS_RE, SALT_RE, STEREO_TOKEN_RE = _desalter_re()
    # strip salts/hydrates + "salt"
    return SALT_RE.sub(" ", x)


@lru_cache(maxsize=1_000)
def _strip_stereo(name: str) -> str:
    if not name:
        return ""
    x = name.lower()
    # drop stereo/flags in parentheses
    STEREO_PARENS_RE, SALT_RE, STEREO_TOKEN_RE = _desalter_re()
    # normalize punctuation
    x = re.sub(r"[^a-z0-9]+", " ", x)
    x = STEREO_TOKEN_RE.sub(" ", x)
    return re.sub(r"\s+", " ", x).strip()


@lru_cache(maxsize=1_000)
def parent_name(name: str) -> str:
    return _strip_stereo(_strip_counterions(name))
