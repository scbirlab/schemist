"""Utilities for consistent caching."""

from collections.abc import Callable, Iterable
from contextlib import contextmanager, closing
from functools import wraps
from inspect import getsource
import json
import os
import sqlite3

from carabiner import print_err
from filelock import FileLock
from platformdirs import user_cache_dir

from .. import app_name, __author__, __version__

def _default_cache_dir() -> str:
    """``$SCHEMIST_CACHE``, else ``$XDG_CACHE_HOME/schemist``, else the platform default."""
    if os.environ.get("SCHEMIST_CACHE"):
        return os.path.abspath(os.path.expanduser(os.environ["SCHEMIST_CACHE"]))
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache_home is not None:
        if os.path.isabs(xdg_cache_home):
            return os.path.join(xdg_cache_home, app_name)
        print_err(f"Ignoring XDG_CACHE_HOME={xdg_cache_home!r}: it must be an absolute path.")
    return user_cache_dir(
        app_name, 
        __version__,
    )

CACHE_DIR = _default_cache_dir()

@contextmanager
def cache_lock(
    key: str,
    cache_dir: str | None = None
):
    from joblib import hash as joblib_hash
    cache_dir = cache_dir or _default_cache_dir()
    lock_dir = os.path.join(cache_dir, ".locks")
    os.makedirs(lock_dir, exist_ok=True)

    lock_id = joblib_hash(key)
    lock_file = os.path.join(lock_dir, f"{lock_id}.lock")

    with FileLock(lock_file):
        yield


def locked_cache(
    fn,
    cache_dir: str | None = None,
    namespace: str | None = None,
    source: str | None = None,
    use_source: bool = False,
    **kwargs
):
    """Cache a function with single-flight locking across processes. 
    
    Concurrent calls with the same cache key are serialized while the first result is computed. 
    Calls with different keys can proceed independently. 
    
    Examples 
    ======== 
    >>> import tempfile 
    >>> calls = [] 
    >>> with tempfile.TemporaryDirectory() as cache_dir: 
    ...     def square(x): 
    ...         calls.append(x) 
    ...         return x * x 
    ... 
    ...     cached_square = locked_cache(square, cache_dir=cache_dir) 
    ...     cached_square(3), cached_square(3) 
    (9, 9)
    >>> len(calls)
    1
    
    Different arguments create different cache entries: 

    >>> with tempfile.TemporaryDirectory() as cache_dir: 
    ...     calls = [] 
    ...     def square(x): 
    ...         calls.append(x) 
    ...         return x * x 
    ... 
    ...     cached_square = locked_cache(square, cache_dir=cache_dir) 
    ...     cached_square(2), cached_square(4)
    (4, 16)
    >>> len(calls)
    2

    """
    from joblib import Memory
    cache_dir = cache_dir or _default_cache_dir()
    memory = Memory(cache_dir, verbose=0)
    cached_fn = memory.cache(fn, **kwargs)

    namespace = namespace or (
        f"{fn.__module__}.{fn.__qualname__}"
    )
    if source is None:
        if all([
            use_source,
            not isinstance(fn, type(print)),
            isinstance(fn, Callable),
        ]):
            source = getsource(fn)
        else:
            source = ""
    
    @wraps(fn)
    def wrapper(*args, **kwargs):
        # Fast path: almost all calls after warmup.
        if cached_fn.check_call_in_cache(*args, **kwargs):
            return cached_fn(*args, **kwargs)

        with cache_lock(
            key=(namespace, source, args, kwargs),
            cache_dir=cache_dir, 
        ):
            # Crucial second check after acquiring the lock.
            if cached_fn.check_call_in_cache(*args, **kwargs):
                return cached_fn(*args, **kwargs)

            return cached_fn(*args, **kwargs)

    return wrapper


def single_flight(
    key,
    build: Callable,
    check: Callable,
    cache_dir: str | None = None,
):
    cache_dir = cache_dir or _default_cache_dir()
    result = check()
    if result is not None:
        return result

    with cache_lock(
        key=key,
        cache_dir=cache_dir,
    ):
        result = check()
        if result is not None:
            return result

        built = build()

        result = check()
        if result is None:
            raise RuntimeError(
                f"[INFO] Single-flight build for {key!r} did not produce a valid result"
            )

        return result


def cached_batch_lookup(
    values: Iterable,
    fetch: Callable,
    namespace: str,
    chunksize: int = 16,
    cache_dir: str | None = None,
    default_factory: Callable = lambda: None,
    continue_on_error: bool = False,
):
    """Resolve unique identifiers in batches, caching individual results.

    Preserve input order, duplicates and missing values. Only successful
    resolutions are persisted.
    """
    from requests.exceptions import RequestException

    if chunksize < 1:
        raise ValueError("chunksize must be positive")

    values = list(values)
    unique = list(dict.fromkeys(
        v for v in values if v is not None
    ))

    if not unique:
        return [default_factory() for _ in values]

    cache_dir = cache_dir or _default_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)

    database = os.path.join(
        cache_dir, 
        "batch_lookups-v1.sqlite3",
    )

    resolved = {}
    with closing(sqlite3.connect(database, timeout=60)) as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS lookups (
                namespace TEXT NOT NULL,
                identifier TEXT NOT NULL,
                result TEXT NOT NULL,
                PRIMARY KEY (namespace, identifier)
            ) WITHOUT ROWID
        """)

        missing = []

        # Resolve individual cache hits.
        for key in unique:
            row = db.execute(
                """
                SELECT result
                FROM lookups
                WHERE namespace = ?
                  AND identifier = ?
                """,
                (namespace, key),
            ).fetchone()

            if row is None:
                missing.append(key)
            else:
                resolved[key] = json.loads(row[0])

        # Fetch only unique, uncached identifiers.
        for start in range(0, len(missing), chunksize):
            chunk = missing[start:start + chunksize]

            try:
                found = list(fetch(
                    ",".join(chunk),
                    cache_dir=cache_dir,
                ))
            except RequestException as e:
                if not continue_on_error:
                    raise e

                print_err(
                    f"[WARN] {namespace} lookup failed "
                    f"for {chunk}: {e}"
                )
                continue

            # Validate cardinality before writing anything.
            pairs = list(zip(chunk, found, strict=True))
            resolved.update(pairs)

            # Avoid persisting unresolved lookups.
            records = [
                (namespace, key, json.dumps(value))
                for key, value in pairs
                if value is not None
                and (
                    not isinstance(value, dict)
                    or any(v is not None for v in value.values())
                )
            ]

            if records:
                with db:
                    db.executemany(
                        """
                        INSERT OR REPLACE INTO lookups
                        (namespace, identifier, result)
                        VALUES (?, ?, ?)
                        """,
                        records,
                    )

    # Restore original input order and cardinality.
    return [
        resolved[key] if key in resolved else default_factory()
        for key in values
    ]
