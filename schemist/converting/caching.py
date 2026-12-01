"""Utilities for consistent caching."""

from collections.abc import Callable
from contextlib import contextmanager
from inspect import getsource
import os
from functools import wraps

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