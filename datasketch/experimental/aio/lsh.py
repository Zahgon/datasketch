
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datasketch.aio.lsh import (
        AsyncMinHashLSH,
        AsyncMinHashLSHDeleteSession,
        AsyncMinHashLSHInsertionSession,
    )

__all__ = [
    "AsyncMinHashLSH",
    "AsyncMinHashLSHDeleteSession",
    "AsyncMinHashLSHInsertionSession",
]

_DEPRECATED = frozenset(__all__)


def __getattr__(name):
    if name in _DEPRECATED:
        import warnings

        warnings.warn(
            "datasketch.experimental.aio.lsh is deprecated. Use 'from datasketch.aio import AsyncMinHashLSH' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        import datasketch.aio.lsh as _new

        value = getattr(_new, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
