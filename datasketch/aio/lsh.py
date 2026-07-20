
import asyncio
import pickle
from itertools import chain
from typing import Optional

from datasketch.aio.storage import (
    async_ordered_storage,
    async_unordered_storage,
)
from datasketch.lsh import _optimal_param
from datasketch.minhash import _check_scheme_consistency
from datasketch.storage import _random_name, unordered_storage


class AsyncMinHashLSH:

    def __init__(
        self,
        threshold: float = 0.9,
        num_perm: int = 128,
        weights: tuple[float, float] = (0.5, 0.5),
        params: Optional[tuple[int, int]] = None,
        storage_config: Optional[dict] = None,
        prepickle: Optional[bool] = None,
    ):
        if storage_config is None:
            storage_config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}
        self._storage_config = storage_config.copy()
        self._storage_config["basename"] = self._storage_config.get("basename", _random_name(11))
        self._basename = self._storage_config["basename"]
        self._batch_size = 10000
        self._threshold = threshold
        self._num_perm = num_perm
        self._weights = weights
        self._params = params
        self.prepickle = storage_config["type"] == "aioredis" if prepickle is None else prepickle
        self._require_bytes_keys = not self.prepickle

        if self._threshold > 1.0 or self._threshold < 0.0:
            raise ValueError("threshold must be in [0.0, 1.0]")
        if self._num_perm < 2:
            raise ValueError("Too few permutation functions")
        if any(w < 0.0 or w > 1.0 for w in self._weights):
            raise ValueError("Weight must be in [0.0, 1.0]")
        if sum(self._weights) != 1.0:
            raise ValueError("Weights must sum to 1.0")
        self.h = self._num_perm
        if self._params is not None:
            self.b, self.r = self._params
            if self.b * self.r > self._num_perm:
                raise ValueError("The product of b and r must be less than num_perm")
        else:
            false_positive_weight, false_negative_weight = self._weights
            self.b, self.r = _optimal_param(
                self._threshold, self._num_perm, false_positive_weight, false_negative_weight
            )

        self.hashranges = [(i * self.r, (i + 1) * self.r) for i in range(self.b)]
        self.hashtables = None
        self.keys = None
        self._minhash_scheme: Optional[str] = None

        self._lock = asyncio.Lock()
        self._initialized = False

    async def __async_init(self):
        pass

    def __await__(self):
        return self.__async_init().__await__()

    async def __aenter__(self):
        return await self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_initialized"] = False
        state.pop("_lock")
        state.pop("hashranges")
        state.pop("hashtables")
        state.pop("keys")
        return state

    def __setstate__(self, state):
        state["_lock"] = asyncio.Lock()
        self.__dict__ = state
        self.__init__(
            self._threshold, self._num_perm, self._weights, self._params, self._storage_config, self.prepickle
        )

    @property
    def batch_size(self):
        pass

    @batch_size.setter
    def batch_size(self, value):
        pass

    async def _create_storages(self):
        pass

    async def init_storages(self):
        pass

    async def close(self):
        pass

    async def insert(self, key, minhash, check_duplication=True):
        """See :class:`datasketch.MinHashLSH`."""
        await self._insert(key, minhash, check_duplication=check_duplication, buffer=False)

    def insertion_session(self, batch_size=10000):
        pass

    def delete_session(self, batch_size=10000):
        pass

    async def _insert(self, key, minhash, check_duplication=True, buffer=False):
        if len(minhash) != self.h:
            raise ValueError("Expecting minhash with length %d, got %d" % (self.h, len(minhash)))
        self._minhash_scheme = _check_scheme_consistency(getattr(self, "_minhash_scheme", None), minhash)
        if self._require_bytes_keys and not isinstance(key, bytes):
            raise TypeError(
                f"prepickle=False requires bytes keys for non-dict storage, got {type(key).__name__}. "
                "Either pass bytes keys or use prepickle=True for automatic serialization."
            )
        if self.prepickle:
            key = pickle.dumps(key)

        if check_duplication and await self.keys.has_key(key):
            raise ValueError("The given key already exists")
        Hs = [self._H(minhash.hashvalues[start:end]) for start, end in self.hashranges]

        fs = chain(
            (self.keys.insert(key, *Hs, buffer=buffer),),
            (hashtable.insert(H, key, buffer=buffer) for H, hashtable in zip(Hs, self.hashtables)),
        )
        await asyncio.gather(*fs)

    async def query(self, minhash):
        pass

    async def has_key(self, key):
        """See :class:`datasketch.MinHashLSH`."""
        if self.prepickle:
            key = pickle.dumps(key)
        return await self.keys.has_key(key)

    async def remove(self, key):
        """See :class:`datasketch.MinHashLSH`."""
        await self._remove(key, buffer=False)

    async def _remove(self, key, buffer=False):
        if self.prepickle:
            key = pickle.dumps(key)

        if not await self.keys.has_key(key):
            raise ValueError("The given key does not exist")

        for H, hashtable in zip(await self.keys.get(key), self.hashtables):
            await hashtable.remove_val(H, key, buffer=buffer)
            if not await hashtable.get(H):
                await hashtable.remove(H, buffer=buffer)

        await self.keys.remove(key, buffer=buffer)

    async def is_empty(self):
        pass

    @staticmethod
    def _H(hs):
        return bytes(hs.byteswap().data)

    async def _query_b(self, minhash, b):
        pass

    async def get_counts(self):
        pass

    async def get_subset_counts(self, *keys):
        pass


class AsyncMinHashLSHInsertionSession:

    def __init__(self, lsh: AsyncMinHashLSH, batch_size: int):
        self.lsh = lsh
        self.lsh.batch_size = batch_size

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self):
        pass

    async def insert(self, key, minhash, check_duplication=True):
        """See :class:`datasketch.MinHashLSH`."""
        await self.lsh._insert(key, minhash, check_duplication=check_duplication, buffer=True)


class AsyncMinHashLSHDeleteSession:

    def __init__(self, lsh: AsyncMinHashLSH, batch_size: int):
        self.lsh = lsh
        self.lsh.batch_size = batch_size

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self):
        pass

    async def remove(self, key):
        """Remove key from LSH index."""
        await self.lsh._remove(key, buffer=True)
