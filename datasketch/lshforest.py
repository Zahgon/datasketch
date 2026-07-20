from collections import defaultdict
from collections.abc import Hashable

import numpy as np

from datasketch.minhash import MinHash, _check_scheme_consistency


class MinHashLSHForest:

    def __init__(self, num_perm: int = 128, l: int = 8) -> None:
        if l <= 0 or num_perm <= 0:
            raise ValueError("num_perm and l must be positive")
        if l > num_perm:
            raise ValueError("l cannot be greater than num_perm")
        self.l = l
        self.k = int(num_perm / l)
        self.hashtables = [defaultdict(list) for _ in range(self.l)]
        self.hashranges = [(i * self.k, (i + 1) * self.k)
                           for i in range(self.l)]
        self.keys = dict()
        self.sorted_hashtables = [[] for _ in range(self.l)]
        self._minhash_scheme = None

    def add(self, key: Hashable, minhash: MinHash) -> None:
        """Add a unique key, together
        with a MinHash (or weighted MinHash) of the set referenced by the key.

        Note:
            The key won't be searchbale until the
            :meth:`index` method is called.

        Args:
            key (Hashable): The unique identifier of the set.
            minhash (MinHash): The MinHash of the set.

        """
        if len(minhash) < self.k * self.l:
            raise ValueError("The num_perm of MinHash out of range")
        self._minhash_scheme = _check_scheme_consistency(
            getattr(self, "_minhash_scheme", None), minhash)
        if key in self.keys:
            raise ValueError("The given key has already been added")
        self.keys[key] = [self._H(minhash.hashvalues[start:end])
                          for start, end in self.hashranges]
        for H, hashtable in zip(self.keys[key], self.hashtables):
            hashtable[H].append(key)

    def index(self) -> None:
        pass

    def _query(self, minhash, r, b):
        pass

    def query(self, minhash: MinHash, k: int) -> list[Hashable]:
        pass

    def get_minhash_hashvalues(self, key: Hashable) -> np.ndarray:
        pass

    def _binary_search(self, n, func):
        pass

    def is_empty(self) -> bool:
        pass

    def _H(self, hs):
        return bytes(hs.byteswap().data)

    def __contains__(self, key: Hashable) -> bool:
        """Returns:
        bool: True only if the key has been added to the index.

        """
        return key in self.keys
