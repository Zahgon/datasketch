from __future__ import annotations

import collections.abc
import copy
from typing import Union

import numpy as np
import scipy as sp


class WeightedMinHash:

    def __init__(self, seed: int, hashvalues: np.ndarray) -> None:
        self.seed = seed
        self.hashvalues = hashvalues

    def jaccard(self, other: WeightedMinHash) -> float:
        pass

    def digest(self) -> np.ndarray:
        """Export the hash values, which is the internal state of the
        weighted MinHash.

        Returns:
            numpy.ndarray: The hash values which is a Numpy array.

        """
        return copy.copy(self.hashvalues)

    def copy(self) -> WeightedMinHash:
        """Returns:
        WeightedMinHash: A copy of this weighted MinHash by exporting
        its state.

        """
        return WeightedMinHash(self.seed, self.digest())

    def __len__(self) -> int:
        """Returns:
        int: The number of hash values.

        """
        return len(self.hashvalues)

    def __eq__(self, other) -> bool:
        """Returns:
        bool: If their seeds and hash values are both equal then two
        are equivalent.

        """
        return (
            type(self) is type(other) and self.seed == other.seed and np.array_equal(self.hashvalues, other.hashvalues)
        )


class WeightedMinHashGenerator:

    def __init__(self, dim: int, sample_size: int = 128, seed: int = 1) -> None:
        self.dim = dim
        self.sample_size = sample_size
        self.seed = seed
        generator = np.random.RandomState(seed=seed)
        self.rs = generator.gamma(2, 1, (sample_size, dim)).astype(np.float32)
        self.ln_cs = np.log(generator.gamma(2, 1, (sample_size, dim))).astype(np.float32)
        self.betas = generator.uniform(0, 1, (sample_size, dim)).astype(np.float32)

    def minhash(self, v: np.ndarray) -> WeightedMinHash:
        """Create a new weighted MinHash given a weighted Jaccard vector.
        Each dimension is an integer
        frequency of the corresponding element in the multi-set represented
        by the vector.

        Args:
            v (numpy.ndarray): The Jaccard vector.

        Returns:
            WeightedMinHash: The weighted MinHash.

        """
        if not isinstance(v, collections.abc.Sized):
            raise TypeError("Input vector must be sized")
        if not len(v) == self.dim:
            raise ValueError("Input dimension mismatch, expecting %d" % self.dim)
        if not isinstance(v, np.ndarray):
            v = np.array(v, dtype=np.float32)
        elif v.dtype != np.float32:
            v = v.astype(np.float32)
        else:
            v = v.copy()
        v: np.ndarray = v
        hashvalues = np.zeros((self.sample_size, 2), dtype=int)
        vzeros = v == 0
        if vzeros.all():
            raise ValueError("Input is all zeros")
        v[vzeros] = np.nan
        vlog = np.log(v)
        for i in range(self.sample_size):
            t = np.floor((vlog / self.rs[i]) + self.betas[i])
            ln_y = (t - self.betas[i]) * self.rs[i]
            ln_a = self.ln_cs[i] - ln_y - self.rs[i]
            k = np.nanargmin(ln_a)
            hashvalues[i][0], hashvalues[i][1] = k, int(t[k])
        return WeightedMinHash(self.seed, hashvalues)

    def minhash_many(self, X: Union[sp.sparse.spmatrix, np.ndarray]) -> list[Union[WeightedMinHash, None]]:
        pass
