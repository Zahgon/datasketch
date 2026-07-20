from __future__ import annotations

import struct
from collections.abc import Iterable
from typing import Optional

import numpy as np

from datasketch.minhash import (
    _SCHEME_AFFINE32,
    _SCHEME_AFFINE64,
    _SCHEME_CODES,
    _SCHEME_CODES_INV,
    _SCHEME_LEGACY,
    _VALID_SCHEMES,
    MinHash,
)

_SCHEME_VALUE_FMTS = {
    _SCHEME_LEGACY: "I",
    _SCHEME_AFFINE32: "I",
    _SCHEME_AFFINE64: "Q",
}


class LeanMinHash(MinHash):

    __slots__ = ("hashvalues", "scheme", "seed")

    def _initialize_slots(self, seed, hashvalues, scheme=_SCHEME_LEGACY):
        """Initialize the slots of the LeanMinHash.

        Args:
            seed (int): The random seed controls the set of random
                permutation functions generated for this LeanMinHash.
            hashvalues (Iterable): The hash values is the internal state of the LeanMinHash.
            scheme (str): The permutation scheme of the hash values.

        """
        if scheme not in _VALID_SCHEMES:
            raise ValueError("scheme must be one of %s, got %r" % (", ".join(_VALID_SCHEMES), scheme))
        self.seed = seed
        self.scheme = scheme
        self.hashvalues = self._parse_hashvalues(hashvalues)
        if scheme != _SCHEME_LEGACY and len(self.hashvalues) == 0:
            raise ValueError("hashvalues must not be empty")

    def __init__(
        self,
        minhash: MinHash = None,
        seed: Optional[int] = None,
        hashvalues: Optional[Iterable] = None,
        scheme: Optional[str] = None,
    ):
        if minhash is not None:
            if scheme is not None and scheme != minhash.scheme:
                raise ValueError(
                    "scheme %r conflicts with the scheme %r of the given MinHash" % (scheme, minhash.scheme)
                )
            self._initialize_slots(minhash.seed, minhash.hashvalues, minhash.scheme)
        elif hashvalues is not None and seed is not None:
            if scheme is None:
                raise ValueError(
                    "scheme must be specified explicitly when initializing from existing "
                    "hash values: pass the scheme of the MinHash they came from, or "
                    "scheme='legacy' for hash values created by datasketch before 2.0.0."
                )
            self._initialize_slots(seed, hashvalues, scheme)
        else:
            raise ValueError(
                "Init parameters cannot be None: make sure to set either minhash or both of hash values and seed"
            )

    def update(self, b) -> None:
        """Not available on a LeanMinHash.
        Calling it raises a TypeError.
        """
        raise TypeError("Cannot update a LeanMinHash")

    def copy(self) -> LeanMinHash:
        lmh = object.__new__(LeanMinHash)
        lmh._initialize_slots(self.seed, self.hashvalues, self.scheme)
        return lmh

    def _value_fmt(self) -> str:
        pass

    def bytesize(self, byteorder="@") -> int:
        pass

    def serialize(self, buf, byteorder="@") -> None:
        pass

    @classmethod
    def deserialize(cls, buf, byteorder="@") -> LeanMinHash:
        pass

    def __getstate__(self):
        buf = bytearray(self.bytesize())
        if self.scheme == _SCHEME_LEGACY:
            fmt = "qi%dI" % len(self)
            struct.pack_into(fmt, buf, 0, self.seed, len(self), *self.hashvalues)
        else:
            fmt = "qiB%d%s" % (len(self), self._value_fmt())
            struct.pack_into(fmt, buf, 0, self.seed, -len(self), _SCHEME_CODES[self.scheme], *self.hashvalues)
        return buf

    def __setstate__(self, buf):
        try:
            seed, num_perm = struct.unpack_from("qi", buf, 0)
        except TypeError:
            buf = memoryview(buf)
            seed, num_perm = struct.unpack_from("qi", buf, 0)
        if num_perm >= 0:
            scheme = _SCHEME_LEGACY
            offset = struct.calcsize("qi")
        else:
            num_perm = -num_perm
            (scheme_code,) = struct.unpack_from("B", buf, struct.calcsize("qi"))
            if scheme_code not in _SCHEME_CODES_INV:
                raise ValueError("Unknown permutation scheme code: %d" % scheme_code)
            scheme = _SCHEME_CODES_INV[scheme_code]
            offset = struct.calcsize("qiB0%s" % _SCHEME_VALUE_FMTS[scheme])
        hashvalues = struct.unpack_from("%d%s" % (num_perm, _SCHEME_VALUE_FMTS[scheme]), buf, offset)
        self._initialize_slots(seed, hashvalues, scheme)

    def __hash__(self) -> int:
        return hash((self.scheme, self.seed, tuple(self.hashvalues)))

    @classmethod
    def union(cls, *lmhs: LeanMinHash) -> LeanMinHash:
        pass
