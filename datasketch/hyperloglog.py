from __future__ import annotations

import copy
import struct
import warnings
from typing import Callable, Optional

import numpy as np

try:
    from .hyperloglog_const import _bias, _raw_estimate, _thresholds
except ImportError:
    from hyperloglog_const import _bias, _raw_estimate, _thresholds

from datasketch.hashfunc import sha1_hash32, sha1_hash64

_bit_length = lambda bits: bits.bit_length()
if not hasattr(int, "bit_length"):
    _bit_length = lambda bits: len(bin(bits)) - 2 if bits > 0 else 0


class HyperLogLog:

    __slots__ = ("alpha", "hashfunc", "m", "max_rank", "p", "reg")

    _hash_range_bit = 32
    _hash_range_byte = 4

    def _get_alpha(self, p):
        if not (4 <= p <= 16):
            raise ValueError("p=%d should be in range [4 : 16]" % p)
        if p == 4:
            return 0.673
        if p == 5:
            return 0.697
        if p == 6:
            return 0.709
        return 0.7213 / (1.0 + 1.079 / (1 << p))

    def __init__(
        self,
        p: int = 8,
        reg: Optional[np.ndarray] = None,
        hashfunc: Callable = sha1_hash32,
        hashobj: Optional[object] = None,  # Deprecated
    ):
        if reg is None:
            self.p = p
            self.m = 1 << p
            self.reg = np.zeros((self.m,), dtype=np.int8)
        else:
            if not isinstance(reg, np.ndarray):
                raise ValueError("The imported register must be a numpy.ndarray.")
            self.m = reg.size
            self.p = _bit_length(self.m) - 1
            if 1 << self.p != self.m:
                raise ValueError(
                    "The imported register has \
                    incorrect size. Expect a power of 2."
                )
            self.reg = reg
        if not callable(hashfunc):
            raise ValueError("The hashfunc must be a callable.")
        if hashobj is not None:
            warnings.warn("hashobj is deprecated, use hashfunc instead.", DeprecationWarning, stacklevel=2)
        self.hashfunc = hashfunc
        self.alpha = self._get_alpha(self.p)
        self.max_rank = self._hash_range_bit - self.p

    def update(self, b) -> None:
        """Update the HyperLogLog with a new data value in bytes.
        The value will be hashed using the hash function specified by
        the `hashfunc` argument in the constructor.

        Args:
            b: The value to be hashed using the hash function specified.

        Example:
            To update with a new string value (using the default SHA1 hash
            function, which requires bytes as input):

            .. code-block:: python

                hll = HyperLogLog()
                hll.update("new value".encode("utf-8"))

            We can also use a different hash function, for example, `pyfarmhash`:

            .. code-block:: python

                import farmhash


                def _hash_32(b):
                    return farmhash.hash32(b)


                hll = HyperLogLog(hashfunc=_hash_32)
                hll.update("new value")

        """
        hv = self.hashfunc(b)
        reg_index = hv & (self.m - 1)
        bits = hv >> self.p
        self.reg[reg_index] = max(self.reg[reg_index], self._get_rank(bits))

    def count(self) -> float:
        pass

    def merge(self, other: HyperLogLog) -> None:
        pass

    def digest(self) -> np.ndarray:
        """Returns:
        numpy.array: The current internal state.

        """
        return copy.copy(self.reg)

    def copy(self) -> HyperLogLog:
        """Create a copy of the current HyperLogLog by exporting its state.

        Returns:
            HyperLogLog: A copy of the current HyperLogLog.

        """
        return self.__class__(reg=self.digest(), hashfunc=self.hashfunc)

    def is_empty(self) -> bool:
        pass

    def clear(self) -> None:
        """Reset the current HyperLogLog to empty."""
        self.reg = np.zeros((self.m,), dtype=np.int8)

    def __len__(self) -> int:
        """Returns:
        int: Get the size of the HyperLogLog as the size of
            `reg`.

        """
        return len(self.reg)

    def __eq__(self, other: HyperLogLog) -> bool:
        """Check equivalence between two HyperLogLogs.

        Args:
            other (HyperLogLog):

        Returns:
            bool: True if both have the same internal state.

        """
        return (
            type(self) is type(other)
            and self.p == other.p
            and self.m == other.m
            and np.array_equal(self.reg, other.reg)
        )

    def _get_rank(self, bits):
        rank = self.max_rank - _bit_length(bits) + 1
        if rank <= 0:
            raise ValueError(
                "Hash value overflow, maximum size is %d\
                    bits"
                % self.max_rank
            )
        return rank

    def _linearcounting(self, num_zero):
        pass

    def _largerange_correction(self, e):
        pass

    @classmethod
    def union(cls, *hyperloglogs: HyperLogLog) -> HyperLogLog:
        pass

    def bytesize(self) -> int:
        pass

    def serialize(self, buf):
        pass

    @classmethod
    def deserialize(cls, buf):
        pass

    def __getstate__(self):
        buf = bytearray(self.bytesize())
        self.serialize(buf)
        return buf

    def __setstate__(self, buf):
        size = struct.calcsize("B")
        try:
            p = struct.unpack_from("B", buf, 0)[0]
        except TypeError:
            p = struct.unpack_from("B", memoryview(buf), 0)[0]
        self.__init__(p=p)
        offset = size
        try:
            self.reg = np.array(struct.unpack_from("%dB" % self.m, buf, offset), dtype=np.int8)
        except TypeError:
            self.reg = np.array(struct.unpack_from("%dB" % self.m, memoryview(buf), offset), dtype=np.int8)


class HyperLogLogPlusPlus(HyperLogLog):

    _hash_range_bit = 64
    _hash_range_byte = 8

    def __init__(
        self,
        p: int = 8,
        reg: Optional[np.ndarray] = None,
        hashfunc: Callable = sha1_hash64,
        hashobj: Optional[object] = None,
    ):
        super(HyperLogLogPlusPlus, self).__init__(p=p, reg=reg, hashfunc=hashfunc, hashobj=hashobj)

    def _get_threshold(self, p):
        pass

    def _estimate_bias(self, e, p):
        pass

    def count(self) -> float:
        pass
