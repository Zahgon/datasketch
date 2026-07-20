
import struct

import numpy as np

from datasketch.minhash import _SCHEME_CODES, _SCHEME_CODES_INV, _SCHEME_LEGACY, _VALID_SCHEMES


class bBitMinHash:

    __slots__ = ("b", "hashvalues", "r", "scheme", "seed")

    _serial_fmt_params = "<qBdi"
    _serial_fmt_block = "Q"

    def __init__(self, minhash, b=1, r=0.0):
        """Initialize a b-bit MinHash given an existing full MinHash
        object and parameter b - the number of bits to store for
        each minimum hashed values in the MinHash object.
        """
        b = int(b)
        r = float(r)
        if b > 32 or b < 0:
            raise ValueError("b must be an integer in [0, 32]")
        if r > 1.0:
            raise ValueError("r must be a float in [0.0, 1.0]")
        bmask = (1 << b) - 1
        self.hashvalues = np.bitwise_and(minhash.hashvalues, bmask).astype(np.uint32)
        self.seed = minhash.seed
        self.scheme = minhash.scheme
        if self.scheme not in _VALID_SCHEMES:
            raise ValueError("scheme must be one of %s, got %r" % (", ".join(_VALID_SCHEMES), self.scheme))
        self.b = b
        self.r = r

    def __eq__(self, other):
        """Check for full equality of two b-bit MinHash objects."""
        return (
            type(self) is type(other)
            and self.scheme == other.scheme
            and self.seed == other.seed
            and self.b == other.b
            and self.r == other.r
            and np.array_equal(self.hashvalues, other.hashvalues)
        )

    def jaccard(self, other):
        pass

    def bytesize(self):
        pass

    def _params_fmt(self):
        pass

    def __getstate__(self):
        """Called when pickling the b-bit MinHash object.
        Returns a bytearray which will then be pickled.
        """
        slot_size, n, num_blocks, total = self._bytesize()
        buffer = bytearray(total)
        blocks = np.zeros((num_blocks,), dtype=np.uint64)
        for i in range(num_blocks):
            start = i * n
            hvs = self.hashvalues[start : start + n]
            for j, hv in enumerate(hvs):
                blocks[i] = int(blocks[i]) | (int(hv) << (n - 1 - j) * slot_size)
        fmt = self._params_fmt() + "%d%s" % (num_blocks, self._serial_fmt_block)
        if self.scheme == _SCHEME_LEGACY:
            struct.pack_into(fmt, buffer, 0, self.seed, self.b, self.r, self.hashvalues.size, *blocks)
        else:
            struct.pack_into(
                fmt, buffer, 0, self.seed, self.b, self.r, -self.hashvalues.size, _SCHEME_CODES[self.scheme], *blocks
            )
        return buffer

    def __setstate__(self, buf):
        """Called when unpickling the b-bit MinHash object.
        Initialize the object with data in the buffer.
        """
        try:
            self.seed, self.b, self.r, num_perm = struct.unpack_from(self._serial_fmt_params, buf, 0)
        except TypeError:
            buf = memoryview(buf)
            self.seed, self.b, self.r, num_perm = struct.unpack_from(self._serial_fmt_params, buf, 0)
        offset = struct.calcsize(self._serial_fmt_params)
        if num_perm >= 0:
            self.scheme = _SCHEME_LEGACY
        else:
            num_perm = -num_perm
            (scheme_code,) = struct.unpack_from("<B", buf, offset)
            if scheme_code not in _SCHEME_CODES_INV:
                raise ValueError("Unknown permutation scheme code: %d" % scheme_code)
            self.scheme = _SCHEME_CODES_INV[scheme_code]
            offset += 1
        self.hashvalues = np.zeros((num_perm,), dtype=np.uint32)
        slot_size, n, num_blocks, _total = self._bytesize()
        fmt = "%d%s" % (num_blocks, self._serial_fmt_block)
        try:
            blocks = struct.unpack_from(fmt, buf, offset)
        except TypeError:
            blocks = struct.unpack_from(fmt, memoryview(buf), offset)
        mask = (1 << slot_size) - 1
        for i in range(num_blocks):
            start = i * n
            for j, _ in enumerate(self.hashvalues[start : start + n]):
                hv = (blocks[i] >> (n - 1 - j) * slot_size) & mask
                self.hashvalues[start + j] = np.uint32(hv)

    def _calc_a(self, r, b):
        pass

    def _calc_c(self, a1, a2, r1, r2):
        pass

    def _find_slot_size(self, b):
        pass

    def _bytesize(self):
        pass
