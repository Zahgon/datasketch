from __future__ import annotations

import copy
import warnings
from collections.abc import Generator, Iterable
from typing import TYPE_CHECKING, Callable, Optional, Union

try:
    from typing import Literal  # py3.8+; if older, you can fallback to typing_extensions
except ImportError:
    from typing_extensions import Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

try:
    import cupy as cp
except ImportError:
    cp = None

from datasketch.hashfunc import sha1_hash32, sha1_hash64

hashvalue_byte_size = len(bytes(np.int64(42).data))

_mersenne_prime = np.uint64((1 << 61) - 1)
_max_hash = np.uint64((1 << 32) - 1)
_hash_range = 1 << 32

_SCHEME_LEGACY = "legacy"
_SCHEME_AFFINE32 = "affine32"
_SCHEME_AFFINE64 = "affine64"
_VALID_SCHEMES = (_SCHEME_AFFINE32, _SCHEME_AFFINE64, _SCHEME_LEGACY)

_SCHEME_DTYPES = {
    _SCHEME_LEGACY: np.uint64,
    _SCHEME_AFFINE32: np.uint32,
    _SCHEME_AFFINE64: np.uint64,
}
_SCHEME_MAX_HASHES = {
    _SCHEME_LEGACY: _max_hash,
    _SCHEME_AFFINE32: np.uint32((1 << 32) - 1),
    _SCHEME_AFFINE64: np.uint64((1 << 64) - 1),
}
_SCHEME_WIDTHS = {
    _SCHEME_AFFINE32: 32,
    _SCHEME_AFFINE64: 64,
}

_SCHEME_CODES = {
    _SCHEME_AFFINE32: 1,
    _SCHEME_AFFINE64: 2,
}
_SCHEME_CODES_INV = {code: scheme for scheme, code in _SCHEME_CODES.items()}

_FMIX_CONSTANTS = {
    32: (np.uint32(16), np.uint32(0x85EBCA6B), np.uint32(13), np.uint32(0xC2B2AE35), np.uint32(16)),
    64: (np.uint64(33), np.uint64(0xFF51AFD7ED558CCD), np.uint64(33), np.uint64(0xC4CEB9FE1A85EC53), np.uint64(33)),
}


def _fmix(hv, width: int):
    """Apply the MurmurHash3 finalizer, a fixed avalanching bijection on
    [0, 2^width).

    Used as a one-shot pre-mix so that structured or weakly hashed inputs
    (e.g. sequential integers with an identity hash function) are safe to
    feed to the affine permutations. Operates element-wise on numpy or cupy
    unsigned integer arrays; multiplication wraps around, which is the
    intended modulo 2^width arithmetic.

    """
    s1, m1, s2, m2, s3 = _FMIX_CONSTANTS[width]
    hv = hv ^ (hv >> s1)
    hv = hv * m1
    hv = hv ^ (hv >> s2)
    hv = hv * m2
    return hv ^ (hv >> s3)


def _check_scheme_consistency(known: Optional[str], minhash) -> Optional[str]:
    """Check the permutation scheme of a MinHash given to an LSH index
    against the scheme of the MinHash previously given to it, and return
    the scheme the index should remember.

    Hash values carry no trace of the scheme that produced them, so mixing
    schemes in one index silently returns wrong results instead of failing;
    this check makes it fail. Sketch types without a scheme attribute
    (WeightedMinHash) are exempt.
    """
    scheme = getattr(minhash, "scheme", None)
    if scheme is None:
        return known
    if known is None:
        return scheme
    if scheme != known:
        raise ValueError(
            "MinHash scheme %r does not match scheme %r of the MinHash previously given to this index" % (scheme, known)
        )
    return known


_GPU_OK_CACHE: Optional[bool] = None


def _gpu_available() -> bool:
    pass


class MinHash:

    def __init__(
        self,
        num_perm: int = 128,
        seed: int = 1,
        gpu_mode: Literal["disable", "detect", "always"] = "disable",
        hashfunc: Optional[Callable] = None,
        hashobj: Optional[object] = None,  # Deprecated.
        hashvalues: Optional[ArrayLike] = None,
        permutations: Optional[Union[tuple[ArrayLike, ArrayLike], ArrayLike]] = None,
        scheme: Optional[Literal["affine32", "affine64", "legacy"]] = None,
    ) -> None:
        if scheme is None:
            if hashvalues is not None or permutations is not None:
                raise ValueError(
                    "scheme must be specified explicitly when initializing from existing "
                    "hash values or permutations: pass the scheme of the MinHash they came "
                    "from, or scheme='legacy' for values created by datasketch before 2.0.0."
                )
            scheme = _SCHEME_AFFINE32
        elif scheme not in _VALID_SCHEMES:
            raise ValueError("scheme must be one of %s, got %r" % (", ".join(_VALID_SCHEMES), scheme))
        self.scheme = scheme
        if hashvalues is not None:
            num_perm = len(hashvalues)
        if num_perm < 1:
            raise ValueError("num_perm must be positive")
        if num_perm > _hash_range:
            raise ValueError(
                "Cannot have more than %d number of permutation functions"
                % _hash_range
            )
        self.seed = seed
        self.num_perm = num_perm
        if hashfunc is None:
            hashfunc = sha1_hash64 if scheme == _SCHEME_AFFINE64 else sha1_hash32
        if not callable(hashfunc):
            raise ValueError("The hashfunc must be a callable.")
        self.hashfunc = hashfunc
        if hashobj is not None:
            warnings.warn("hashobj is deprecated, use hashfunc instead.", DeprecationWarning, stacklevel=2)
        if hashvalues is not None:
            self.hashvalues = self._parse_hashvalues(hashvalues)
        else:
            self.hashvalues = self._init_hashvalues(num_perm)
        if permutations is not None:
            self.permutations = self._parse_permutations(permutations)
        else:
            self.permutations = self._init_permutations(num_perm)
        if len(self) != len(self.permutations[0]):
            raise ValueError("Numbers of hash values and permutations mismatch")

        self._gpu_mode: Literal["disable", "detect", "always"] = gpu_mode
        self._a_gpu = None
        self._b_gpu = None

    def _ensure_gpu_caches(self) -> None:
        pass

    def _init_hashvalues(self, num_perm: int) -> np.ndarray:
        if self.scheme == _SCHEME_LEGACY:
            return np.ones(num_perm, dtype=np.uint64) * _max_hash
        return np.full(num_perm, _SCHEME_MAX_HASHES[self.scheme], dtype=_SCHEME_DTYPES[self.scheme])

    def _init_permutations(self, num_perm: int) -> np.ndarray:
        gen = np.random.RandomState(self.seed)
        if self.scheme == _SCHEME_LEGACY:
            return np.array(
                [
                    (
                        gen.randint(1, _mersenne_prime, dtype=np.uint64),
                        gen.randint(0, _mersenne_prime, dtype=np.uint64),
                    )
                    for _ in range(num_perm)
                ],
                dtype=np.uint64,
            ).T
        width = _SCHEME_WIDTHS[self.scheme]
        dtype = _SCHEME_DTYPES[self.scheme]
        a = gen.randint(0, 1 << (width - 1), num_perm, dtype=dtype) * dtype(2) + dtype(1)
        b = gen.randint(0, 1 << width, num_perm, dtype=dtype)
        return np.array([a, b])

    def _to_scheme_array(self, values, what: str) -> np.ndarray:
        """Convert values to an array of the scheme's dtype without loss.

        Sequences of Python ints are converted with an explicit dtype: dtype
        inference would pick float64 when values above 2^63 are mixed with
        smaller ones, silently rounding 64-bit hash values.
        """
        if isinstance(values, np.ndarray):
            if (
                values.dtype.kind in "iu"
                and values.size
                and (int(values.max()) > int(_SCHEME_MAX_HASHES[self.scheme]) or int(values.min()) < 0)
            ):
                raise ValueError("%s out of range for scheme %r" % (what, self.scheme))
            return values.astype(_SCHEME_DTYPES[self.scheme])
        try:
            return np.array(values, dtype=_SCHEME_DTYPES[self.scheme])
        except OverflowError as err:
            raise ValueError("%s out of range for scheme %r: %s" % (what, self.scheme, err)) from err

    def _parse_hashvalues(self, hashvalues) -> np.ndarray:
        if self.scheme == _SCHEME_LEGACY:
            return np.array(hashvalues, dtype=np.uint64)
        return self._to_scheme_array(hashvalues, "hash values")

    def _parse_permutations(self, permutations):
        if self.scheme == _SCHEME_LEGACY:
            return permutations
        dtype = _SCHEME_DTYPES[self.scheme]
        if (
            isinstance(permutations, np.ndarray)
            and permutations.dtype == dtype
            and permutations.ndim == 2
            and permutations.shape[0] == 2
        ):
            parsed = permutations
        else:
            a = self._to_scheme_array(permutations[0], "permutation parameters")
            b = self._to_scheme_array(permutations[1], "permutation parameters")
            parsed = np.array([a, b])
        if np.any(parsed[0] & dtype(1) == 0):
            raise ValueError("all `a` permutation parameters must be odd for scheme %r" % self.scheme)
        return parsed

    def _hash_input_array(self, hvs) -> np.ndarray:
        """Convert hash function outputs to an array of the scheme's dtype,
        with a helpful error if a value does not fit the scheme width.
        """
        try:
            return np.array(hvs, dtype=_SCHEME_DTYPES[self.scheme])
        except OverflowError as err:
            raise ValueError(
                "hashfunc returned a value out of range for scheme %r: %s. "
                "Use a hash function matching the scheme width, or scheme='affine64' "
                "for 64-bit hash values." % (self.scheme, err)
            ) from err

    def update(self, b) -> None:
        """Update this MinHash with a new value.
        The value will be hashed using the hash function specified by
        the `hashfunc` argument in the constructor.

        Args:
            b: The value to be hashed using the hash function specified.

        Example:
            To update with a new string value (using the default SHA1 hash
            function, which requires bytes as input):

            .. code-block:: python

                minhash = Minhash()
                minhash.update("new value".encode("utf-8"))

            We can also use a different hash function, for example, `pyfarmhash`:

            .. code-block:: python

                import farmhash


                def _hash_32(b):
                    return farmhash.hash32(b)


                minhash = MinHash(hashfunc=_hash_32)
                minhash.update("new value")

        """
        hv = self.hashfunc(b)
        a, b = self.permutations
        if self.scheme == _SCHEME_LEGACY:
            phv = np.bitwise_and((a * hv + b) % _mersenne_prime, _max_hash)
        else:
            hv = _fmix(self._hash_input_array([hv]), _SCHEME_WIDTHS[self.scheme])
            phv = a * hv + b
        self.hashvalues = np.minimum(phv, self.hashvalues)

    def update_batch(self, b: Iterable) -> None:
        pass

    def jaccard(self, other: MinHash) -> float:
        pass

    def count(self) -> float:
        pass

    def merge(self, other: MinHash) -> None:
        pass

    def digest(self) -> np.ndarray:
        """Export the hash values, which is the internal state of the
        MinHash.

        Returns:
            numpy.ndarray: The hash values which is a Numpy array.

        """
        return copy.copy(self.hashvalues)

    def is_empty(self) -> bool:
        pass

    def clear(self) -> None:
        """Clear the current state of the MinHash.
        All hash values are reset.
        """
        self.hashvalues = self._init_hashvalues(len(self))

    def copy(self) -> MinHash:
        """Return a copy; preserves gpu_mode (rehydrates caches lazily)."""
        return MinHash(
            seed=self.seed,
            hashfunc=self.hashfunc,
            hashvalues=self.digest(),
            permutations=self.permutations,
            gpu_mode=self._gpu_mode,
            scheme=self.scheme,
        )

    def __len__(self) -> int:
        """Returns:
        int: The number of hash values.

        """
        return len(self.hashvalues)

    def __eq__(self, other: MinHash) -> bool:
        """Returns:
        bool: If their schemes, seeds and hash values are all equal then two are equivalent.

        """
        return (
            type(self) is type(other)
            and self.scheme == other.scheme
            and self.seed == other.seed
            and np.array_equal(self.hashvalues, other.hashvalues)
        )

    @classmethod
    def union(cls, *mhs: MinHash) -> MinHash:
        pass

    @classmethod
    def bulk(cls, b: Iterable, **minhash_kwargs) -> list[MinHash]:
        pass

    @classmethod
    def generator(cls, b: Iterable, **minhash_kwargs) -> Generator[MinHash, None, None]:
        pass

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_a_gpu"] = None
        state["_b_gpu"] = None
        return state

    def __setstate__(self, state):
        state.setdefault("scheme", _SCHEME_LEGACY)
        self.__dict__.update(state)

