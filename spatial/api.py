"""Installed profiles for one simultaneous snapshot. NaN marks unavailable input."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import codecs
from .geometry import affine, dictionary, geography, project

Array = NDArray[np.float64]
BUDGETS = (1, 4, 8, 16)


# 00 is reserved for untyped legacy packets. 11 is unassigned.
FOURIER = 0x4000
LLOYD = 0x8000


def _identifier(family: int, tag: int) -> int:
    if type(tag) is not int or not 0 <= tag < 1 << 14:
        raise ValueError("profile tag must be an integer in [0, 16383]")
    return family | tag


def _check_header(message: bytes, expected: bytes) -> None:
    if not isinstance(message, bytes) or len(message) < 2:
        raise ValueError("missing header")
    if (message[1] ^ expected[1]) & 0xC0:
        raise ValueError("wrong or unknown codec family")
    if message[:2] != expected:
        raise ValueError("wrong profile")


def _real(x: ArrayLike) -> Array:
    a = np.asarray(x)
    if a.dtype.kind not in "iuf":
        raise ValueError("real numeric input required")
    with np.errstate(over="ignore"):
        return a.astype(float, copy=False)


def _table(x: ArrayLike) -> np.ndarray:
    a = _real(x)
    if not np.isfinite(a).all() or (np.abs(a) > float(np.finfo(np.float32).max)).any():
        raise ValueError("profile must fit float32")
    return a.astype("<f4")


def points(x: ArrayLike) -> Array:
    a = _real(x)
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or not len(a)
        or not np.isfinite(a).all()
        or (np.abs(a) > 1e6).any()
    ):
        raise ValueError("expected finite rows of east km, north km, height m")
    return a


def observation(v: ArrayLike, n: int) -> Array:
    a = _real(v)
    if a.shape != (n,) or not np.isfinite(a).any() or np.isinf(a).any():
        raise ValueError("invalid snapshot")
    valid = a[np.isfinite(a)]
    if valid.min() < -50 or valid.max() > 55:
        raise ValueError("temperature outside [-50, 55] Celsius")
    codecs.ticks(valid)
    return a


def basis(x: Array) -> Array:
    return np.column_stack([affine(x), dictionary(x, x, "fourier", 100)])


class Fourier:
    """C43 with a fixed int8 scale per column and a two-byte session identifier."""

    def __init__(self, x: ArrayLike, scale: ArrayLike, tag: int = 0):
        self.x = points(x).copy()
        self.scale = _table(scale)
        self.tag = _identifier(FOURIER, tag).to_bytes(2, "little")
        if (
            len(self.x) != 43
            or self.scale.shape != (16,)
            or not np.isfinite(self.scale).all()
            or self.scale.min() <= 0
        ):
            raise ValueError("profile")

    def encode(self, v: ArrayLike, k: int = 16) -> bytes:
        if type(k) is not int or k not in BUDGETS:
            raise ValueError("budget")
        a = observation(v, 43)
        mask = np.isfinite(a)
        projection, _ = project(basis(self.x[mask]))
        # Keep the full reduction shape even for a short request.
        z = projection @ a[mask]
        payload, _ = codecs.encode(z[:k], "i8", self.scale)
        return self.tag + np.packbits(mask).tobytes() + payload.tobytes()

    def decode(self, message: bytes, q: ArrayLike) -> Array:
        _check_header(message, self.tag)
        k = len(message) - 8
        if k not in BUDGETS or message[7] & 31:
            raise ValueError("framing")
        mask = np.unpackbits(np.frombuffer(message, "u1", 6, 2))[:43].astype(bool)
        if not mask.any() or 128 in message[8:]:
            raise ValueError("invalid code")
        _, lower = project(basis(self.x[mask]))
        z = codecs.decode(np.frombuffer(message, "u1", offset=8), "i8", self.scale, k)
        return np.linalg.solve(lower, basis(points(q)).T).T[:, :k] @ z


class Lloyd:
    """C40 in the supplied selection order. Three bits per slot, including missing slots."""

    def __init__(self, x: ArrayLike, levels: ArrayLike, tag: int = 0):
        self.x = points(x).copy()
        t = _table(levels).astype(float)
        if (
            len(self.x) != 40
            or t.shape != (8,)
            or not np.isfinite(t).all()
            or min(np.diff(t)) <= 0
        ):
            raise ValueError("profile")
        self.codec = codecs.Direct(self.x, 3, t, _identifier(LLOYD, tag))

    def encode(self, v: ArrayLike) -> bytes:
        return self.codec.encode(observation(v, 40))

    def decode(self, message: bytes, q: ArrayLike) -> Array:
        _check_header(message, self.codec.tag)
        mask, reference, codes = self.codec.fields(message)
        if not -50 <= reference <= 55 or codes[~mask].any():
            raise ValueError("invalid Lloyd reference or missing-slot code")
        v = self.codec.restore(mask, reference, codes)
        return geography(self.x[mask], points(q), v[None, mask], 200, 0.0)["reskr"][0]


class FourierBasis:
    """Adapter for the frozen grouped matrix path."""

    residual = False

    def __call__(self, x: Array) -> Array:
        return basis(x)


def batch_fourier(
    x: ArrayLike, rows: ArrayLike, q: ArrayLike, scale: ArrayLike, k: int = 16
) -> tuple[np.ndarray, Array]:
    """Return coefficient bytes (without framing) and predictions using grouped reductions."""
    from .batch import codes, maps, reconstruct

    profile = Fourier(x, scale)
    v = _real(rows)
    if type(k) is not int or k not in BUDGETS or v.ndim != 2 or len(v) == 0:
        raise ValueError("batch")
    for row in v:
        observation(row, 43)
    model = FourierBasis()
    mem, ops = codes(model, profile.x, v)
    lookup = maps(model, points(q), ops)
    wire, _ = codecs.encode(mem[:, :k], "i8", profile.scale)
    return wire, reconstruct(codecs.decode(wire, "i8", profile.scale, k), lookup, k)
