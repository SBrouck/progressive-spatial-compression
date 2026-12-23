"""Installed profiles for one simultaneous snapshot. NaN marks unavailable input."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import codecs
from .geometry import affine, dictionary, geography, project

Array = NDArray[np.float64]
BUDGETS = (1, 4, 8, 16)


def points(x: ArrayLike) -> Array:
    a = np.asarray(x, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or not len(a) or not np.isfinite(a).all():
        raise ValueError("expected finite rows of east km, north km, height m")
    return a


def observation(v: ArrayLike, n: int) -> Array:
    a = np.asarray(v, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).any() or np.isinf(a).any():
        raise ValueError("invalid snapshot")
    codecs.ticks(a[np.isfinite(a)])
    return a


def basis(x: Array) -> Array:
    return np.column_stack([affine(x), dictionary(x, x, "fourier", 100)])


class Fourier:
    """C43 with a fixed int8 scale per column and a two-byte session identifier."""

    def __init__(self, x: ArrayLike, scale: ArrayLike, tag: int = 0):
        self.x = points(x).copy()
        self.scale = np.array(scale, dtype="<f4")
        self.tag = tag.to_bytes(2, "little")
        if (
            len(self.x) != 43
            or self.scale.shape != (16,)
            or not np.isfinite(self.scale).all()
            or self.scale.min() <= 0
        ):
            raise ValueError("profile")

    def encode(self, v: ArrayLike, k: int = 16) -> bytes:
        if k not in BUDGETS:
            raise ValueError("budget")
        a = observation(v, 43)
        mask = np.isfinite(a)
        projection, _ = project(basis(self.x[mask]))
        # Keep the full reduction shape even for a short request.
        z = projection @ a[mask]
        payload, _ = codecs.encode(z[:k], "i8", self.scale)
        return self.tag + np.packbits(mask).tobytes() + payload.tobytes()

    def decode(self, message: bytes, q: ArrayLike) -> Array:
        k = len(message) - 8
        if k not in BUDGETS or message[:2] != self.tag or message[7] & 31:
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
        t = np.array(levels, dtype="<f4").astype(float)
        if (
            len(self.x) != 40
            or t.shape != (8,)
            or not np.isfinite(t).all()
            or min(np.diff(t)) <= 0
        ):
            raise ValueError("profile")
        self.codec = codecs.Direct(self.x, 3, t, tag)

    def encode(self, v: ArrayLike) -> bytes:
        return self.codec.encode(observation(v, 40))

    def decode(self, message: bytes, q: ArrayLike) -> Array:
        v = self.codec.decode(message)
        mask = np.isfinite(v)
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
    v = np.asarray(rows, dtype=float)
    if k not in BUDGETS or v.ndim != 2 or len(v) == 0:
        raise ValueError("batch")
    for row in v:
        observation(row, 43)
    model = FourierBasis()
    mem, ops = codes(model, profile.x, v)
    lookup = maps(model, points(q), ops)
    wire, _ = codecs.encode(mem[:, :k], "i8", profile.scale)
    return wire, reconstruct(codecs.decode(wire, "i8", profile.scale, k), lookup, k)
