"""Synthetic example. Run from the repository root with only NumPy installed."""

import json
from pathlib import Path

import numpy as np

from spatial import Fourier, Lloyd
from spatial.selection import orders


def temperature(x: np.ndarray) -> np.ndarray:
    east, north, h = x.T
    return 12 + 3 * np.sin(east / 90) + north / 85 - 0.006 * h


def synthetic_snapshot() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    x = rng.uniform([-180, -140, 0], [150, 140, 270], (43, 3))
    v = temperature(x).round(1)
    v[[1, 7, 18]] = np.nan
    return x, v


def fixture():
    x, v = synthetic_snapshot()
    idx = orders(x)["design"][:40]
    profiles = json.loads((Path(__file__).parent / "results/profiles.json").read_text())
    return (
        Fourier(x, profiles["scale"]["fourier"]),
        Lloyd(x[idx], profiles["direct"]["40"]["levels"]),
        v,
        idx,
    )


def main() -> None:
    fourier, lloyd, v, idx = fixture()
    full = fourier.encode(v)
    direct = lloyd.encode(v[idx])
    assert len(full) == len(direct) == 24
    # The receiver supplies new locations after both messages are complete.
    q = np.array([[12, 45, 80], [-70, 18, 30], [88, -11, 140]])
    print("Synthetic only | installed bytes | three-query MAE (°C)")
    for k in (1, 4, 8, 16):
        prefix = full[: 8 + k]
        assert prefix == fourier.encode(v, k)
        print(
            f"Fourier K{k:<2} {len(prefix):3} {np.mean(abs(fourier.decode(prefix, q) - temperature(q))):8.4f}"
        )
    print(
        f"Lloyd C40   {len(direct):3} {np.mean(abs(lloyd.decode(direct, q) - temperature(q))):8.4f}"
    )


if __name__ == "__main__":
    main()
