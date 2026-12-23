"""Local smoke benchmark with synthetic missingness. No historical data access."""

import numpy as np

from demo import fixture
from spatial.api import basis
from spatial.timing import stages


def main() -> None:
    fourier, lloyd, v, idx = fixture()
    rng = np.random.default_rng(23)
    rows = np.tile(v, (128, 1))
    rows[::5, 0] = np.nan
    q = rng.uniform([-100, -100, 0], [100, 100, 200], (64, 3))
    print("Synthetic CPU | 64 queries | cumulative p50 and p95 in microseconds")
    for mode in ("fixed", "mixed", "new"):
        for kind, full in (
            ("fourier", True),
            ("fast", True),
            ("fourier", False),
            ("planes", False),
        ):
            latent = kind == "fourier"
            x = fourier.x if latent else lloyd.x
            result = stages(
                x,
                rows if latent else rows[:, idx],
                q,
                lloyd.codec,
                basis,
                fourier.scale,
                kind,
                full,
                mode,
            )
            print(
                mode,
                kind,
                "once" if full else "steps",
                [
                    (int(b), *np.round(t[0], 2).tolist())
                    for b, t in zip(result["bytes"], result["us"])
                ],
            )


if __name__ == "__main__":
    main()
