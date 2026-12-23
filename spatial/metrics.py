import calendar

import numpy as np


def cells(year, h, bins, e):
    h = np.asarray(h)
    if (
        h.dtype.kind not in "iu"
        or h.ndim != 1
        or not h.size
        or h[0] < 0
        or h[-1] >= 24 * (365 + calendar.isleap(year))
        or (h[1:] <= h[:-1]).any()
    ):
        raise ValueError("UTC index")
    if e.shape != (len(h), len(bins)) or np.isinf(e).any():
        raise ValueError("support")
    labels, idx = np.unique(bins, axis=0, return_inverse=True)
    mask = np.isfinite(e)
    code = (idx[None, :] * 53 + h[:, None] // 168)[mask]
    n = np.bincount(code, minlength=len(labels) * 53)
    v = np.bincount(code, weights=e[mask], minlength=n.size)
    return np.divide(v, n, where=n > 0, out=np.full_like(n, np.nan, dtype=float)).reshape(
        -1, 53
    )


def uncertainty(a, b):
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        raise ValueError("unpaired")
    d = a - b
    d = d[np.isfinite(d).any(1)]
    s = len(d)
    if s < 2:
        return dict(decision="indeterminate", blocks=s)
    est = float(np.nanmean(d))
    leave = [float(np.nanmean(np.delete(d, i, 0))) for i in range(s)]
    enough = bool((np.isfinite(d).sum(1) >= 26).all() and np.isfinite(d).any(0).sum() >= 40)
    bands = {}
    for span in (1, 2, 4):
        rng = np.random.default_rng(11)
        g = np.pad(d, ((0, 0), (0, -53 % span)), constant_values=np.nan).reshape(s, -1, span)
        t = g.shape[1]
        draws = []
        for _ in range(5000):
            sample = g[rng.integers(s, size=(s, 1)), rng.integers(t, size=t)]
            if np.isfinite(sample).any():
                draws.append(np.nanmean(sample))
        enough &= len(draws) >= 4950
        if not draws:
            return dict(decision="indeterminate", blocks=s)
        r = float(np.quantile(abs(np.array(draws) - est), 0.95))
        bands[str(span)] = [est - r, est + r]
    checks = leave + sum(bands.values(), [])
    decision = "indeterminate"
    if enough and s >= 5:
        if max(checks) < 0:
            decision = "Fourier"
        if min(checks) > 0:
            decision = "C40"
    return dict(
        delta=est,
        bands=bands,
        leave=leave,
        by_cell=np.nanmean(d, 1).tolist(),
        without_last=float(np.nanmean(d[:, :52])) if np.isfinite(d[:, :52]).any() else None,
        blocks=s,
        decision=decision,
    )


def distribution(a):
    v = np.abs(a[np.isfinite(a)])
    if not len(v):
        return None
    return [
        int(len(v)),
        float(v.mean()),
        *np.percentile(v, [50, 90, 95, 99, 100]).tolist(),
    ]


def score(year, h, bins, z, p, ref, flags):
    if (
        not np.isfinite(p).all()
        or not np.isfinite(ref).all()
        or p.shape != z.shape
        or ref.shape != z.shape
    ):
        raise ValueError("prediction")
    left, right = np.triu_indices(len(bins), 1)
    same = np.all(bins[left] == bins[right], axis=1)
    i, j = left[same], right[same]

    def metrics(e):
        m = cells(year, h, bins, abs(e))
        c = e[:, i] - e[:, j]
        return dict(
            mae=float(np.nanmean(m)),
            rmse=float(np.sqrt(np.nanmean(cells(year, h, bins, e**2)))),
            error=distribution(e),
            contrast=distribution(c),
            contrast_rmse=float(np.sqrt(np.nanmean(c * c))) if np.isfinite(c).any() else None,
            strata={
                name: distribution(e[np.broadcast_to(mask, e.shape)])
                for name, mask in flags.items()
            },
        ), m

    physical, m = metrics(p - z)
    raw, _ = metrics(ref - z)
    distortion, _ = metrics(np.where(np.isfinite(z), p - ref, np.nan))
    return dict(
        physical=physical,
        lossless=raw,
        perturbation=distortion,
        penalty=physical["mae"] - raw["mae"],
    ), m
