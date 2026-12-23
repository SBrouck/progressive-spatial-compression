import numpy as np


def distances(x, q):
    return np.linalg.norm(q[:, None, :2] - x[None, :, :2], axis=-1)


def order(x):
    # Input sorted by station ID.
    nearest = np.linalg.norm(x[:, :2] - x[:, :2].mean(0), axis=1)
    j = int(nearest.argmin())
    chosen = []
    d = np.full(len(x), np.inf)
    for _ in x:
        chosen.append(j)
        d = np.minimum(d, distances(x, x[[j]])[0])
        d[j] = -1
        j = int(d.argmax())
    return np.array(chosen)


def lapse(train, height):
    valid = np.isfinite(train)
    n = valid.sum(1)
    h = height - ((valid @ height) / n.clip(1))[:, None]
    den = (valid * h**2).sum()
    if not den:
        raise ValueError("unidentifiable elevation")
    return (np.nan_to_num(train) * h).sum() / den


def raw(x, y, q, beta):
    ok = np.isfinite(y)
    if not ok.any():
        raise ValueError("no observation")
    x, y = x[ok], y[ok]
    d = distances(x, q)
    w = 1 / np.maximum(d, 1e-8) ** 2
    w /= w.sum(1, keepdims=True)
    cov = np.exp(-distances(x, x) / 100) + 0.05 * np.eye(len(x))
    a = np.linalg.solve(cov, np.column_stack([y, np.ones(len(y))]))
    level = a[:, 0].sum() / a[:, 1].sum()
    return dict(
        mean=np.full(len(q), y.mean()),
        nearest=y[d.argmin(1)],
        idw=w @ y,
        elevation=w @ (y - beta * x[:, 2]) + beta * q[:, 2],
        ordinary=level + np.exp(-d / 100) @ (a[:, 0] - level * a[:, 1]),
    )


def features(x, anchors, family, k):
    if family == "radial":
        modes = np.exp(-0.5 * (distances(anchors[: k - 1], x) / 100) ** 2)
    elif family == "fourier":
        freq = np.array([(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2), (2, 1), (1, 2)])
        phase = 2 * np.pi * x[:, :2] @ freq.T / 700
        modes = np.stack([np.cos(phase), np.sin(phase)], -1).reshape(len(x), -1)
    elif family == "affine" and k == 4:
        modes = x / [300, 300, 300]
    else:
        raise ValueError(family)
    result = np.column_stack([np.ones(len(x)), modes[:, : k - 1]])
    if result.shape[1] != k:
        raise ValueError("short dictionary")
    return result


def affine(x):
    return np.column_stack([np.ones(len(x)), x / 300])


def dictionary(x, anchors, f, scale):
    if f == "fourier":
        return features(x, anchors, "fourier", 13)[:, 1:]
    return np.exp(
        -0.5 * (distances(anchors[:12], x) / np.repeat([scale, scale / 2], [4, 8])) ** 2
    )


def construct(x, anchors, f="residual", scale=100, r=1.0, k=16):
    a = affine(x)
    b = dictionary(x, anchors, f, scale)
    if f in ("joint", "fourier"):
        design = np.column_stack([a, b])
        gram = design.T @ design + np.diag([0] + [0.1] * 3 + [r] * b.shape[1])
        l = np.linalg.cholesky(gram)
        p = np.linalg.solve(l, design.T)
    else:
        la = np.linalg.cholesky(a.T @ a + np.diag([0, 0.1, 0.1, 0.1]))
        pa = np.linalg.solve(la, a.T)
        residual = np.eye(len(x)) - a @ np.linalg.solve(la.T, pa)
        reg = np.full(b.shape[1], float(r))
        if f == "adaptive":
            reg *= 1 + (distances(x, anchors[: len(reg)]).min(1) / 50) ** 2
        lb = np.linalg.cholesky(b.T @ b + np.diag(reg))
        p = np.vstack([pa, np.linalg.solve(lb, b.T) @ residual])
        l = np.zeros((len(p), len(p)))
        l[:4, :4], l[4:, 4:] = la, lb
    return p[:k], l[:k, :k]


def decoder(q, anchors, f, scale, l, k):
    basis = affine(q)
    if k > 4:
        basis = np.column_stack([basis, dictionary(q, anchors, f, scale)])
    return np.linalg.solve(l[:k, :k], basis[:, :k].T).T


def inside(x, q):
    # A query is outside iff its bearings fit in an open semicircle.
    diff = x[None, :, :2] - q[:, None, :2]
    angles = np.sort(np.arctan2(diff[:, :, 1], diff[:, :, 0]), axis=1)
    gaps = np.diff(np.column_stack([angles, angles[:, 0] + 2 * np.pi]), axis=1)
    return (gaps.max(1) <= np.pi + 1e-12) | (distances(x, q).min(1) == 0)


def krige(x, q, length):
    cov = np.exp(-distances(x, x) / length) + 0.05 * np.eye(len(x))
    inv = np.linalg.solve(cov, np.eye(len(x)))
    simple = np.exp(-distances(x, q) / length) @ inv
    return simple, simple + (1 - simple.sum(1, keepdims=True)) * inv.sum(0) / inv.sum()


def geography(x, q, v, length, beta):
    w, o = krige(x, q, length)
    a = affine(x)
    coef = np.linalg.solve(a.T @ a + np.diag([0, 0.1, 0.1, 0.1]), a.T @ v.T)
    trend = affine(q) @ coef
    adjusted = v - beta * x[:, 2]
    return {
        "ordinary": v @ o.T,
        "altkr": adjusted @ o.T + beta * q[:, 2],
        "reskr": (trend + w @ (v.T - a @ coef)).T,
    }


def project(a, residual=False):
    reg = np.diag(np.array([0] + [0.1] * 3 + [1.0] * 12, dtype=a.dtype))
    if not residual:
        l = np.linalg.cholesky(a.T @ a + reg)
        return np.linalg.solve(l, a.T), l
    b, u = a[:, :4], a[:, 4:]
    l = np.zeros_like(reg)
    la = l[:4, :4] = np.linalg.cholesky(b.T @ b + reg[:4, :4])
    lb = l[4:, 4:] = np.linalg.cholesky(u.T @ u + reg[4:, 4:])
    first = np.linalg.solve(la, b.T)
    remaining = np.eye(len(b), dtype=a.dtype) - b @ np.linalg.solve(la.T, first)
    return np.vstack([first, np.linalg.solve(lb, u.T) @ remaining]), l


def prepare(x, a, f, length):
    if f == "idw":
        return ()
    if f == "reskr":
        b = affine(a)
        trend = np.linalg.solve(b.T @ b + np.diag([0, 0.1, 0.1, 0.1]), b.T)
        inv = np.linalg.solve(
            np.exp(-distances(a, a) / length) + 0.05 * np.eye(len(a)), np.eye(len(a))
        )
        return trend, inv @ (np.eye(len(a)) - b @ trend)
    return construct(a, x, f)


def query(x, a, q, f, k, state, length, beta):
    if f == "idw":
        w = np.maximum(distances(a, q), 1e-8) ** -2
        w /= w.sum(1, keepdims=True)
        return w, beta * (q[:, 2] - w @ a[:, 2])
    if f == "reskr":
        return (affine(q) @ state[0] + np.exp(-distances(a, q) / length) @ state[1],)
    return (decoder(q, x, f, 100, state[1], k),)
