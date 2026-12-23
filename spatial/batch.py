import numpy as np

from .geometry import geography, project


def groups(y, ok):
    masks = np.isfinite(y)
    codes = masks @ (1 << np.arange(y.shape[1]))
    for code in np.unique(codes[ok]):
        idx = np.flatnonzero(ok & (codes == code))
        yield idx, masks[idx[0]]


def codes(basis, x, y):
    table = basis(x)
    mem = np.zeros((len(y), 16), dtype=x.dtype)
    ops = []
    for idx, m in groups(y, np.isfinite(y).any(1)):
        p, l = project(table[m], basis.residual)
        mem[idx] = y[idx][:, m] @ p.T
        ops.append((idx, m, p, l))
    return mem, ops


def maps(basis, q, ops):
    f = basis(q)
    return [(idx, np.linalg.solve(l, f.T).T) for idx, m, p, l in ops]


def reconstruct(mem, lookup, k):
    pred = np.empty((len(mem), lookup[0][1].shape[0]), dtype=mem.dtype)
    for idx, d in lookup:
        pred[idx] = mem[idx, :k] @ d[:, :k].T
    return pred


def predict(a, q, v, beta):
    result = {k: np.empty((len(v), len(q))) for k in ("altkr", "reskr")}
    for idx, mask in groups(v, np.ones(len(v), bool)):
        methods = geography(a[mask], q, v[idx][:, mask], 200, beta)
        for key in result:
            result[key][idx] = methods[key]
    return result
