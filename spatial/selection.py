import numpy as np

from .geometry import affine, dictionary, distances, order

SEEDS = (11, 23, 37, 53, 71)
CS = (16, 23, 43)


def selection(x):
    return {
        "original": np.arange(len(x)),
        "global": order(x),
        **{str(s): np.random.default_rng(s).permutation(len(x)) for s in SEEDS},
    }


def common(x, y):
    return np.logical_and.reduce(
        [np.isfinite(y[:, o[:c]]).sum(1) * 2 >= c for o in selection(x).values() for c in CS]
    )


def orders(x):
    result = selection(x)
    a = np.column_stack([affine(x), dictionary(x, x, "fourier", 100)])
    a[:, 1:] -= a[:, 1:].mean(0)
    a /= np.linalg.norm(a, axis=0)
    dist = distances(x, x)
    density = np.exp(-0.5 * (dist / 60) ** 2).sum(1)
    for method in ("density", "condition", "qr", "design"):
        seq = []
        gram = 0.01 * np.eye(a.shape[1])
        residual = a.copy()
        for i in range(len(x)):
            cover = dist[:, seq].min(1) if i else np.ones(len(x))
            if method == "qr":
                scores = np.linalg.norm(residual, axis=1) if i < a.shape[1] else cover
            elif method == "density":
                scores = cover / np.sqrt(density)
            elif method == "condition":
                scores = -np.linalg.cond(gram + a[:, :, None] * a[:, None, :])
            else:
                scores = (np.linalg.solve(gram, a.T).T * a).sum(1)
            scores[seq] = -np.inf
            j = int(scores.argmax())
            seq.append(j)
            gram += np.outer(a[j], a[j])
            if method == "qr" and i < a.shape[1]:
                v = residual[j] / np.linalg.norm(residual[j])
                residual -= np.outer(residual @ v, v)
        result[method] = np.array(seq)
    return result
