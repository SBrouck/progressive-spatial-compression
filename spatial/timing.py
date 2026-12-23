from collections import OrderedDict
from time import perf_counter_ns as tick

import numpy as np

from .codecs import pack_int, restore, segments, ticks
from .geometry import prepare, project, query


class LRU:
    def __init__(self, capacity):
        self.items = OrderedDict()
        self.capacity = capacity
        self.bytes = self.peak = self.hits = 0

    def lookup(self, key, fn):
        if key in self.items:
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key][0]
        value = fn()
        size = len(key) + sum(v.nbytes for v in value)
        if size <= self.capacity:
            while self.bytes + size > self.capacity:
                self.bytes -= self.items.popitem(last=False)[1][1]
            self.items[key] = (value, size)
            self.bytes += size
            self.peak = max(self.peak, self.bytes)
        return value


def pct(values):
    return (
        np.percentile(np.asarray(values) * 0.001, [50, 95], axis=0).T.tolist()
        if len(values)
        else []
    )


def stages(x, rows, q, codec, basis, scale, kind, full, mode):
    latent = kind in ("fourier", "independent")
    direct = kind in ("old", "fast")
    encoder = LRU(128 * 1024)
    masks = LRU(128 * 1024 if latent else 256 * 1024)
    queries = LRU(512 * 1024)
    table = basis(x) if latent else None
    samples = []
    build = []
    detailed = []
    for i, v in enumerate(rows):
        grid = (
            q
            if mode == "fixed" or mode == "mixed" and i % 2 == 0
            else q + [0.01 * (i + 1), 0, 0]
        )
        times = []
        sent = 0
        head = b""
        prev = 0
        t = tick()
        if latent:
            valid = np.isfinite(v)
            key = np.packbits(valid).tobytes()
            P = encoder.lookup(key, lambda: (project(table[valid])[0],))[0]
            vals = v[valid]
            head = b"\0\0" + key
            sent = len(head)
            buf = b""
        elif kind == "planes":
            stream = codec.planes(codec.encode(v))
        elif kind == "nested":
            # Make each segment only when requested.
            stream = b"\0\0"
        elif kind == "fast":
            m, r, d = codec.center(v)
            t1 = tick()
            code = codec.codes(m, d)
            t2 = tick()
            buf = codec.pack(m, r, code)
            t3 = tick()
            parts = codec.fields(buf)
            t4 = tick()
            rec = codec.restore(*parts)
            t5 = tick()
            detailed.append([t1 - t, t2 - t1, t3 - t2, t4 - t3, t5 - t4])
        else:
            buf = codec.reference(v)
            rec = codec.original(buf)
        for j in [3] if full else range(4):
            if latent:
                k = (1, 4, 8, 16)[j]
                lo = 0 if kind == "independent" else prev
                z = P[lo:k] @ vals
                extra = np.rint(z / scale[lo:k] * 127).clip(-127, 127).astype("i1").tobytes()
                sent += len(extra)
                buf = extra if lo == 0 else buf + extra
                prev = k
                message = head + buf
                key = message[2:8]
                m = np.unpackbits(np.frombuffer(key, "u1"))[:43].astype(bool)
                value = np.frombuffer(message, "i1", offset=8) / 127 * scale[:k]
            else:
                if kind == "planes":
                    buf = stream[: 9 + 5 * j]
                    rec = codec.refine(buf)
                if kind == "nested":
                    c = (8, 16, 24, 40)[j]
                    if full:
                        stream += b"".join(segments(v))
                    else:
                        sub = v[prev:c]
                        m = np.isfinite(sub)
                        stream += np.packbits(m).tobytes() + pack_int(ticks(sub[m]), "compact")
                        prev = c
                    buf = stream
                    rec = restore(buf[2:], c)
                sent = len(buf)
                m = np.isfinite(rec)
                key = bytes([len(m)]) + np.packbits(m).tobytes()
                value = rec[m]
            before = tick()
            hits = masks.hits
            a = x[: len(m)][m]
            state = masks.lookup(
                key,
                lambda: (project(table[m])[1],) if latent else prepare(x, a, "reskr", 200),
            )
            after = tick()
            if masks.hits == hits:
                build.append(after - before)
            op = queries.lookup(
                key + grid.tobytes(),
                lambda: (
                    (np.linalg.solve(state[0], basis(grid).T).T,)
                    if latent
                    else query(x, a, grid, "reskr", 0, state, 200, 0)
                ),
            )[0]
            end = tick()
            pred = (op[:, :k] if latent else op) @ value
            final = tick()
            times.append([sent, final - t, after - before, end - after, final - end])
        if not np.isfinite(pred).all():
            raise ValueError("prediction")
        samples.append(times)
    a = np.asarray(samples)
    return dict(
        bytes=a[:, :, 0].mean(0).tolist(),
        us=[pct(times) for times in a[:, :, 1:].transpose(1, 0, 2)],
        unknown_us=float(a[:, :, 1].mean() / 1000),
        detail=pct(detailed),
        build=pct(build),
        mask_peak=masks.peak + encoder.peak,
        query_peak=queries.peak,
        query_hits=queries.hits,
    )
