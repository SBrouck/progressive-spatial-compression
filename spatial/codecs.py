import numpy as np


def ticks(v):
    t = np.rint(v * 10).astype("<i2")
    if np.any((t < -500) | (t > 550)) or not np.array_equal(t / 10, v):
        raise ValueError("outside lossless grid")
    return t


def pack_int(t, kind):
    if kind == "i16":
        return t.astype("<i2").tobytes()
    bits = 0
    count = 0
    prev = None
    for v in t.tolist():
        if kind == "delta" and prev is not None:
            diff = v - prev
            code = diff + 63 if -63 <= diff <= 63 else 127
            bits |= code << count
            count += 7
            if code != 127:
                prev = v
                continue
        bits |= (v + 500) << count
        count += 11
        prev = v
    return bits.to_bytes((count + 7) // 8, "little")


def unpack_int(data, n, kind):
    if kind == "i16":
        if len(data) != 2 * n:
            raise ValueError("size")
        return np.frombuffer(data, "<i2") / 10
    bits = int.from_bytes(data, "little")
    values = []
    pos = 0
    for i in range(n):
        if kind == "delta" and i:
            code = bits >> pos & 127
            pos += 7
            if code != 127:
                values.append(values[-1] + code - 63)
                continue
        values.append((bits >> pos & 2047) - 500)
        pos += 11
    if len(data) != (pos + 7) // 8 or bits >> pos or any(not -500 <= v <= 550 for v in values):
        raise ValueError("invalid payload")
    return np.array(values) / 10


def layout(b, k):
    if b == "head":
        return [(0, 1, "<f4"), (1, k, "i1")]
    if b == "mixed":
        return [(0, min(k, 4), "<f2"), (min(k, 4), k, "i1")]
    return [(0, k, dict(f32="<f4", f16="<f2", i16="<i2", i8="i1")[b])]


def encode(z, b, scale):
    parts = []
    sat = np.zeros_like(z, bool)
    for lo, hi, dtype in layout(b, z.shape[-1]):
        a = z[..., lo:hi]
        if "i" in dtype:
            limit = np.iinfo(dtype).max
            code = np.rint(a / scale[lo:hi] * limit)
            sat[..., lo:hi] = abs(code) > limit
            a = code.clip(-limit, limit)
        parts.append(np.ascontiguousarray(a, dtype=dtype).view("u1"))
    return np.concatenate(parts, axis=-1), sat


def decode(buf, b, scale, k):
    offset = 0
    parts = []
    for lo, hi, dtype in layout(b, k):
        end = offset + (hi - lo) * np.dtype(dtype).itemsize
        a = buf[..., offset:end].view(dtype).astype(float)
        if "i" in dtype:
            a = a / np.iinfo(dtype).max * scale[lo:hi]
        parts.append(a)
        offset = end
    if offset != buf.shape[-1]:
        raise ValueError("size")
    return np.concatenate(parts, axis=-1)


def center(a, v, beta):
    mask = np.isfinite(v)
    ref = np.rint(np.nanmean(v, axis=1) * 10).astype("<i2")
    elevation = a[:, 2] - (mask @ a[:, 2] / mask.sum(1))[:, None]
    return ref, ref[:, None] / 10 + beta * elevation


def packet(a, v, b, kind, profile, tag=0):
    levels, beta = profile
    bounds = (levels[1:] + levels[:-1]) / 2
    mask = np.isfinite(v)
    if not mask.any(1).all():
        raise ValueError("empty")
    ref, trend = center(a, v, beta if kind == "alt" else 0.0)
    prefix = [
        np.full(len(v), tag, "<u2").view("u1").reshape(-1, 2),
        np.packbits(mask, axis=1),
    ]
    if kind == "uniform":
        values = v
    elif kind == "delta":
        first = mask.argmax(1)
        ref = np.rint(v[np.arange(len(v)), first] * 10).astype("<i2")
        prev = ref / 10
        values = np.empty_like(v)
        for j in range(len(a)):
            values[:, j] = v[:, j] - prev
            code = np.searchsorted(bounds, values[:, j])
            prev += np.where(mask[:, j] & (j != first), levels[code], 0.0)
        mask = mask.copy()
        mask[np.arange(len(v)), first] = False
    else:
        values = v - trend
    if kind != "uniform":
        prefix.append(ref.view("u1").reshape(-1, 2))
    hits = mask & ((values < levels[0]) | (values > levels[-1]))
    codes = np.where(mask, np.searchsorted(bounds, values), 0).astype("u1")
    payload = np.packbits(((codes[:, :, None] >> np.arange(b)) & 1).reshape(len(v), -1), axis=1)
    return np.column_stack([*prefix, payload]), hits


def unpack(a, msg, b, kind, profile):
    levels, beta = profile
    c = len(a)
    offset = 2 + (c + 7) // 8
    if msg.shape[1] != offset + 2 * (kind != "uniform") + (c * b + 7) // 8:
        raise ValueError("length")
    mask = np.unpackbits(msg[:, 2:offset], axis=1)[:, :c].astype(bool)
    if not mask.any(1).all():
        raise ValueError("mask")
    if kind != "uniform":
        ref = msg[:, offset : offset + 2].copy().view("<i2")[:, 0] / 10
        offset += 2
    bits = np.unpackbits(msg[:, offset:], axis=1)[:, : c * b].reshape(len(msg), c, b)
    val = levels[bits @ (1 << np.arange(b))]
    if kind == "delta":
        val[~mask] = 0
        val[np.arange(len(msg)), mask.argmax(1)] = 0
        val = ref[:, None] + np.cumsum(val, 1)
    elif kind != "uniform":
        val[~mask] = 0
        val -= (val.sum(1) / mask.sum(1))[:, None]
        val += ref[:, None]
        if kind == "alt":
            val += beta * (a[:, 2] - (mask @ a[:, 2] / mask.sum(1))[:, None])
    return np.where(mask, val, np.nan)


class Direct:
    def __init__(self, a, bits, levels, tag=0):
        self.a = a
        self.b = bits
        self.table = np.asarray(levels)
        self.bounds = (self.table[:-1] + self.table[1:]) / 2
        self.tag = tag.to_bytes(2, "little")
        self.bits = 1 << np.arange(bits)
        self.pattern = ((np.arange(2**bits)[:, None] & self.bits) > 0).astype("u1")
        self.offset = 2 + (len(a) + 7) // 8
        self.size = self.offset + 2 + (len(a) * bits + 7) // 8

    def slow(self, v):
        # Historical one-row path, retained only to count rounding discrepancies.
        return packet(self.a, v[None], self.b, "lloyd", (self.table, 0.0))[0].tobytes()

    def reference(self, v):
        # Vectorized packing with the historical batch reduction even at n=1.
        m, r, d = self.center(v)
        limits = (self.table[:-1] + self.table[1:]) / 2
        codes = np.where(m, np.searchsorted(limits, d), 0).astype("u1")
        payload = np.packbits((codes[:, None] >> np.arange(self.b)) & 1)
        return self.tag + np.packbits(m).tobytes() + r.tobytes() + payload.tobytes()

    def center(self, v):
        m = np.isfinite(v)
        n = m.sum()
        if not n:
            raise ValueError("empty")
        ref = np.rint(np.cumsum(v[m])[-1] / n * 10).astype("<i2")
        return m, ref, v - ref / 10

    def codes(self, m, d):
        c = np.searchsorted(self.bounds, d)
        c[~m] = 0
        return c

    def pack(self, m, r, c):
        return (
            self.tag
            + np.packbits(m).tobytes()
            + r.tobytes()
            + np.packbits(self.pattern[c]).tobytes()
        )

    def encode(self, v):
        m, r, d = self.center(v)
        return self.pack(m, r, self.codes(m, d))

    def fields(self, buf):
        if len(buf) != self.size or buf[:2] != self.tag:
            raise ValueError("profile")
        o = self.offset
        m = np.unpackbits(np.frombuffer(buf, "u1", o - 2, 2))[: len(self.a)].astype(bool)
        if not m.any():
            raise ValueError("mask")
        r = int.from_bytes(buf[o : o + 2], "little", signed=True) / 10
        b = np.unpackbits(np.frombuffer(buf, "u1", offset=o + 2))[: len(m) * self.b]
        return m, r, b.reshape(-1, self.b) @ self.bits

    def restore(self, m, r, c):
        v = self.table[c]
        v[~m] = 0
        v -= v.sum() / m.sum()
        v += r
        v[~m] = np.nan
        return v

    def decode(self, buf):
        return self.restore(*self.fields(buf))

    def original(self, buf):
        return unpack(
            self.a, np.frombuffer(buf, "u1")[None], self.b, "lloyd", (self.table, 0.0)
        )[0]

    def planes(self, buf):
        m, r, c = self.fields(buf)
        if len(m) != 40 or self.b != 3:
            raise ValueError("C40")
        return buf[:9] + b"".join(np.packbits((c >> i) & 1).tobytes() for i in (2, 1, 0))

    def refine(self, buf):
        if len(buf) not in (9, 14, 19, 24) or buf[:2] != self.tag:
            raise ValueError("planes")
        m = np.unpackbits(np.frombuffer(buf, "u1", 5, 2)).astype(bool)
        if not m.any():
            raise ValueError("mask")
        r = int.from_bytes(buf[7:9], "little", signed=True) / 10
        codes = np.zeros(40, int)
        for i in range(9, len(buf), 5):
            codes = 2 * codes + np.unpackbits(np.frombuffer(buf, "u1", 5, i))
        t = self.table.reshape(1 << ((len(buf) - 9) // 5), -1).mean(1)
        v = t[codes]
        v[~m] = 0
        v -= v.sum() / m.sum()
        v += r
        v[~m] = np.nan
        return v


def segments(row):
    chunks = []
    for i, j in zip((0, 8, 16, 24), (8, 16, 24, 40)):
        v = row[i:j]
        mask = np.isfinite(v)
        chunks.append(np.packbits(mask).tobytes() + pack_int(ticks(v[mask]), "compact"))
    return chunks


def restore(buf, c):
    out = []
    offset = 0
    for i, j in zip((0, 8, 16, 24), (8, 16, 24, 40)):
        n = (j - i) // 8
        m = np.unpackbits(np.frombuffer(buf, "u1", n, offset)).astype(bool)
        offset += n
        end = offset + (11 * int(m.sum()) + 7) // 8
        v = np.full(len(m), np.nan)
        v[m] = unpack_int(buf[offset:end], int(m.sum()), "compact")
        out.extend(v)
        offset = end
        if j == c:
            break
    if offset != len(buf) or len(out) != c:
        raise ValueError("segment")
    return np.array(out)
