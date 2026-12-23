import importlib.util
import unittest

import numpy as np

from demo import fixture, main
from spatial import Fourier, Lloyd, batch_fourier
from spatial.api import basis
from spatial.codecs import decode, encode, pack_int, ticks, unpack_int
from spatial.geometry import construct, decoder, project
from spatial.metrics import cells, uncertainty
from spatial.timing import LRU


class TestWire(unittest.TestCase):
    def setUp(self):
        self.f, self.direct, self.v, self.i = fixture()
        self.q = np.array([[30.0, 40.0, 55.0], [-60.0, 0.0, 80.0]])

    def test_synthetic_example(self):
        main()

    def test_prefixes(self):
        f, direct, v, i = self.f, self.direct, self.v, self.i
        full = f.encode(v)
        self.assertEqual(full.hex(), "0040beffdfffffe0273a2cd4f432020f001cfa0d053e0102")
        msg = direct.encode(v[i])
        self.assertEqual(msg.hex(), "0080fffdff7ffd6800ddc9356d6646e56d2309750ea94ac2")
        self.assertEqual(msg, direct.codec.reference(v[i]))
        np.testing.assert_array_equal(direct.codec.decode(msg), direct.codec.original(msg))
        planes = direct.codec.planes(msg)
        for size in (9, 14, 19, 24):
            self.assertEqual(direct.codec.refine(planes[:size]).shape, (40,))
        np.testing.assert_array_equal(direct.codec.decode(msg), direct.codec.refine(planes))
        for k in (1, 4, 8, 16):
            self.assertEqual(f.encode(v, k), full[: 8 + k])
            rows = np.stack([v, v + 2, v])
            rows[1, 2:40] = np.nan
            w, p = batch_fourier(f.x, rows, self.q, f.scale, k)
            for row, wire, pred in zip(rows, w, p):
                packet = f.encode(row, k)
                self.assertEqual(wire.tobytes(), packet[8:])
                np.testing.assert_allclose(f.decode(packet, self.q), pred, atol=1e-10)

    def test_lossless(self):
        values = np.arange(-500, 551) / 10
        for kind in ("compact", "delta", "i16"):
            data = pack_int(ticks(values), kind)
            np.testing.assert_array_equal(unpack_int(data, len(values), kind), values)
            with self.assertRaises(ValueError):
                unpack_int(data[:-1], len(values), kind)

    def test_rounding(self):
        c = self.direct.codec
        x = np.full(40, np.nan)
        x[:2] = [0.0, 0.1]
        self.assertEqual(c.encode(x)[7:9], b"\0\0")
        np.testing.assert_array_equal(c.codes(np.ones(7, bool), c.bounds), np.arange(7))
        z = np.array([130.0, -200.0, 0.0, 0.5, 2.0, -3.0, 1.0, 0.0])
        for fmt, size in [("mixed", 12), ("i8", 8), ("f32", 32), ("i16", 16)]:
            wire, sat = encode(z, fmt, np.ones(8))
            self.assertEqual(len(wire), size)
            if fmt == "i8":
                self.assertTrue(sat[:2].all())
            np.testing.assert_allclose(
                decode(wire, fmt, np.ones(8), 8),
                z
                if fmt == "f32"
                else np.r_[z[:4], z[4:].clip(-1, 1)]
                if fmt == "mixed"
                else z.clip(-1, 1),
                atol=0.004,
            )

    def test_reject(self):
        for profile in (self.f, self.direct):
            with self.assertRaises(ValueError):
                profile.encode(np.full(len(profile.x), np.nan))
            with self.assertRaises(ValueError):
                profile.decode(b"\0" * 24, self.q)
            with self.assertRaises(ValueError):
                profile.decode(b"\0" * 23, self.q)
        with self.assertRaises(ValueError):
            batch_fourier(self.f.x, np.full((1, 43), np.nan), self.q, self.f.scale)
        with self.assertRaises(ValueError):
            Fourier(self.f.x, np.zeros(16))
        with self.assertRaises(ValueError):
            Lloyd(self.direct.x, np.ones(8))

    def test_ridge(self):
        for n in (3, 43):
            x = self.f.x[:n]
            a = basis(x)
            proj, lower = project(a)
            for k in (1, 4, 8, 16):
                p, factor = construct(x, self.f.x, "fourier", k=k)
                np.testing.assert_allclose(p, proj[:k])
                np.testing.assert_allclose(factor, lower[:k, :k])
                ridge = np.diag(([0] + [0.1] * 3 + [1.0] * 12)[:k])
                weights = np.linalg.solve(a[:, :k].T @ a[:, :k] + ridge, a[:, :k].T)
                np.testing.assert_allclose(
                    decoder(self.q, self.f.x, "fourier", 100, factor, k) @ p,
                    basis(self.q)[:, :k] @ weights,
                    atol=1e-11,
                )
        p, factor = construct(self.f.x, self.f.x, "residual")
        np.testing.assert_array_equal(factor[4:, :4], 0)

    def test_original_calendar(self):
        b = np.array([[0, 1], [0, 1]])
        m = cells(2018, [167, 336, 8759], b, np.array([[1.0, 3.0], [4.0, np.nan], [5.0, 7.0]]))
        np.testing.assert_array_equal(m[0, [0, 1, 2, 52]], [2, np.nan, 4, 6])
        for h in ([10, 10], [8760], [2, 1]):
            with self.assertRaises(ValueError):
                cells(2018, h, b, np.ones((len(h), 2)))
        self.assertEqual(uncertainty(m, m)["decision"], "indeterminate")
        with self.assertRaises(ValueError):
            uncertainty(m, np.ones_like(m))

    def test_eviction(self):
        cache = LRU(9)
        for key in [b"a", b"a", b"b", b"a"]:
            cache.lookup(key, lambda: (np.ones(1),))
        self.assertEqual((cache.peak, cache.hits), (9, 1))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "install neural extra")
    def test_gradient_and_parity(self):
        from spatial.neural import check

        self.assertEqual(check()["params"], 384)
