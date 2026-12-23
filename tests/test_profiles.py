"""Public packet contracts, including both directions of cross-decoding."""

import unittest

import numpy as np

from demo import fixture
from spatial import Fourier, Lloyd, batch_fourier


class Profiles(unittest.TestCase):
    def setUp(self):
        self.f, self.l, v, idx = fixture()
        self.v, self.w = v, v[idx]
        self.q = [[12, 45, 80]]

    def test_fourier_to_lloyd(self):
        with self.assertRaisesRegex(ValueError, "family"):
            self.l.decode(self.f.encode(self.v), self.q)

    def test_lloyd_to_fourier(self):
        with self.assertRaisesRegex(ValueError, "family"):
            self.f.decode(self.l.encode(np.zeros(40)), self.q)

    def test_profiles(self):
        for tag in (0, 7, 16383):
            f = Fourier(self.f.x, self.f.scale, tag)
            direct = Lloyd(self.l.x, self.l.codec.table, tag)
            for source, target, row in ((f, direct, self.v), (direct, f, self.w)):
                msg = source.encode(row)
                self.assertEqual(len(msg), 24)
                self.assertTrue(np.isfinite(source.decode(msg, self.q)).all())
                with self.assertRaisesRegex(ValueError, "family"):
                    target.decode(msg, self.q)
                with self.assertRaisesRegex(ValueError, "profile"):
                    source.decode(bytes([msg[0] ^ 1]) + msg[1:], self.q)
                with self.assertRaises(ValueError):
                    source.decode(bytes(2) + msg[2:], self.q)
        for tag in (-1, 16384, 65536, True, 1.1):
            with self.assertRaises(ValueError):
                Fourier(self.f.x, self.f.scale, tag)
            with self.assertRaises(ValueError):
                Lloyd(self.l.x, self.l.codec.table, tag)

    def test_lengths_and_masks(self):
        for profile, v, n, valid in [
            (self.f, self.v, 6, (9, 12, 16, 24)),
            (self.l, self.w, 5, (24,)),
        ]:
            msg = profile.encode(v)
            for size in range(25):
                if size not in valid:
                    with self.assertRaises(ValueError):
                        profile.decode(msg[:size], self.q)
            for bad in (msg + b"x", msg[:2] + bytes(n) + msg[2 + n :]):
                with self.assertRaises(ValueError):
                    profile.decode(bad, self.q)
        f = self.f.encode(self.v)
        for bad in (f[:7] + bytes([f[7] | 1]) + f[8:], f[:-1] + b"\x80"):
            with self.assertRaises(ValueError):
                self.f.decode(bad, self.q)
        direct = self.l.encode(np.zeros(40))
        with self.assertRaises(ValueError):
            self.l.decode(direct[:2] + b"\x7f" + direct[3:], self.q)
        for ref in (-32768, -501, 551, 32767):
            with self.assertRaises(ValueError):
                self.l.decode(
                    direct[:7] + ref.to_bytes(2, "little", signed=True) + direct[9:], self.q
                )

    def test_numeric_contracts(self):
        for codec in (self.f, self.l):
            n = len(codec.x)
            for value in (-50.0, 55.0):
                row = np.full(n, np.nan)
                row[0] = value
                packet = codec.encode(row)
                self.assertTrue(np.isfinite(codec.decode(packet, self.q)).all())
            for value in (np.nan, np.inf, -np.inf, -50.1, 55.1, 0.01, 1e300, 1 + 2j):
                with self.assertRaises(ValueError):
                    codec.encode(np.full(n, value))
            for q in (
                [],
                [[0.0, 0.0]],
                [[0, np.nan, 0]],
                [[np.inf, 0, 1]],
                [[1j, 0, 0]],
                [[1e308, 0, 0]],
            ):
                with self.assertRaises(ValueError):
                    codec.decode(packet, q)
        for val in (np.nan, np.inf, 1e300, 1j):
            with self.assertRaises(ValueError):
                Fourier(self.f.x, np.full(16, val))
            with self.assertRaises(ValueError):
                Lloyd(self.l.x, np.full(8, val))
        for k in (True, 4.0, 0, 17):
            with self.assertRaises(ValueError):
                self.f.encode(self.v, k)
            with self.assertRaises(ValueError):
                batch_fourier(self.f.x, self.v[None], self.q, self.f.scale, k)

    def test_incompatible_installed_profiles(self):
        for codec, other, v in (
            (self.f, Fourier(self.f.x, self.f.scale * 2, tag=1), self.v),
            (self.l, Lloyd(self.l.x[::-1], self.l.codec.table, tag=1), self.w),
        ):
            with self.assertRaisesRegex(ValueError, "profile"):
                other.decode(codec.encode(v), self.q)
            msg = codec.encode(v)
            with self.assertRaisesRegex(ValueError, "family"):
                codec.decode(b"\xff\xff" + msg[2:], self.q)
            with self.assertRaises(ValueError):
                codec.decode(msg[:2] + bytes(22), self.q)

    def test_profile_precision(self):
        with self.assertRaises(ValueError):
            Fourier(self.f.x, np.full(16, 1e-100))
        with self.assertRaises(ValueError):
            Lloyd(self.l.x, 1 + np.arange(8) * 1e-10)
        for obj in (self.f, self.l):
            bad = obj.x.copy()
            bad[0, 0] = np.inf
            with self.assertRaises(ValueError):
                if obj is self.f:
                    Fourier(bad, self.f.scale)
                else:
                    Lloyd(bad, self.l.codec.table)
        self.assertEqual(self.f.encode(self.v)[:2], b"\x00\x40")
        self.assertEqual(self.l.encode(self.w)[:2], b"\x00\x80")
