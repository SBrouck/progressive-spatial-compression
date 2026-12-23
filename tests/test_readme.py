"""Run the displayed example as a standalone checkout script."""

import re
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from demo import fixture


class Readme(unittest.TestCase):
    def test_example(self):
        root = Path(__file__).resolve().parents[1]
        (example,) = re.findall(r"```python\n(.*?)```", (root / "README.md").read_text(), re.S)
        output = subprocess.check_output([sys.executable, "-c", example], cwd=root, text=True)
        rows = [line.split() for line in output.splitlines()]
        self.assertEqual([int(row[0]) for row in rows], [12, 16, 24])
        f, _, v, _ = fixture()
        expected = [f.decode(f.encode(v, k), [[12, 45, 80]])[0] for k in (4, 8, 16)]
        np.testing.assert_array_equal([float(row[1]) for row in rows], expected)
