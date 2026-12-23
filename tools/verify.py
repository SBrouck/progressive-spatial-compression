"""Offline level 2 check. Read only packaged aggregates and source files."""

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from spatial.metrics import uncertainty

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def lineage():
    import sys

    if sys.version_info[:2] != (3, 13):
        print("AST fingerprint check requires Python 3.13")
        return
    n = 0
    for module, records in read("lineage").items():
        nodes = {
            getattr(t, "name", None): t
            for t in ast.parse((ROOT / "spatial" / f"{module}.py").read_text()).body
        }
        for name, (_, _, digest) in records.items():
            require(hashlib.sha256(ast.dump(nodes[name]).encode()).hexdigest() == digest, name)
            n += 1
    print(n, "reference definitions match frozen ASTs")


def main():
    for line in (ROOT / "results/SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        require(
            hashlib.sha256((ROOT / "results" / name).read_bytes()).hexdigest() == digest, name
        )
    lineage()
    for path in ROOT.rglob("*.md"):
        if any(s.startswith(".") for s in path.relative_to(ROOT).parts):
            continue
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if not link.startswith("https://"):
                require((path.parent / link).is_file(), link)
    doc = (ROOT / "README.md").read_text()
    d = read("study")
    profiles = read("profiles")
    for p, r in d.items():
        scores = r["scores"]
        f = scores["fourier/i8/16"]["mae"]
        direct = scores["C40"]["mae"]
        s = r["primary"]
        close(f - direct, s["delta"])
        a, b = s["bands"]["1"]
        require(
            f"| {s['blocks']} | {f:.5f} | {direct:.5f} | {f - direct:+.5f} [{a:+.5f}, {b:+.5f}] |"
            in doc,
            p,
        )
        if p == "D":
            continue
        cells = {k: np.asarray(v) for k, v in read("cells-" + p).items()}
        require(cells.keys() == scores.keys(), p)
        for k, m in cells.items():
            require(
                m.shape == (s["blocks"], 53)
                and np.isfinite(m).sum() == r["support"]["intersections"],
                k,
            )
            close(np.nanmean(m), scores[k]["mae"])
        u = uncertainty(cells["fourier/i8/16"], cells["C40"])
        for key in ("delta", "by_cell", "leave", "without_last"):
            close(u[key], s[key])
        for span in ("1", "2", "4"):
            close(u["bands"][span], s["bands"][span])
        if p == "P":
            require(u["decision"] == "indeterminate" and u["blocks"] == 4, "guard")
        if p == "G":
            require(
                len(u["by_cell"]) == 6
                and min(u["by_cell"]) > 0
                and scores["fourier/i8/8"]["mae"] < f,
                "Orne",
            )
        for seed in profiles["seeds"]:
            require(scores[f"joint-{seed}/i8/16"]["mae"] > f, seed)
        print(p, len(cells), "profiles, cells, leave-outs and three paired intervals verified")
    t = read("timing")
    for v in [read("baseline")["raw"][0], d["G"]["scores"]["fourier/i8/8"]["mae"]]:
        require(f"{v:.5f}" in doc, v)
    for k in ("fourier/once", "fast/once", "fourier/steps"):
        v = t[k + "/fixed/64"]["us"][-1][0][0]
        require(f"{v:.3f} µs" in doc, k)
    for seed, sv in read("field")["singular"].items():
        w = np.square(sv) / np.sum(np.square(sv))
        close(np.exp(-w @ np.log(w)), read("field")["rank"][seed])
    streams = read("streams")
    close(streams["fourier"]["bytes"], [8 + k for k in profiles["levels"]])
    close(streams["independent"]["bytes"], 8 + np.cumsum(profiles["levels"]))
    close(
        streams["fourier"]["mae"],
        [d["D"]["scores"][f"fourier/i8/{k}"]["mae"] for k in profiles["levels"]],
    )
    for numbers in (streams["fourier"]["bytes"], streams["independent"]["bytes"]):
        require(f"{numbers[-1]} bytes" in doc, numbers)
    for count in (len(profiles["scale"]["fourier"]), len(profiles["direct"]["40"]["levels"])):
        require(f"{24 + 4 * count} bytes" in doc, "installed metadata")
    print(
        "README table, cost, rank and byte checks passed. Development intervals are stored only."
    )


if __name__ == "__main__":
    main()
