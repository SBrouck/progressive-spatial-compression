"""Rebuild five plates from the public summaries. No model or weather data required."""

import json
import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[1]


def load(k):
    return json.loads((ROOT / "results" / f"{k}.json").read_text())


study = load("study")
streams = load("streams")
cpu = load("timing")
field = load("field")
blue, orange, purple, teal = "#1254a3", "#a54309", "#613896", "#006c65"
colors = [blue, purple, teal, orange]
labels = ["Development", "P · New sites", "T · Known sites", "G · Orne"]
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "spatial",
        "pdf.use14corefonts": True,
        "figure.facecolor": "white",
        "axes.unicode_minus": False,
    }
)


def plate(title, h=4):
    f = plt.figure(figsize=(10, h))
    f.text(0.04, 1 - 0.34 / h, title, fontsize=18)
    return f


def save(f, name):
    for fmt in ["svg", "pdf"]:
        meta = {"Date": None} if fmt == "svg" else {"CreationDate": None}
        f.savefig(ROOT / "figures" / f"{name}.{fmt}", metadata=meta)
    svg = ROOT / "figures" / f"{name}.svg"
    svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))
    plt.close(f)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=":", color="#becad1")


def packet():
    f = plate("Two ways to spend 24 bytes", 5.85)
    # Schematic only. The point pattern is independent of every study geometry.
    flow = f.add_axes([0.04, 0.52, 0.92, 0.37])
    flow.set(xlim=(0, 100), ylim=(0, 24))
    flow.axis("off")
    dots = np.array(
        [
            (1, 9),
            (3, 15),
            (4, 6),
            (6, 11),
            (7, 17),
            (9, 8),
            (10, 13),
            (13, 5),
            (14, 16),
            (15, 10),
            (17, 14),
        ]
    )
    for offset in (0, 61):
        flow.scatter(
            dots[:, 0] + offset,
            dots[:, 1],
            s=28,
            facecolor="#d5e7ee",
            edgecolor="#28566b",
            linewidth=1,
        )
    flow.scatter(71, 10.5, marker="*", s=245, c="#131313", zorder=4)
    for x, label in [
        (9, "Observe"),
        (39, "Encode and send"),
        (70, "Query later"),
        (92, "Reconstruct"),
    ]:
        flow.text(x, 21.5, label, ha="center", size=13)

    def arrow(start, end):
        flow.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1, mutation_scale=12),
        )

    for y, label, c in [(15.5, "Fourier", blue), (7, "Lloyd", orange)]:
        arrow((18.5, 11.25), (24, y))
        flow.add_patch(Rectangle((24.4, y - 2.7), 15, 5.4, fc=c, ec="black", lw=0.7))
        flow.text(31.9, y, label, ha="center", va="center", color="white", size=12)
        flow.add_patch(Rectangle((39.4, y - 2.7), 13.5, 5.4, fc="white", ec="black", lw=0.7))
        flow.text(46.15, y, "24 bytes", ha="center", va="center", size=11.5)
        arrow((53.3, y), (60.5, 11.25))
    arrow((79.5, 11.25), (85.5, 11.25))
    flow.text(92, 11.25, "T(q)", ha="center", va="center", size=19)
    for x, label in [
        (9, "Synthetic sites"),
        (39, "Choose one path"),
        (70, "New location q"),
        (92, "Estimate (°C)"),
    ]:
        flow.text(x, 0.6, label, ha="center", size=11)
    a = f.add_axes([0.04, 0.02, 0.92, 0.45])
    a.set(xlim=(0, 24), ylim=(0, 8))
    a.axis("off")
    for y, c, title, pieces in [
        (
            6.1,
            blue,
            "Fourier   ·   43 slots   ·   16 signed coefficients",
            [(2, "ID  2"), (6, "Mask  6"), (16, "16 × 8 bits  =  16 bytes")],
        ),
        (
            2.64,
            orange,
            "Lloyd   ·   40 slots   ·   Rounded mean and 40 deviation codes",
            [(2, "ID  2"), (5, "Mask  5"), (2, "Ref  2"), (15, "40 × 3 bits  =  15 bytes")],
        ),
    ]:
        a.text(0, y + 1.35, title, color=c, fontsize=14)
        x = 0
        for n, t in pieces:
            end = x + n == 24
            a.add_patch(
                Rectangle(
                    (x, y),
                    n,
                    1,
                    fc=c if end else ("#fbe4bf" if t.startswith("Ref") else "#edf2f7"),
                    ec="black",
                    lw=0.8,
                )
            )
            a.text(
                x + n / 2,
                y + 0.5,
                t,
                ha="center",
                va="center",
                color="white" if end else "black",
            )
            x += n
        assert x == 24
        a.text(
            0,
            y - 0.65,
            "Shared scales  ·  9, 12, 16 or 24 bytes  ·  Decode with a triangular solve"
            if c == blue
            else "Shared levels  ·  Reference in tenths of a degree  ·  Decode with residual kriging",
        )
    a.text(
        0,
        0.35,
        "Both ends share station order, geometry and codec settings. The encoder never sees q.",
        size=11.5,
    )
    save(f, "01-packets")


def forest():
    f = plate("Generalization changes the ranking", 4.35)
    a = f.add_axes([0.33, 0.23, 0.49, 0.59])
    a.axvline(0, color="black", lw=1)
    a.set(xlim=(-0.085, 0.14), ylim=(-0.5, 3.55), xticks=[-0.05, 0, 0.05, 0.1], yticks=[])
    a.spines["left"].set_visible(False)
    a.text(-0.005, 3.68, "Fourier lower", ha="right", color=blue)
    a.text(0.005, 3.68, "Lloyd lower", color=orange)
    for i, (name, v) in enumerate(study.items()):
        p = v["primary"]
        y = 3 - i
        t = p["delta"]
        lo, hi = p["bands"]["1"]
        a.errorbar(
            t,
            y,
            xerr=[[t - lo], [hi - t]],
            fmt="s" if name == "P" else "o",
            color=colors[i],
            capsize=5,
            lw=2,
            ms=8,
        )
        a.text(-0.59, y, labels[i], transform=a.get_yaxis_transform(), va="center")
        a.text(
            -0.04,
            y,
            f"{p['blocks']} cells",
            transform=a.get_yaxis_transform(),
            ha="right",
            va="center",
        )
        a.text(
            1.02,
            y,
            f"{t:+.4f} °C",
            transform=a.get_yaxis_transform(),
            va="center",
            color=colors[i],
        )
    a.set_xlabel("Fourier - Lloyd macro MAE (°C)")
    f.text(
        0.04,
        0.035,
        "Descriptive 95% intervals. P falls short of five cells. T and G are secondary.",
        fontsize=11.5,
    )
    save(f, "02-transfer")


def prefixes():
    f = plate("More bytes do not guarantee better predictions", 4.45)
    xs = streams["fourier"]["bytes"]
    for i, (p, v) in enumerate(study.items()):
        a = f.add_axes([0.085 + i * 0.232, 0.24, 0.194, 0.54])
        ys = [v["scores"][f"fourier/i8/{k}"]["mae"] for k in (1, 4, 8, 16)]
        a.plot(xs, ys, "o-", color=colors[i], lw=2)
        a.set(ylim=(0.75, 1.65), xlim=(8, 26), xticks=xs, yticks=[0.8, 1, 1.2, 1.4, 1.6])
        a.set_title(labels[i], fontsize=12)
        grid(a)
        if i:
            a.tick_params(labelleft=False)
        else:
            a.set_ylabel("Macro MAE (°C)")
        if i == 3:
            for x, y in zip(xs[2:], ys[2:]):
                a.text(x, y + 0.075, f"{y:.3f}", ha="center", color=orange, fontsize=11)
    f.text(0.5, 0.103, "Installed bytes for K = 1, 4, 8 and 16", ha="center")
    f.text(
        0.5,
        0.025,
        "The same first 16 bytes give lower error in Orne than the full 24-byte message.",
        ha="center",
        fontsize=11,
    )
    save(f, "03-prefixes")


def learned():
    f = plate("What does a learned basis learn?", 6)
    f.text(0.04, 0.835, "Illustrative fit · Seed 11 at 100 m elevation", size=12)
    for j, m in enumerate(field["grid"]):
        a = f.add_axes([0.074 + 0.142 * j, 0.575, 0.128, 0.187])
        a.pcolormesh(np.array(m).reshape(32, 44), cmap="RdBu_r", vmin=-3, vmax=3)
        a.invert_yaxis()
        a.set(xticks=[], yticks=[])
        if not j:
            a.set_ylabel("North", fontsize=11)
        a.set_title(f"f{j + 1}", fontsize=11, pad=4)
    f.text(0.28, 0.537, "East", ha="center", fontsize=11)
    cb = f.add_axes([0.092, 0.47, 0.36, 0.025])
    bar = mpl.colorbar.ColorbarBase(
        cb,
        cmap="RdBu_r",
        norm=mpl.colors.Normalize(-3, 3),
        orientation="horizontal",
        extend="both",
        ticks=[-3, 0, 3],
    )
    bar.solids.set_rasterized(False)
    f.text(0.04, 0.357, "Blue is negative. Red is positive.", size=11.5)
    f.text(0.04, 0.303, "Values are unitless after affine removal", size=11.5)
    f.text(0.04, 0.255, "and training RMS normalization.", size=11.5)
    r = list(field["rank"].values())
    f.text(
        0.04,
        0.16,
        f"Effective rank of 12 columns: {min(r):.2f} to {max(r):.2f}",
        color=purple,
        size=11.5,
    )
    a = f.add_axes([0.59, 0.22, 0.37, 0.57])
    grid(a)
    for j, p in enumerate("PTG"):
        s = study[p]["scores"]
        a.scatter(
            j + np.linspace(-0.14, 0.14, 5),
            [s[f"joint-{seed}/i8/16"]["mae"] for seed in field["rank"]],
            label="Learned" if not j else None,
            color=purple,
            s=36,
        )
        a.plot(
            [j - 0.24, j + 0.24],
            [s["fourier/i8/16"]["mae"]] * 2,
            lw=3,
            color=blue,
            label="Fourier" if not j else None,
        )
    a.set(
        xticks=range(3),
        xticklabels=["P", "T", "G"],
        ylabel="Macro MAE (°C)",
        ylim=(0.7, 2.4),
        yticks=[0.8, 1.2, 1.6, 2, 2.4],
    )
    a.legend(frameon=False, loc="upper left", fontsize=11)
    f.text(
        0.04,
        0.045,
        "The learned model has higher error in all 15 comparisons. The rank alone cannot explain why.",
        size=11,
    )
    save(f, "04-basis")


def costs():
    f = plate("The cost of answering spatial queries", 4.8)
    for j in range(2):
        a = f.add_axes([0.095 + 0.49 * j, 0.265, 0.365, 0.5])
        grid(a)
        for i, (c, name) in enumerate([(blue, "Fourier"), (orange, "Lloyd")]):
            if not j:
                vals = [
                    cpu[f"{['fourier', 'fast'][i]}/once/{mode}/64"]["us"][0][0][0]
                    for mode in ("fixed", "mixed", "new")
                ]
                a.bar(np.arange(3) + 0.19 * (2 * i - 1), vals, 0.36, color=c, label=name)
                a.set(
                    xticks=range(3),
                    xticklabels=["Fixed", "Mixed", "New"],
                    ylabel="Batch p50 (µs)",
                    title="One response at 24 bytes",
                )
            else:
                r = cpu[["fourier", "planes"][i] + "/steps/fixed/64"]
                a.plot(
                    r["bytes"],
                    [v[0][0] for v in r["us"]],
                    "o-" if not i else "s--",
                    color=c,
                    label=name if not i else "Lloyd bit planes",
                    lw=2,
                )
                a.set(
                    xticks=[9, 12, 16, 19, 24],
                    xlabel="Cumulative bytes",
                    ylabel="Cumulative p50 (µs)",
                    title="Four responses on a fixed grid",
                )
        a.set(ylim=(0, 54))
        a.legend(
            frameon=False,
            fontsize=10.5,
            loc="upper left" if j else "upper left",
            bbox_to_anchor=(0, 1.28),
            ncol=2,
        )
    f.text(
        0.04,
        0.035,
        "Development CPU, 64 queries per batch. Bytes count payload and framing. No network timing.",
        size=11,
    )
    save(f, "05-cost")


if __name__ == "__main__":
    for fn in (packet, forest, prefixes, learned, costs):
        fn()
