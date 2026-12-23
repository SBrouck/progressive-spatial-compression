# When Should We Transmit Observations Instead of Representations?

*Progressive spatial reconstruction under acquisition, representation and precision budgets.*

A weather station gateway has **24 bytes** to describe an hour of observations. It must send the message before anyone tells it where to estimate the temperature. Should it transmit coefficients of a spatial field, or quantize the observations and let the receiver interpolate?

**The primary comparison is indeterminate.** Only four geographic cells qualified for the held-out test. The protocol required five. In a separate geographic transfer study in Orne, direct transmission had lower mean absolute error (MAE) in all six cells. This secondary result cannot resolve the primary question.

![Two 24-byte layouts with a shared profile and a query supplied only at the receiver](figures/01-packets.svg)

Fourier encodes 43 nominal station slots into 16 signed bytes. Lloyd encodes deviations from a rounded mean at 40 D-optimal slots, then uses residual kriging. Both packets include the profile ID and availability mask. Both can answer multiple new queries. Equal transmission budgets allow different acquisition costs.

## Try it locally

Use Python 3.13 and NumPy 2. With NumPy installed, the demo and checks run offline.

```sh
git clone https://github.com/SBrouck/progressive-spatial-compression.git
cd progressive-spatial-compression
python -m venv .venv
. .venv/bin/activate
python -m pip install .
python demo.py
python -m tools.verify
python -m unittest discover -s tests -v
```

The [demo](demo.py) generates synthetic stations and temperatures. The [installed scales](results/profiles.json) were fitted on 2016 observations. Encode once, then supply the query at the receiver.

```python
import json
from pathlib import Path

from demo import synthetic_snapshot
from spatial import Fourier

stations, values = synthetic_snapshot()
scales = json.loads(Path("results/profiles.json").read_text())["scale"]["fourier"]
codec = Fourier(stations, scales)
packet = codec.encode(values)
assert len(packet) == 24

query = [[12, 45, 80]]  # East km, north km, elevation m
for k, size in [(4, 12), (8, 16), (16, 24)]:
    prefix = packet[:size]
    assert prefix == codec.encode(values, k)
    print(size, codec.decode(prefix, query)[0])
```

The demo exercises the API. `python -m tools.verify` checks saved aggregates and recomputes held-out intervals. [Full reproduction](docs/reproduction.md) requires the original observations and separate ingestion and training steps. Only the first two levels run here.

## What changes at equal rates?

On development, the best lossless observation profile tested under 24 bytes reached **0.92323 °C** with 14 slots. Allowing three-bit deviations brings 40 slots into the same budget and reduces the error to **0.82888 °C**, close to Fourier at **0.82695 °C**. The design and interpolator also change. The comparison measures complete systems.

| Population | Active cells | Fourier | Lloyd | Difference [95% interval] |
|:---|---:|---:|---:|---:|
| Development 2017 | 7 | 0.82695 | 0.82888 | -0.00192 [-0.05646, +0.05261] |
| P · New sites 2018 | 4 | 0.85524 | 0.83113 | +0.02411 [-0.04725, +0.09546] |
| T · Known sites 2018 | 7 | 0.81555 | 0.81815 | -0.00260 [-0.04888, +0.04368] |
| G · Orne 2017 | 6 | 0.96671 | 0.89075 | +0.07596 [+0.02923, +0.12270] |

Each nonempty 60 km cell × UTC week gets equal weight. All values are in °C. Differences use unrounded Fourier minus Lloyd scores. Positive values favor Lloyd. Intervals are descriptive. Development informed the comparison. P is primary, T and G are secondary. No pooling or equivalence claim.

![Paired differences in error across four separate populations](figures/02-transfer.svg)

![The last eight Fourier bytes increase error in Orne](figures/03-prefixes.svg)

**More detail can hurt.** In Orne, extending the Fourier message from 16 to 24 bytes increased MAE from 0.92344 to 0.96671 °C. Every earlier byte stayed identical. Fourier also changed less under quantization than Lloyd, yet had higher physical error there.

**Learning the last twelve functions did not help.** All five seeds of the 384-parameter joint model had higher MAE than Fourier on each of P, T and G. This comparison concerns one model and training protocol on a limited set of geometries.

## Engineering trade-offs

- **Transmission.** Four successive Fourier responses cost 9, 12, 16 and 24 cumulative bytes. Resending each payload costs 37 bytes with shared metadata. Full deduplication removes that gap. Lloyd also supports progressive bit planes.
- **Setup.** With geometry and decoder rules shared, the first packet plus scales costs 88 bytes for Fourier or 56 bytes with Lloyd levels. [Profile IDs](docs/reproduction.md) separate codec families within the existing header.
- **Local CPU.** In the historical benchmark, a fixed batch of 64 queries took 6.666 µs for Fourier and 11.958 µs for optimized Lloyd at the median on development. Four Fourier responses took 22.667 µs. Network and physical acquisition costs were unmeasured.

[Prefix curves, learned functions and CPU costs](docs/evidence.md) · [Protocol and limitations](docs/reproduction.md) · [Aggregate checks](tools/verify.py) · [Source and rights review](docs/rights.md)

Source data from Météo-France, [hourly climatological observations](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires), archive updates 24–25 June 2026, Open Licence 2.0. Independent analysis of simultaneous interpolation. No station records or checkpoints are distributed. See [data attribution](docs/attribution.md).

## License and citation

[Apache-2.0](LICENSE) covers original code and configuration. [CC BY 4.0](docs/CC-BY-4.0.txt) covers original text and figures. See [license scope](docs/licensing.md) and [citation](CITATION.cff).
