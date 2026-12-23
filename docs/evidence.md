# Evidence and limits

The unit of prediction is a simultaneous temperature at a hidden location. C counts nominal input slots, K the ordered coefficients and B the bits per coefficient. Every comparison below uses an installed profile. No query enters site selection or the encoder.

## A stronger baseline

[Packet layouts (PDF)](../figures/01-packets.pdf) · [Paired differences (PDF)](../figures/02-transfer.pdf)

The [development frontier](../results/baseline.json) compares profiles whose worst-case size fits 24 bytes. Among tested lossless designs, C10 int16 scores 0.97766 °C and C14 packed into 11 bits scores 0.92323 °C. Both use altitude-adjusted kriging. Lossy C40 uses a different geometry and residual kriging. It nearly closes the gap to Fourier on development. The four-bit C32 control scores 0.82265 °C there, but was selected after seeing those results. It cannot replace the frozen comparator.

| Population | Candidates | Admitted | Active | Common hours | Valid target-hours | Cell-weeks |
|:---|---:|---:|---:|---:|---:|---:|
| Development | 35 | 35 | 26 | 8,420 | 215,494 | 371 |
| P | 14 | 11 | 9 | 8,446 | 69,495 | 212 |
| T | 35 | 35 | 27 | 8,446 | 214,712 | 371 |
| G | 32 | 26 | 12 | 8,420 | 98,654 | 318 |

P has two cells favoring each method. Omitting one cell can reverse the sign. T also changes sign under individual target-hour weighting. On G all six differences and all leave-one-cell-out estimates favor Lloyd. Only 12 of 26 admitted sites contributed. G uses development-year contexts and measures geographic transfer. P and T share 2018 contexts. Neither secondary analysis provides an independent replication of P.

## Prefix identity and accuracy

![Four panels showing the four byte budgets and the upturn in Orne](../figures/03-prefixes.svg)

[Vector PDF](../figures/03-prefixes.pdf). Lower is better. Each panel holds C43 and the scale table fixed. In G, adding eight coefficients raises the macro error by 0.04327 °C. A triangular factor preserves the earlier message. The decoded affine coefficients can change when more columns enter the joint reconstruction. A separate residual fit in the reference kernels freezes the affine term.

| G, °C | Fourier | Lloyd |
|:---|---:|---:|
| Macro MAE before quantization | 0.96340 | 0.87387 |
| Macro MAE after quantization | 0.96671 | 0.89075 |
| Mean absolute prediction change per pair | 0.07079 | 0.20740 |
| Physical absolute error p99 | 4.31710 | 4.13970 |
| Within-cell contrast RMSE | 1.12810 | 1.16526 |

The prediction change compares each decoder with its own full-precision output. Physical error uses the observed temperature. A codec can preserve a weaker prediction more faithfully. Contrast root mean square error (RMSE) weights simultaneous unordered pairs within a cell. The zero-contrast predictor already reaches 1.12825 °C in G, so this diagnostic offers little evidence that Fourier recovers local detail.

## Learned spatial functions

![Three sampled basis maps, effective ranks and fifteen seed-level scores](../figures/04-basis.svg)

[Vector PDF](../figures/04-basis.pdf) · [Grid and spectra](../results/field.json). Left to right, the first three normalized learned columns for seed 11 on a 44 × 32 grid at 100 m, north up. The seed illustrates one fit. Each function has its fitted affine component removed and is divided by the square root of its mean squared residual plus 1e-5 on the training geometry. East increases to the right and north upward. The diverging scale clips display values at ±3. These are functions with no temperature units. No station locations are plotted. The dots run from seed 11 to 71 left to right within each group. Horizontal segments show Fourier.

Effective rank is exp(−Σ p log p), where p is the fraction of total squared singular value per mode on the training geometry. Across five fits, the twelve columns have effective rank 1.92 to 2.94. Redundancy or unstable extrapolation could contribute to poor transfer. Neither explanation follows from these plots alone. Individual columns are not identifiable across fits. All five seeds share the same data. The fifteen comparisons are correlated.

## Costs of reusable messages

![Single-response CPU timings and cumulative cost through four requests](../figures/05-cost.svg)

[Vector PDF](../figures/05-cost.pdf) · [Timings](../results/timing.json) · [Paired replay](../results/paired.json) · [Stream accounting](../results/streams.json)

The left panel uses the optimized packet codec. The right uses most-significant-bit planes, with different intermediate reconstructions and the same final direct reconstruction. These historical measurements predate the public packet validation checks. The timing window includes encoding, local serialization, unpacking, cache lookups or builds and prediction. It excludes the installed catalogue and initial table construction. Each point is the median of five trace medians, 512 consecutive supported snapshots per trace, 64 locations per batch. Only the first pass is plotted. Fixed repeats a grid, mixed alternates fixed and shifted grids, new shifts every batch. Each method gets 256 KiB for mask state, split equally between encoder and decoder for Fourier, plus 512 KiB for queries. Accounting covers array payloads and keys, excluding Python object overhead.

Fourier's one-shot median was lower in all ten paired traces per scenario including replay. Its fixed-grid p95 was lower in eight of ten. Tail rankings depend on caches and implementation. Timing data come from the development machine, Apple ARM64 with single-thread settings requested. The synthetic benchmark exercises those paths with different inputs and cannot reproduce wall-clock numbers.

At 16 bytes, Fourier already answers at K8 with development MAE 0.88045 °C. Lloyd has one full plane at 14 bytes and scores 1.26281 °C. Complete stages take 9/14/19/24 bytes. A hypothetical link at 1,000 bytes per second with no framing delay or round trip would deliver the full 24 bytes in 24 ms. That arithmetic describes a scenario only.

The profile ID presumes a shared registry and known snapshot order. With geometry, selection, decoder code and framing already installed, sending the float32 scales once adds 64 bytes for Fourier, while eight float32 centroids add 32 for Lloyd. The first totals are then 88 and 56 bytes. A fully standalone transfer must also convey geometry, slot order and algorithm conventions. No universal cold-start size is claimed.
