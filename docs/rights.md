# Attribution and release review

Candidate only. No license grant for original code or content is made here.

## Data

Source data from Météo-France, [Données climatologiques de base horaires](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires), mainland France, archive updates 24–25 June 2026 UTC. See [per-file update times and hashes](../results/sources.json). The catalogue specifies [Etalab Open Licence 2.0](https://github.com/etalab/licence-ouverte/blob/master/LO.md). It allows reuse, adaptation, redistribution and commercial use subject to attribution including source and update date. Revisions may change records. Météo-France does not endorse this analysis.

See the [redistribution notice](attribution.md) and [full proposed texts and scope](proposals/README.md). No training weights, source archives or individual observations are distributed. A future weight release would require separate provenance, leakage and rights review.

## Small-cell review

The three matrices contain 19 profiles of mean absolute error per nonempty 60 km square and UTC week. P has 212 such intersections, T has 371 and G has 318. Each has 53 calendar groups of up to 168 hours, with only 24 possible hours in the last group. Block indices locate squares using the documented projection. The matrices contain no station key, exact site coordinates, timestamps of valid pairs, counts within an intersection, signed residuals or per-hour predictions. Profile indices refer to slots in an unpublished station catalogue. The three grid maps contain normalized functions.

A single active site can make a cell-week a site-specific weekly statistic. A public station catalogue could narrow likely identities. A sparsely observed week could even represent one absolute residual. The files alone do not identify which hour contributed or give the corresponding prediction. For one pair, a known prediction and an absolute residual constrain the target to two values. Additional known predictions or side information could disambiguate them. This is a linkage risk, not an anonymity guarantee. No external records were joined and no temperatures were inferred.

Retain the matrices to reproduce paired inference. Do not add fine-grained counts, masks, site mappings or per-hour predictions. If coarser disclosure is required, the smallest change for location linkage is to replace geographic block indices with consistent anonymous row labels and round-trip the verifier. That would weaken geographic auditability and would not prevent all linkage. Suppressing weeks would change verification of the frozen estimand.

## Dependencies and graphics

No dependency source, binaries, icons or font files are vendored. The [environment snapshot](../requirements.txt) lists build, runtime, test and figure packages. NumPy is BSD-based with additional notices. Optional PyTorch includes BSD, Apache, LLVM exception and other bundled terms. Matplotlib has its own PSF-derived license. Ruff, PyYAML and jsonschema use MIT terms. Inspect the distribution metadata and bundled notices for the exact wheels before packaging any runtime. [NumPy notices](https://numpy.org/doc/stable/license.html) · [PyTorch notices](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [Matplotlib license](https://matplotlib.org/stable/project/license.html) · [Ruff](https://github.com/astral-sh/ruff/blob/main/LICENSE).

SVG uses text with Arial, Helvetica and sans-serif fallbacks. PDF uses standard viewer fonts. No font program is embedded. The diagrams were drawn in code. The [writing](https://github.com/zlab-princeton-internal/writing-guide) and [figure](https://github.com/zlab-princeton-internal/figure-guide) guides informed presentation. No guide assets are reproduced. This inventory supports a release decision and is not legal advice.

For the pinned development environment the remaining dependency metadata groups as follows. This is a notice inventory, not a substitute for the license text shipped with each distribution.

| Terms or family | Packages |
|:---|:---|
| BSD family | contourpy, cycler, filelock, fsspec, Jinja2, kiwisolver, MarkupSafe, mpmath, networkx, python-dateutil, sympy, threadpoolctl |
| MIT | attrs, fonttools, jsonschema-specifications, pyparsing, referencing, rpds-py, setuptools |
| Other | packaging (Apache-2.0 or BSD-2-Clause), Pillow (MIT-CMU), typing-extensions (PSF-2.0), tzdata (Apache-2.0) |
