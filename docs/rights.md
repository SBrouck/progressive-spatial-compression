# Attribution and release review

Candidate only. No license grant for original code or content is made here.

## Data

Source data from Météo-France, [Données climatologiques de base horaires](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires), mainland France, archive updates 24–25 June 2026 UTC. See [per-file update times and hashes](../results/sources.json). The catalogue specifies [Etalab Open Licence 2.0](https://github.com/etalab/licence-ouverte/blob/master/LO.md). It allows reuse, adaptation, redistribution and commercial use subject to attribution including source and update date. Revisions may change records. Météo-France does not endorse this analysis.

Keep this attribution with redistributed tables and figures. Cell-week loss matrices, fitted scales, Lloyd levels, sampled functions and performance summaries are derived analytical products. Treat source obligations as continuing to apply. No exclusive claim over underlying facts. A cell can have a single active station. Even weekly losses should undergo a final small-cell review before public distribution. Suppressing them would narrow the offline verification claim. No source archives, station-level records, site identifiers, exact station positions, training checkpoints or execution receipts are included.

## Proposed scope pending approval

- Original Python and configuration files: [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). Before release, confirm authorship and third-party provenance, then add the full license text, scope and any required notices.
- Original prose and graphics: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Proposed credit is “Sacha Brouck, When Should We Transmit Observations Instead of Representations?” with a link to the eventual release, a link to the license and an indication of changes. Preserve the separate data credit. Leave upstream material under its existing terms.
- Weights: excluded. A later release requires an explicit scope decision, training provenance, review of possible station information leakage and a separate distribution notice. Neither proposed license automatically assigns rights in third-party material.

## Dependencies and graphics

No dependency source, binaries, icons or font files are vendored. The [environment snapshot](../requirements.txt) lists build, runtime, test and figure packages. NumPy is BSD-based with additional notices. Optional PyTorch includes BSD, Apache, LLVM exception and other bundled terms. Matplotlib has its own PSF-derived license. Ruff, PyYAML and jsonschema use MIT terms. Inspect the distribution metadata and bundled notices for the exact wheels before packaging any runtime. [NumPy notices](https://numpy.org/doc/stable/license.html) · [PyTorch notices](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [Matplotlib license](https://matplotlib.org/stable/project/license.html) · [Ruff](https://github.com/astral-sh/ruff/blob/main/LICENSE).

SVG uses text with Arial, Helvetica and sans-serif fallbacks. PDF uses standard viewer fonts. No font program is embedded. The diagrams were drawn in code. The [writing](https://github.com/zlab-princeton-internal/writing-guide) and [figure](https://github.com/zlab-princeton-internal/figure-guide) guides informed presentation. No guide assets are reproduced. This inventory supports a release decision and is not legal advice.

For the pinned development environment the remaining dependency metadata groups as follows. This is a notice inventory, not a substitute for the license text shipped with each distribution.

| Terms or family | Packages |
|:---|:---|
| BSD family | contourpy, cycler, filelock, fsspec, Jinja2, kiwisolver, MarkupSafe, mpmath, networkx, python-dateutil, sympy, threadpoolctl |
| MIT | attrs, fonttools, jsonschema-specifications, pyparsing, referencing, rpds-py, setuptools |
| Other | packaging (Apache-2.0 or BSD-2-Clause), Pillow (MIT-CMU), typing-extensions (PSF-2.0), tzdata (Apache-2.0) |
