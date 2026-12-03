# Presentations

reveal.js slide decks about Underworld3, built with
[MkSlides](https://github.com/MartenBE/mkslides) and published with the
documentation at `presentations/NAME/`.

```bash
pixi run -e slides docs-slides   # decks only, into docs/presentations/_build
pixi run -e slides docs-slides-serve underworld3-fe-code   # live preview while editing
pixi run -e dev docs-build       # Sphinx docs, then the decks (what ReadTheDocs runs)
```

- Every `NAME.md` here (except this README) is a deck. `<--o-->` starts the
  next slide, `<--v-->` a slide below it (optional detail), and a line
  starting `Note:` begins the speaker notes (press S).
- Maths is ordinary LaTeX; `build_slides.py` escapes it so that reveal's
  markdown pass leaves it intact.
- Figures are `figures/NAME.svg`, with their sources in `figures/src/`. Drawn
  figures follow the `uw-line-diagrams` house style.
- Styling is `css/uw3-slides.css` (Jost, maroon titles).
- The decks build in the small `slides` pixi environment (Python 3.13 +
  MkSlides), separate from the PETSc stack.

The same toolchain builds the teaching decks of the Computational Geodynamics
Primer, e.g. *The finite element method: a first look*
(<https://anu-rses-education.github.io/Computational-Geodynamics-Primer/book/slides/fem-introduction/>).

The notebook-output slides of `underworld3-fe-code` are mock-ups of real
output: `figures/src/uw3-display.ipynb` runs the same commands, so the slides
can be checked against it after API changes. `figures/api-poisson.png` is a
screenshot of the API reference (ReadTheDocs, solvers → SNES_Poisson).
The screenshots in `underworld3-quickstart-ai` (`binder-notebook.png`,
`docs-usage-multigrid.png`, `docs-api-advdiff.png`) are cropped from
mybinder.org and ReadTheDocs; retake them when those pages change.
