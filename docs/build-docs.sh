#!/usr/bin/env bash
# Build the Underworld3 documentation and presentations, as ReadTheDocs does:
# the Sphinx docs into docs/_build/html, then the reveal.js decks in
# docs/presentations into docs/_build/html/presentations.
#
#   ./docs/build-docs.sh      (equivalent to: pixi run -e dev docs-build)

set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
pixi run -e dev docs-build
echo "Docs:   docs/_build/html/index.html"
echo "Slides: docs/_build/html/presentations/"
