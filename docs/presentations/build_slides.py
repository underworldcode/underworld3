"""Build the Underworld3 presentations with MkSlides (reveal.js).

    pixi run -e dev docs-slides    # decks only, into docs/presentations/_build
    pixi run -e dev docs-build     # the Sphinx docs, then the decks into
                                   # docs/_build/html/presentations

Every NAME.md in this folder (except README.md) is a deck, built to NAME/ so
its URL does not change as decks are added. Decks reference figures as
`figures/NAME.svg`; those come from figures/ here, with their sources in
figures/src/.

Maths is written as ordinary LaTeX. reveal.js runs markdown before KaTeX, so
the build escapes the maths first (see protect_math). This is the same build
as the Computational Geodynamics Primer's decks.
"""
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MATH = re.compile(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$", re.S)


def protect_math(md: str) -> str:
    """Escape LaTeX so that reveal's markdown pass hands it to KaTeX intact.

    Markdown would eat it: `\\,` and `\\\\` lose a backslash, `_..._` becomes
    italics, and inside a display block a line of `=` or `- ...` turns into a
    heading or a list. Each display block is joined onto one line, and \\ _ *
    inside the maths are escaped.
    """
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("_", "\\_").replace("*", "\\*")

    def sub(m: re.Match) -> str:
        if m.group(1) is not None:
            return "$$" + esc(" ".join(line.strip() for line in m.group(1).strip().splitlines())) + "$$"
        return "$" + esc(m.group(2)) + "$"

    return MATH.sub(sub, md)


def build_deck(deck: pathlib.Path, out: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        stage = pathlib.Path(tmp)
        (stage / deck.name).write_text(protect_math(deck.read_text()))
        shutil.copytree(HERE / "css", stage / "css")
        (stage / "figures").mkdir()
        for name in sorted(set(re.findall(r"figures/([\w.-]+)", deck.read_text()))):
            src = HERE / "figures" / name
            if not src.exists():
                sys.exit(f"{deck.name}: figures/{name} is not in {src.parent.relative_to(ROOT)}")
            shutil.copy2(src, stage / "figures" / name)
        subprocess.run(["mkslides", "build", str(stage), "-f", str(HERE / "mkslides.yml"), "-d", str(out)],
                       check=True, capture_output=True)
    print(f"built {out.relative_to(ROOT)}/")


def main(out: pathlib.Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    for deck in sorted(HERE.glob("*.md")):
        if deck.name != "README.md":
            build_deck(deck, out / deck.stem)


if __name__ == "__main__":
    main(ROOT / (sys.argv[1] if len(sys.argv) > 1 else "docs/presentations/_build"))
