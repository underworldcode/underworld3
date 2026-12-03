"""Build the Underworld3 presentations with MkSlides (reveal.js).

    pixi run -e slides docs-slides         # decks only, into docs/presentations/_build
    pixi run -e slides docs-slides-serve   # live preview while editing:
                                           #   docs-slides-serve [NAME] [--addr=host:port]
    pixi run -e dev docs-build             # the Sphinx docs, then the decks into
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
import time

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


def stage_deck(deck: pathlib.Path, stage: pathlib.Path) -> None:
    """Write the deck (maths escaped), its stylesheet and its figures into stage."""
    stage.mkdir(parents=True, exist_ok=True)
    (stage / deck.name).write_text(protect_math(deck.read_text()))
    shutil.copytree(HERE / "css", stage / "css", dirs_exist_ok=True)
    (stage / "figures").mkdir(exist_ok=True)
    for name in sorted(set(re.findall(r"figures/([\w.-]+)", deck.read_text()))):
        src = HERE / "figures" / name
        if not src.exists():
            print(f"{deck.name}: figures/{name} is not in {src.parent.relative_to(ROOT)}", file=sys.stderr)
            continue
        shutil.copy2(src, stage / "figures" / name)


def build_deck(deck: pathlib.Path, out: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        stage = pathlib.Path(tmp)
        stage_deck(deck, stage)
        subprocess.run(["mkslides", "build", str(stage), "-f", str(HERE / "mkslides.yml"), "-d", str(out)],
                       check=True, capture_output=True)
    print(f"built {out.relative_to(ROOT)}/")


def serve(name: str | None, addr: str) -> None:
    """Live preview: stage one deck, serve it with mkslides (which reloads the
    browser on change), and re-stage whenever the deck, the stylesheet or a
    figure is saved. Ctrl-C stops it."""
    decks = [d for d in sorted(HERE.glob("*.md")) if d.name != "README.md"]
    deck = next((d for d in decks if d.stem == name), None) if name else decks[0]
    if deck is None:
        sys.exit(f"no deck {name}.md; decks: {', '.join(d.stem for d in decks)}")
    stage = HERE / "_stage" / deck.stem
    if stage.exists():
        shutil.rmtree(stage)
    stage_deck(deck, stage)

    def watched() -> dict:
        files = [deck, *(HERE / "css").glob("*"), *(HERE / "figures").glob("*.svg")]
        return {f: f.stat().st_mtime for f in files if f.is_file()}

    seen = watched()
    proc = subprocess.Popen(["mkslides", "serve", str(stage), "-f", str(HERE / "mkslides.yml"), "-a", addr])
    print(f"serving {deck.name} at http://{addr}/ (edit and save; Ctrl-C to stop)", flush=True)
    try:
        while proc.poll() is None:
            time.sleep(0.5)
            now = watched()
            if now != seen:
                seen = now
                stage_deck(deck, stage)
                print(f"re-staged {deck.name}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()


def main(out: pathlib.Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    for deck in sorted(HERE.glob("*.md")):
        if deck.name != "README.md":
            build_deck(deck, out / deck.stem)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--serve":
        rest = args[1:]
        addr = next((a.split("=", 1)[1] for a in rest if a.startswith("--addr=")), "localhost:8000")
        names = [a for a in rest if not a.startswith("--")]
        serve(names[0] if names else None, addr)
    else:
        main(ROOT / (args[0] if args else "docs/presentations/_build"))
