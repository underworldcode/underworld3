#!/usr/bin/env python3
"""Deprecated-pattern scanner for the UW3 style gates (stdlib only).

Enforces the cheapest-to-check rules of ``docs/developer/UW3_STYLE_CHARTER.md``
on ``src/`` (and, for ``field-number`` alone, on ``tests/`` and ``docs/``):

- ``access-context`` (Charter S7): ``with mesh.access(...)`` / ``with
  swarm.access(...)`` context-manager data access. New code uses the ``array``
  property directly.
- ``mesh-data`` (Charter S7): ``mesh.data`` as a coordinate read. New code uses
  ``mesh.X.coords``.
- ``hedging-name`` (Charter S3): ``def maybe_*`` / ``def try_*`` / ``def do_*``
  (and single-underscore-private forms). Names state what a thing IS or DOES.
- ``except-pass`` (Charter S4): an ``except ...:`` block whose body is ``pass``
  with no comment nearby. Every intentional swallow states its sanctioned
  failure mode.
- ``field-number`` (Charter S6): a variable's ``field_id`` (its index on the
  mesh DM) used as a solver's field number: ``add_condition(`` whose first
  argument ends in ``.field_id``, ``f_id=`` given one anywhere in a call, and
  ``f_id`` compared with a ``.field_id`` by ``==`` or ``!=``. Also gated on ``tests/``
  and ``docs/``, since users copy the examples.
  Not flagged, because they stay on the mesh DM:
  ``mesh.dm.createSubDM([p.field_id])`` and the auxiliary offsets in
  ``_jitextension.py``.
- ``internal-label`` (public text, not a Charter clause): a working list's
  row label, the word UNFILED in any case followed by a number (also with
  ``item``/``row`` or a ``#``, ``_``, ``-`` or ``:`` between), in any text file
  git tracks under ``src/``, ``tests/``, ``docs/``, ``scripts/``,
  ``.github/`` or at the top level. Code, docstrings and docs are public:
  cite the GitHub issue or PR instead. Comments are scanned too, and a label
  broken across a line end is seen. Never allowlisted. Session codes are a
  review rule, not checked here: their patterns collide with mathematics
  (a Sobolev space, a continuity class, a parameter name).

Detection is line-based and deliberately simple so any contributor can read
this file and predict what it flags:

- Lines whose first non-space character is ``#`` are skipped entirely
  (commented-out legacy code does not trip the gate; Charter S4 says to delete
  it, but that is a review matter, not a machine gate).
- ``field-number`` reads the ``add_condition(`` call across line breaks, so a
  first argument on the line after the bracket is seen; the hit is reported on
  the line of the call. Whole-line comments inside the call are skipped. In a
  notebook only a call written on one line is seen.
- ``except-pass`` heuristic: an ``except`` header line followed (skipping
  blank lines) by a bare ``pass``, with no ``#`` comment on the line before
  the ``except``, the ``except`` line, the ``pass`` line, or the line after
  the ``pass``. A comment anywhere in that window counts as a stated failure
  mode.
- NOT scanned (documented exclusions): ``self.data`` inside Mesh methods
  (cannot be distinguished reliably from legitimate variable ``.data`` by a
  line scanner) and ``.data`` / ``.access`` mentions inside strings or
  docstrings other than those matching the patterns above.

Allowlist ratchet
-----------------
Existing legacy hits are recorded in ``scripts/deprecated_pattern_allowlist.txt``
as ``path:pattern-id`` lines. A hit is allowed if its file+pattern pair is
listed. The allowlist may only SHRINK: fix the code your PR adds; only a
maintainer adds entries. When a file is cleaned up, remove its entries — the
scanner warns about stale (unused) entries so they are not forgotten.

Usage
-----
    python scripts/check_deprecated_patterns.py                # gate src/ (+ tests/, docs/ for field-number)
    python scripts/check_deprecated_patterns.py --include-docs # + docs report
    python scripts/check_deprecated_patterns.py --no-allowlist # raw inventory
    python scripts/check_deprecated_patterns.py PATH [PATH...] # custom roots

Exit status: 0 when every hit under the gated roots is allowlisted,
1 otherwise. The docs report never affects the exit status; a ``field-number``
hit under ``docs/`` is gated, not reported.
"""

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ALLOWLIST = Path(__file__).resolve().parent / "deprecated_pattern_allowlist.txt"

SOURCE_SUFFIXES = {".py", ".pyx"}
DOCS_SUFFIXES = {".py", ".md", ".ipynb"}

CHARTER = "docs/developer/UW3_STYLE_CHARTER.md"

# internal-label: scanned over whole files, comments included
INTERNAL_LABEL_RE = re.compile(
    r"\bunfiled[\s_#:-]*(?:(?:items?|rows?)\s+)?#?\d", re.IGNORECASE
)
INTERNAL_LABEL_ROOTS = ("src", "tests", "docs", "scripts", ".github")
INTERNAL_LABEL_SUFFIXES = {
    ".py", ".pyx", ".pxd", ".md", ".rst", ".ipynb", ".sh", ".txt", ".typ",
    ".toml", ".yml", ".yaml", ".cfg", ".json",
}
INTERNAL_LABEL_GUIDANCE = (
    "public text",
    "cite the GitHub issue or PR (#NNNN), or file an issue for open work",
)

# pattern-id -> (compiled regex, Charter section, replacement guidance)
LINE_PATTERNS = {
    "access-context": (
        re.compile(r"\bwith\s+[\w.]+\.access\("),
        "S7",
        "use the variable's .array / .data property directly",
    ),
    "mesh-data": (
        re.compile(r"\bmesh\.data\b"),
        "S7",
        "use mesh.X.coords for coordinates",
    ),
    "hedging-name": (
        re.compile(r"\bdef\s+_?(maybe|try|do)_\w+"),
        "S3",
        "name the function for what it DOES (no maybe_/try_/do_ prefixes)",
    ),
    "field-number": (
        re.compile(
            r"\bf_id\s*[!=]=\s*[\w.\[\]]*\.field_id\b"
            r"|\.field_id\s*[!=]=\s*(?:\w+\.)*f_id\b"
            r"|\bf_id\s*=(?!=)\s*[\w.\[\]]*\.field_id\b"
        ),
        "S6",
        "a solver's field number is on its own DM (velocity 0, pressure 1, "
        "multipliers from 2); never a variable's mesh-DM field_id",
    ),
}

# The patterns gated on tests/ and docs/ as well as on src/.
EVERYWHERE_PATTERNS = {"field-number"}

ADD_CONDITION_RE = re.compile(
    r"\badd_condition\(\s*[\w.\[\]]*\.field_id\s*[,)]"
)

EXCEPT_RE = re.compile(r"^\s*except(\s+[^:]+)?:\s*(#.*)?$")
PASS_RE = re.compile(r"^\s*pass\s*(#.*)?$")


def is_comment_line(line):
    stripped = line.lstrip()
    return stripped.startswith("#")


def scan_file(path):
    """Return a list of (pattern_id, line_number, line_text) hits in one file."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        print(f"WARNING: could not read {path}: {exc}", file=sys.stderr)
        return []

    hits = []
    for lineno, line in enumerate(lines, start=1):
        if is_comment_line(line):
            continue
        for pattern_id, (regex, _section, _fix) in LINE_PATTERNS.items():
            if regex.search(line):
                hits.append((pattern_id, lineno, line.strip()))

    hits.extend(scan_except_pass(lines))
    hits.extend(scan_add_condition(lines))
    return hits


def scan_add_condition(lines):
    """Find `add_condition(` calls whose first argument ends in `.field_id`,
    with the argument on the call's line or on a later one."""
    kept = [(n, line) for n, line in enumerate(lines, start=1)
            if not is_comment_line(line)]
    text = "\n".join(line for _n, line in kept)
    hits = []
    for match in ADD_CONDITION_RE.finditer(text):
        row = text.count("\n", 0, match.start())
        hits.append(("field-number", kept[row][0], " ".join(match.group(0).split())))
    return hits


def scan_except_pass(lines):
    """Find `except ...:` blocks whose body is a bare `pass` with no comment
    on the line before the except, the except line, the pass line, or the
    line after the pass."""
    hits = []
    for i, line in enumerate(lines):
        if not EXCEPT_RE.match(line):
            continue
        # Find the first non-blank line after the except header.
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j >= len(lines) or not PASS_RE.match(lines[j]):
            continue
        window = [lines[i - 1] if i > 0 else "", line, lines[j],
                  lines[j + 1] if j + 1 < len(lines) else ""]
        if any("#" in w for w in window):
            continue
        hits.append(("except-pass", i + 1, line.strip() + " ... pass"))
    return hits


def collect_files(roots, suffixes):
    files = []
    for root in roots:
        if root.is_file():
            if root.suffix in suffixes:
                files.append(root)
            continue
        files.extend(p for p in sorted(root.rglob("*")) if p.suffix in suffixes)
    return files


def scan_internal_labels(path):
    """Return (pattern_id, line_number, line_text) for each internal row label
    in one file, comments included; a label broken across a line end counts."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"WARNING: could not read {path}: {exc}", file=sys.stderr)
        return []
    lines = text.split("\n")      # the line count below counts "\n" only
    hits = []
    for match in INTERNAL_LABEL_RE.finditer(text):
        lineno = text.count("\n", 0, match.start()) + 1
        hits.append(("internal-label", lineno, lines[lineno - 1].strip()))
    return hits


def internal_label_files(roots):
    """The text files the internal-label check reads. By default, the files git
    tracks under the public trees and at the top level; given ``roots``, every
    text file under them. Environments and build output are skipped."""
    import subprocess

    if not roots:
        try:
            listed = subprocess.run(
                ["git", "ls-files", "-z", "--", *INTERNAL_LABEL_ROOTS, ":(glob)*"],
                cwd=REPO_ROOT, capture_output=True, check=True,
            ).stdout.decode("utf-8", "replace").split("\0")
            return [REPO_ROOT / name for name in listed
                    if name and Path(name).suffix in INTERNAL_LABEL_SUFFIXES
                    and (REPO_ROOT / name).is_file()
                    and not (REPO_ROOT / name).is_symlink()]   # its target is listed
        except (OSError, subprocess.CalledProcessError):
            roots = [REPO_ROOT / name for name in INTERNAL_LABEL_ROOTS]
            roots += [p for p in sorted(REPO_ROOT.iterdir())
                      if p.is_file() and p.suffix in INTERNAL_LABEL_SUFFIXES]
    skipped = {".pixi", "build", "_build", "__pycache__", ".git", "node_modules",
               "site-packages"}
    files = []
    for root in (Path(r).resolve() for r in roots):
        if not root.exists():
            continue
        for p in collect_files([root], INTERNAL_LABEL_SUFFIXES):
            # skip by the parts below the root given, not the root's own path
            below = p.relative_to(root).parts if p != root else ()
            if not skipped.intersection(below) and not p.is_symlink():
                files.append(p)
    return files


def load_allowlist(path):
    """Return the set of allowed `path:pattern-id` keys."""
    allowed = set()
    if not path.exists():
        return allowed
    for raw in path.read_text(encoding="utf-8").splitlines():
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        allowed.add(entry)
    return allowed


def relative_key(path):
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def report_hits(all_hits, header):
    print(header)
    for file_key, pattern_id, lineno, text in all_hits:
        if pattern_id == "internal-label":
            section, fix = INTERNAL_LABEL_GUIDANCE
            print(f"  {file_key}:{lineno}: [{pattern_id}] {text}")
            print(f"      {section}: {fix}")
            continue
        _regex, section, fix = LINE_PATTERNS.get(
            pattern_id, (None, "S4", "state the sanctioned failure mode in a comment")
        )
        print(f"  {file_key}:{lineno}: [{pattern_id}] {text}")
        print(f"      Charter {section}: {fix}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Scan for Charter-banned deprecated patterns (see module docstring)."
    )
    parser.add_argument(
        "paths", nargs="*", type=Path,
        help="Roots to gate (default: src/). Files or directories.",
    )
    parser.add_argument(
        "--allowlist", type=Path, default=DEFAULT_ALLOWLIST,
        help="Allowlist file of path:pattern-id lines (shrink-only).",
    )
    parser.add_argument(
        "--no-allowlist", action="store_true",
        help="Ignore the allowlist: print the raw inventory (used to seed it).",
    )
    parser.add_argument(
        "--include-docs", action="store_true",
        help="Also scan docs/ and report hits there (report only, never fails).",
    )
    args = parser.parse_args(argv)

    roots = args.paths or [REPO_ROOT / "src"]
    files = collect_files(roots, SOURCE_SUFFIXES)

    hits = []  # (file_key, pattern_id, lineno, text)
    for path in files:
        file_key = relative_key(path)
        for pattern_id, lineno, text in scan_file(path):
            hits.append((file_key, pattern_id, lineno, text))
    if not args.paths:
        for path in (collect_files([REPO_ROOT / "tests"], SOURCE_SUFFIXES)
                     + collect_files([REPO_ROOT / "docs"], DOCS_SUFFIXES)):
            file_key = relative_key(path)
            for pattern_id, lineno, text in scan_file(path):
                if pattern_id in EVERYWHERE_PATTERNS:
                    hits.append((file_key, pattern_id, lineno, text))

    allowed = set() if args.no_allowlist else load_allowlist(args.allowlist)
    blocked = [h for h in hits if f"{h[0]}:{h[1]}" not in allowed]

    # internal labels: gated everywhere, never allowlisted
    labels = []
    for path in internal_label_files(args.paths):
        file_key = relative_key(path)
        for pattern_id, lineno, text in scan_internal_labels(path):
            labels.append((file_key, pattern_id, lineno, text))
    # Stale-entry accounting only makes sense for the default full-src scan;
    # a partial scan would misreport everything unscanned as stale.
    if args.paths:
        stale = []
    else:
        used_keys = {f"{h[0]}:{h[1]}" for h in hits}
        stale = sorted(allowed - used_keys)

    if blocked:
        report_hits(blocked, "Deprecated patterns found (not in allowlist):")
        print()
        print(f"FAIL: {len(blocked)} hit(s) across {len({h[0] for h in blocked})} file(s).")
        print(f"These patterns are banned by {CHARTER}.")
        print("Fix the code rather than extending the allowlist:")
        print(f"  {args.allowlist.name} records pre-existing legacy hits only")
        print("  and may only SHRINK (maintainer-approved entries only).")
    else:
        n_allowed = len(hits)
        print(f"OK: no new deprecated patterns ({n_allowed} known legacy hit(s) allowlisted).")

    if stale:
        print()
        print("NOTE: stale allowlist entries (no longer any hits) — please remove:")
        for entry in stale:
            print(f"  {entry}")

    print()
    if labels:
        report_hits(labels, "Internal row labels in public text:")
        print()
        print(f"FAIL: {len(labels)} internal label(s) across "
              f"{len({h[0] for h in labels})} file(s). Cite the GitHub issue or PR")
        print("(#NNNN) instead; for open work without one, file an issue.")
    else:
        print("OK: no internal row labels in public text.")

    if args.include_docs:
        docs_files = collect_files([REPO_ROOT / "docs"], DOCS_SUFFIXES)
        docs_hits = []
        for path in docs_files:
            file_key = relative_key(path)
            for pattern_id, lineno, text in scan_file(path):
                if pattern_id not in EVERYWHERE_PATTERNS:
                    docs_hits.append((file_key, pattern_id, lineno, text))
        print()
        if docs_hits:
            report_hits(docs_hits, f"docs/ report (informational only, {len(docs_hits)} hit(s)):")
        else:
            print("docs/ report: clean.")

    return 1 if blocked or labels else 0


if __name__ == "__main__":
    sys.exit(main())
