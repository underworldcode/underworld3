# Working in the tests

The root [`AGENTS.md`](../AGENTS.md) applies here in full, and the
[Style Charter](../docs/developer/UW3_STYLE_CHARTER.md) §8 is the governing text for what
a test must assert. These are the working conventions.

Files are `tests/test_NNNN_description.py` and carry both a level
(`level_1`/`level_2`/`level_3`) and a tier (`tier_a`/`tier_b`/`tier_c`). The number sets
a broad sequence; a shared number is not a conflict.

```bash
pytest -m "level_1 and tier_a"     # quick
pytest -m "tier_a or tier_b"       # full validation
```

Tier A is hardened and reviewed, safe to build code around. Every bug fix ships the
regression test that would have caught it, written first and shown to fail; such a proven
test starts at tier B, so it gates. Tier C is only for a test not yet proven, so it cannot
derail the code. Validate a new test's own correctness before changing library code to
satisfy it.

Every test file is reachable from a glob in `scripts/test.sh`;
`scripts/check_test_coverage.py` enforces it.

Tiers in full: [`TESTING-RELIABILITY-SYSTEM.md`](../docs/developer/TESTING-RELIABILITY-SYSTEM.md).
