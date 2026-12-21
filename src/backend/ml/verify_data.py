"""Verify SHA-256 checksums of the data splits.

The expected values are fixed in the report (table 2.5). The script exits with
code 1 if any file differs, so it can be used in CI.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPECTED = {
    "data/processed/train.csv": "0a7734b072aa",
    "data/processed/val.csv": "2fa98cb154cb",
    "data/processed/test.csv": "89fe8be6613a",
    "data/processed/label_mapping.json": "acdc61d48577",
}


def main() -> int:
    """Compare the first 12 hex digits of each file hash with the expected value.

    Returns:
        0 if all files match, 1 otherwise.
    """
    bad = 0
    for rel, exp in EXPECTED.items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()[:12]
        ok = got == exp
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {rel}: {got}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
