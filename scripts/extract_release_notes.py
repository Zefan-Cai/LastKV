#!/usr/bin/env python3
"""Extract release notes for a given SemVer tag from CHANGELOG.md.

Usage:
    python scripts/extract_release_notes.py v0.3.0 [--verify-version]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def normalize_version(tag: str) -> str:
    v = tag.strip()
    if v.startswith("v"):
        v = v[1:]
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", v):
        raise ValueError(f"Invalid SemVer tag/version: {tag!r}")
    return v


def extract_notes(changelog_text: str, version: str) -> str:
    pattern = re.compile(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(changelog_text)
    if not match:
        raise KeyError(f"Section '## [{version}]' not found in CHANGELOG.md")
    body = match.group(1).strip()
    # Trim trailing horizontal rules used between changelog entries.
    body = re.sub(r"\n+---\s*$", "", body).strip()
    if not body:
        raise ValueError(f"Section '## [{version}]' in CHANGELOG.md is empty")
    return body


def verify_repo_versions(root: Path, expected: str) -> None:
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, flags=re.MULTILINE)
    if not m_py:
        raise ValueError("Could not locate version in pyproject.toml")
    if m_py.group(1) != expected:
        raise ValueError(
            f"pyproject.toml version {m_py.group(1)!r} != tag version {expected!r}"
        )

    init_py = (root / "lastkv" / "__init__.py").read_text(encoding="utf-8")
    m_init = re.search(r'^__version__\s*=\s*"([^"]+)"', init_py, flags=re.MULTILINE)
    if not m_init:
        raise ValueError("Could not locate __version__ in lastkv/__init__.py")
    if m_init.group(1) != expected:
        raise ValueError(
            f"lastkv/__init__.py __version__ {m_init.group(1)!r} != tag version {expected!r}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="Release tag or version (e.g. v0.3.0 or 0.3.0)")
    parser.add_argument(
        "--changelog",
        type=Path,
        default=ROOT / "CHANGELOG.md",
        help="Path to CHANGELOG.md",
    )
    parser.add_argument(
        "--verify-version",
        action="store_true",
        help="Assert pyproject.toml and lastkv/__init__.py match the tag version",
    )
    args = parser.parse_args(argv)

    version = normalize_version(args.tag)
    if args.verify_version:
        verify_repo_versions(ROOT, version)
    notes = extract_notes(args.changelog.read_text(encoding="utf-8"), version)
    sys.stdout.write(notes + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
