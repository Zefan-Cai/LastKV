"""Unit tests for scripts/extract_release_notes.py and version consistency."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "extract_release_notes.py"


def test_extract_all_changelog_releases():
    for tag, expected_snippet in [
        ("v0.1.0", "Initial Unified Open-Source Release"),
        ("v0.2.0", "Zero-Tax Short-Context Native Fast Path"),
        ("v0.3.0", "ninehills/llm-perf-bench"),
    ]:
        cmd = [sys.executable, str(SCRIPT), tag]
        if tag == "v0.3.0":
            cmd.append("--verify-version")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert expected_snippet in proc.stdout, (tag, proc.stdout[:200])
        assert not proc.stdout.strip().endswith("---")


def test_missing_tag_fails():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "v99.99.99"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
