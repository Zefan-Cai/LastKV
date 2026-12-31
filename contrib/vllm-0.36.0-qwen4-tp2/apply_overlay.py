#!/usr/bin/env python3
"""Apply / revert the vLLM 0.36.0 LastKV Qwen4 TP>1 overlay onto a vLLM package directory.

Usage:
    python apply_overlay.py --vllm-dir /path/to/site-packages/vllm
    python apply_overlay.py --vllm-dir /path/to/site-packages/vllm --revert
    python apply_overlay.py --vllm-dir /path/to/site-packages/vllm --status

The overlay files live under ./overlay/vllm/... relative to this script. The upstream
`ops/qsa_lastkv.py` (unchanged from lastkv/integrations/vllm/qwen4_overlay/) is copied from this
repository as well.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OVERLAY = HERE / "overlay" / "vllm"
REPO_ROOT = HERE.parents[1]
UPSTREAM_QSA_LASTKV = (
    REPO_ROOT
    / "lastkv"
    / "integrations"
    / "vllm"
    / "qwen4_overlay"
    / "models"
    / "qwen4_exp"
    / "nvidia"
    / "ops"
    / "qsa_lastkv.py"
)
BACKUP_SUFFIX = ".orig_before_lastkv"
MANIFEST = ".lastkv_036_tp_manifest.json"


def overlay_files() -> list[tuple[Path, str]]:
    """(source file, path relative to the vLLM package root)."""
    out = []
    for src in sorted(OVERLAY.rglob("*.py")):
        rel = src.relative_to(OVERLAY).as_posix()
        out.append((src, rel))
    if UPSTREAM_QSA_LASTKV.is_file():
        rel = "models/qwen4_exp/nvidia/ops/qsa_lastkv.py"
        out.append((UPSTREAM_QSA_LASTKV, rel))
    else:
        print(f"WARNING: upstream qsa_lastkv.py not found at {UPSTREAM_QSA_LASTKV}; copy it manually.")
    return out


def apply(vllm_dir: Path, dry_run: bool) -> None:
    manifest_path = vllm_dir / MANIFEST
    existing = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    patched = set(existing.get("patched_files", []))
    created = set(existing.get("created_files", []))
    files = overlay_files()
    for src, rel in files:
        dst = vllm_dir / rel
        if rel not in patched and rel not in created:
            (patched if dst.exists() else created).add(rel)
        if dry_run:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        backup = dst.with_name(dst.name + BACKUP_SUFFIX)
        if rel in patched and dst.exists() and not backup.exists():
            shutil.copy2(dst, backup)
        shutil.copy2(src, dst)
        print(("overlay " if rel in patched else "new     "), rel)
    if dry_run:
        print(f"dry run: {len(files)} files would be written to {vllm_dir}")
        return
    manifest_path.write_text(
        json.dumps(
            {"patched_files": sorted(patched), "created_files": sorted(created), "num_files": len(files)},
            indent=2,
        )
    )
    print(f"applied {len(files)} files to {vllm_dir}")
    print("NOTE: vLLM 0.36.0 only. Do not use on another version without re-checking imports.")


def revert(vllm_dir: Path) -> None:
    manifest_path = vllm_dir / MANIFEST
    if not manifest_path.is_file():
        print("no manifest found; nothing to revert")
        return
    manifest = json.loads(manifest_path.read_text())
    for rel in manifest.get("patched_files", []):
        dst = vllm_dir / rel
        backup = dst.with_name(dst.name + BACKUP_SUFFIX)
        if not backup.is_file():
            raise FileNotFoundError(f"missing backup: {backup}")
        shutil.copy2(backup, dst)
        backup.unlink()
        print("restored", rel)
    for rel in manifest.get("created_files", []):
        dst = vllm_dir / rel
        if dst.exists():
            dst.unlink()
            print("removed ", rel)
    manifest_path.unlink()
    print("reverted")


def status(vllm_dir: Path) -> None:
    manifest_path = vllm_dir / MANIFEST
    if not manifest_path.is_file():
        print("not installed")
        return
    manifest = json.loads(manifest_path.read_text())
    missing = [rel for _, rel in overlay_files() if not (vllm_dir / rel).is_file()]
    print(json.dumps({**manifest, "missing": missing}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vllm-dir", required=True, type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--revert", action="store_true")
    g.add_argument("--status", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    vllm_dir = args.vllm_dir.expanduser().resolve()
    if not (vllm_dir / "__init__.py").is_file():
        raise SystemExit(f"not a vllm package directory: {vllm_dir}")
    if args.revert:
        revert(vllm_dir)
    elif args.status:
        status(vllm_dir)
    else:
        apply(vllm_dir, args.dry_run)


if __name__ == "__main__":
    main()
