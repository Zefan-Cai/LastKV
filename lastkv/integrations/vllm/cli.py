"""Safe, reversible ``lastkv-patch-vllm`` CLI for applying/reverting the vLLM V1 LastKV overlay."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

OVERLAY_VERSION = "vllm-v1-lastkv-qwen4-v2"
BACKUP_SUFFIX = ".orig_before_lastkv"
MANIFEST_NAME = ".lastkv_patch_manifest.json"


def get_overlay_dir() -> Path:
    return Path(__file__).resolve().parent / "qwen4_overlay"


def list_overlay_files(overlay_dir: Path | None = None) -> list[Path]:
    root = get_overlay_dir() if overlay_dir is None else Path(overlay_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"vLLM overlay directory not found: {root}")
    return sorted(
        p.relative_to(root)
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc")
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_vllm_dir(vllm_dir: str | Path | None = None) -> Path:
    if vllm_dir is not None:
        p = Path(vllm_dir).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Specified --vllm-dir does not exist: {p}")
        return p
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "Could not locate an installed `vllm` package. Install vLLM (`pip install lastkv[vllm]`) "
            "or pass `--vllm-dir /path/to/site-packages/vllm`."
        )
    return Path(list(spec.submodule_search_locations)[0]).resolve()


def apply_vllm_patch(
    vllm_dir: str | Path | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Apply the 9-file vLLM V1 LastKV overlay cleanly with idempotent backups."""
    target_root = discover_vllm_dir(vllm_dir)
    overlay_root = get_overlay_dir()
    rel_files = list_overlay_files(overlay_root)
    manifest_path = target_root / MANIFEST_NAME

    existing_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as fh:
            existing_manifest = json.load(fh)

    patched_files: list[str] = list(existing_manifest.get("patched_files", []))
    created_files: list[str] = list(existing_manifest.get("created_files", []))
    checksums: dict[str, str] = {}

    for rel in rel_files:
        rel_str = rel.as_posix()
        src = overlay_root / rel
        dst = target_root / rel
        backup = Path(str(dst) + BACKUP_SUFFIX)
        checksums[rel_str] = _sha256(src)

        if rel_str not in patched_files and rel_str not in created_files:
            if dst.exists():
                patched_files.append(rel_str)
            else:
                created_files.append(rel_str)

        if dry_run:
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel_str in patched_files and dst.exists() and not backup.exists():
            shutil.copy2(dst, backup)
        shutil.copy2(src, dst)

    manifest = {
        "overlay_version": OVERLAY_VERSION,
        "num_files": len(rel_files),
        "patched_files": sorted(set(patched_files)),
        "created_files": sorted(set(created_files)),
        "checksums": checksums,
    }
    if not dry_run:
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

    return {
        "vllm_dir": str(target_root),
        "dry_run": dry_run,
        **manifest,
    }


def revert_vllm_patch(
    vllm_dir: str | Path | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Revert the vLLM V1 LastKV overlay byte-for-byte and remove all added files."""
    target_root = discover_vllm_dir(vllm_dir)
    manifest_path = target_root / MANIFEST_NAME
    if not manifest_path.is_file():
        return {
            "vllm_dir": str(target_root),
            "reverted": False,
            "reason": "No LastKV patch manifest found; directory appears unpatched.",
            "restored_files": [],
            "removed_files": [],
        }

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    restored: list[str] = []
    removed: list[str] = []

    for rel_str in manifest.get("patched_files", []):
        dst = target_root / rel_str
        backup = Path(str(dst) + BACKUP_SUFFIX)
        if not backup.is_file():
            raise FileNotFoundError(f"Missing original backup for revert: {backup}")
        if not dry_run:
            shutil.copy2(backup, dst)
            backup.unlink()
        restored.append(rel_str)

    for rel_str in manifest.get("created_files", []):
        dst = target_root / rel_str
        if dst.exists():
            if not dry_run:
                dst.unlink()
                # Prune empty directories created solely for overlay files
                parent = dst.parent
                while parent != target_root and parent.is_dir():
                    try:
                        parent.rmdir()
                    except OSError:
                        break
                    parent = parent.parent
            removed.append(rel_str)

    if not dry_run and manifest_path.is_file():
        manifest_path.unlink()

    return {
        "vllm_dir": str(target_root),
        "dry_run": dry_run,
        "reverted": True,
        "restored_files": sorted(restored),
        "removed_files": sorted(removed),
    }


def vllm_patch_status(vllm_dir: str | Path | None = None) -> dict[str, Any]:
    """Inspect whether ``vllm_dir`` has the LastKV overlay installed cleanly."""
    target_root = discover_vllm_dir(vllm_dir)
    overlay_root = get_overlay_dir()
    rel_files = list_overlay_files(overlay_root)
    manifest_path = target_root / MANIFEST_NAME

    if not manifest_path.is_file():
        return {
            "vllm_dir": str(target_root),
            "installed": False,
            "overlay_version": OVERLAY_VERSION,
            "total_overlay_files": len(rel_files),
            "matching_files": 0,
            "mismatched_files": [],
            "missing_files": [],
        }

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    matching = 0
    mismatched: list[str] = []
    missing: list[str] = []
    for rel in rel_files:
        rel_str = rel.as_posix()
        src = overlay_root / rel
        dst = target_root / rel
        if not dst.is_file():
            missing.append(rel_str)
        elif _sha256(src) == _sha256(dst):
            matching += 1
        else:
            mismatched.append(rel_str)

    return {
        "vllm_dir": str(target_root),
        "installed": (matching == len(rel_files) and not missing and not mismatched),
        "overlay_version": manifest.get("overlay_version", OVERLAY_VERSION),
        "total_overlay_files": len(rel_files),
        "matching_files": matching,
        "patched_files": manifest.get("patched_files", []),
        "created_files": manifest.get("created_files", []),
        "mismatched_files": mismatched,
        "missing_files": missing,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lastkv-patch-vllm",
        description="Apply, check, or revert the LastKV vLLM V1 serving overlay.",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--apply", action="store_true", help="Apply the LastKV vLLM V1 overlay to vLLM.")
    action.add_argument("--revert", action="store_true", help="Revert vLLM byte-for-byte to its original files.")
    action.add_argument("--status", action="store_true", help="Check installation status and file checksums.")
    parser.add_argument(
        "--vllm-dir",
        type=str,
        default=None,
        help="Path to the installed `vllm` package directory (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without modifying files on disk.",
    )
    args = parser.parse_args(argv)

    if args.apply:
        res = apply_vllm_patch(args.vllm_dir, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0
    if args.revert:
        res = revert_vllm_patch(args.vllm_dir, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0
    res = vllm_patch_status(args.vllm_dir)
    print(json.dumps(res, indent=2))
    return 0 if res["installed"] else 1


if __name__ == "__main__":
    sys.exit(main())
