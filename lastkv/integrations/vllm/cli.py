"""Safe, reversible ``lastkv-patch-vllm`` CLI for applying/reverting LastKV vLLM V1 overlays.

Supports both:
  - ``vllm-0.35`` (``lastkv/integrations/vllm/qwen4_overlay/`` — with TP>1 replicated QSA)
  - ``vllm-0.36`` (``contrib/vllm-0.36.0-qwen4-tp2/overlay/vllm/`` + shared ``qsa_lastkv.py`` —
    native vLLM 0.36.0 compatibility + TP>1 replicated QSA + compressed block-ID expansion)

Default ``--target auto`` inspects the target ``vllm`` installation and selects the matching
overlay automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

OVERLAY_VERSION = "vllm-v1-lastkv-qwen4-v3-tp"
BACKUP_SUFFIX = ".orig_before_lastkv"
MANIFEST_NAME = ".lastkv_patch_manifest.json"
VALID_TARGETS = ("auto", "vllm-0.35", "vllm-0.36")


def get_overlay_dir() -> Path:
    return Path(__file__).resolve().parent / "qwen4_overlay"


def get_vllm_036_overlay_dir() -> Path | None:
    """Locate the companion vLLM 0.36.0 TP>1 overlay inside a LastKV source checkout."""
    repo_root = Path(__file__).resolve().parents[3]
    cand = repo_root / "contrib" / "vllm-0.36.0-qwen4-tp2" / "overlay" / "vllm"
    return cand if cand.is_dir() else None


def detect_vllm_overlay_target(target_root: Path) -> str:
    """Detect whether ``target_root`` is a vLLM 0.36+ tree or a vLLM 0.35.x tree."""
    # 1. Authoritative check: parse explicit __version__ in vllm package files first.
    for ver_file in (target_root / "_version.py", target_root / "version.py", target_root / "__init__.py"):
        if ver_file.is_file():
            try:
                text = ver_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            m = re.search(r'__version__\s*=\s*["\'](\d+)\.(\d+)', text)
            if m:
                return "vllm-0.36" if (int(m.group(1)), int(m.group(2))) >= (0, 36) else "vllm-0.35"

    # 2. Structural fallback when version metadata is absent: check vLLM 0.36+ symbols
    # (`_LAYER_DIM_C` in v1/kv_cache_layout.py or absence of replayssm_utils).
    layout_py = target_root / "v1" / "kv_cache_layout.py"
    if layout_py.is_file():
        try:
            if "_LAYER_DIM_C" in layout_py.read_text(encoding="utf-8", errors="ignore"):
                return "vllm-0.36"
        except OSError:
            pass
    return "vllm-0.35"


def list_overlay_files(overlay_dir: Path | None = None) -> list[Path]:
    root = get_overlay_dir() if overlay_dir is None else Path(overlay_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"vLLM overlay directory not found: {root}")
    return sorted(
        p.relative_to(root)
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc")
    )


def resolve_overlay_entries(target: str) -> tuple[str, list[tuple[Path, Path]]]:
    """Return ``(resolved_target, [(src_abs_path, rel_path_in_vllm), ...])``."""
    base_035 = get_overlay_dir()
    if target == "vllm-0.36":
        overlay_036 = get_vllm_036_overlay_dir()
        if overlay_036 is None:
            raise FileNotFoundError(
                "vLLM 0.36.0 overlay not found at contrib/vllm-0.36.0-qwen4-tp2/overlay/vllm/. "
                "Run from a LastKV source checkout or pass --target vllm-0.35."
            )
        entries: list[tuple[Path, Path]] = [
            (overlay_036 / rel, rel) for rel in list_overlay_files(overlay_036)
        ]
        # Share the single canonical qsa_lastkv.py kernel file from qwen4_overlay/
        qsa_lastkv_rel = Path("models/qwen4_exp/nvidia/ops/qsa_lastkv.py")
        qsa_lastkv_src = base_035 / qsa_lastkv_rel
        if not qsa_lastkv_src.is_file():
            raise FileNotFoundError(f"Canonical qsa_lastkv.py missing: {qsa_lastkv_src}")
        if all(r != qsa_lastkv_rel for _, r in entries):
            entries.append((qsa_lastkv_src, qsa_lastkv_rel))
        entries.sort(key=lambda item: item[1].as_posix())
        return "vllm-0.36", entries

    return "vllm-0.35", [(base_035 / rel, rel) for rel in list_overlay_files(base_035)]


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
    target: str = "auto",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Apply the LastKV vLLM V1 overlay cleanly with idempotent byte-for-byte backups."""
    if target not in VALID_TARGETS:
        raise ValueError(f"Invalid --target {target!r}; expected one of {VALID_TARGETS}")

    target_root = discover_vllm_dir(vllm_dir)
    resolved_target = detect_vllm_overlay_target(target_root) if target == "auto" else target
    resolved_target, entries = resolve_overlay_entries(resolved_target)
    manifest_path = target_root / MANIFEST_NAME

    existing_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as fh:
            existing_manifest = json.load(fh)

    patched_files: list[str] = list(existing_manifest.get("patched_files", []))
    created_files: list[str] = list(existing_manifest.get("created_files", []))
    checksums: dict[str, str] = {}

    for src, rel in entries:
        rel_str = rel.as_posix()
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
        "overlay_target": resolved_target,
        "num_files": len(entries),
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
        "overlay_target": manifest.get("overlay_target", "vllm-0.35"),
        "restored_files": sorted(restored),
        "removed_files": sorted(removed),
    }


def vllm_patch_status(
    vllm_dir: str | Path | None = None,
    *,
    target: str = "auto",
) -> dict[str, Any]:
    """Inspect whether ``vllm_dir`` has the LastKV overlay installed cleanly."""
    target_root = discover_vllm_dir(vllm_dir)
    manifest_path = target_root / MANIFEST_NAME

    if not manifest_path.is_file():
        detected = detect_vllm_overlay_target(target_root) if target == "auto" else target
        resolved_target, entries = resolve_overlay_entries(detected)
        return {
            "vllm_dir": str(target_root),
            "installed": False,
            "overlay_version": OVERLAY_VERSION,
            "overlay_target": resolved_target,
            "total_overlay_files": len(entries),
            "matching_files": 0,
            "mismatched_files": [],
            "missing_files": [],
        }

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    saved_target = manifest.get("overlay_target", "vllm-0.35")
    resolved_target = saved_target if target == "auto" else target
    resolved_target, entries = resolve_overlay_entries(resolved_target)

    matching = 0
    mismatched: list[str] = []
    missing: list[str] = []
    for src, rel in entries:
        rel_str = rel.as_posix()
        dst = target_root / rel
        if not dst.is_file():
            missing.append(rel_str)
        elif _sha256(src) == _sha256(dst):
            matching += 1
        else:
            mismatched.append(rel_str)

    return {
        "vllm_dir": str(target_root),
        "installed": (matching == len(entries) and not missing and not mismatched),
        "overlay_version": manifest.get("overlay_version", OVERLAY_VERSION),
        "overlay_target": resolved_target,
        "total_overlay_files": len(entries),
        "matching_files": matching,
        "patched_files": manifest.get("patched_files", []),
        "created_files": manifest.get("created_files", []),
        "mismatched_files": mismatched,
        "missing_files": missing,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lastkv-patch-vllm",
        description="Apply, check, or revert the LastKV vLLM V1 serving overlay (vLLM 0.35 / 0.36 + TP>1).",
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
        "--target",
        type=str,
        choices=VALID_TARGETS,
        default="auto",
        help="Overlay target version: auto-detect (default), vllm-0.35, or vllm-0.36 (TP>1).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without modifying files on disk.",
    )
    args = parser.parse_args(argv)

    if args.apply:
        res = apply_vllm_patch(args.vllm_dir, target=args.target, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0
    if args.revert:
        res = revert_vllm_patch(args.vllm_dir, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0
    res = vllm_patch_status(args.vllm_dir, target=args.target)
    print(json.dumps(res, indent=2))
    return 0 if res["installed"] else 1


if __name__ == "__main__":
    sys.exit(main())
