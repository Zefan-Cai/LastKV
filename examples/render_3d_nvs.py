"""Render novel views from local posed RGB images and target camera matrices.

Supports both public Hugging Face checkpoints:
  - ``ZefanCai/LastKV-NVS-DL3DV``     (512x512, 24L -> 1L)
  - ``ZefanCai/LastKV-NVS-Objaverse`` (1024x1024, 24L -> 1L)

Examples::

    # 1. Generate a synthetic demo scene manifest and render with a tiny local smoke model
    python examples/render_3d_nvs.py --smoke-test

    # 2. Generate a procedural demo scene manifest for a full checkpoint
    python examples/render_3d_nvs.py --domain dl3dv --make-demo outputs/nvs_demo

    # 3. Render novel views from a scene manifest using the Hugging Face checkpoint
    python examples/render_3d_nvs.py --domain dl3dv --manifest outputs/nvs_demo/scene.json --output outputs/nvs_render
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from lastkv.models.nvs_3d import LastKVNVSModel, NVSConfig, load_manifest


def create_demo_scene(output_dir: Path, image_size: int = 512, context_size: int = 256) -> Path:
    """Write a procedural plane scene manifest and context PNG for smoke testing."""
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[:context_size, :context_size]
    pixels = np.stack(
        (
            (x * 255 // max(1, context_size - 1)),
            (y * 255 // max(1, context_size - 1)),
            48 + 128 * ((x // max(1, context_size // 8) + y // max(1, context_size // 8)) % 2),
        ),
        axis=-1,
    ).astype(np.uint8)
    Image.fromarray(pixels).save(output_dir / "context.png")

    camera = np.eye(4)
    camera[2, 3] = -2.0
    context = dict(
        file_path="context.png",
        fx=float(context_size),
        fy=float(context_size),
        cx=context_size / 2.0,
        cy=context_size / 2.0,
        c2w=camera.tolist(),
    )
    targets = []
    for offset in (0.0, 0.05):
        target_camera = camera.copy()
        target_camera[0, 3] = offset
        targets.append(
            dict(
                fx=float(image_size),
                fy=float(image_size),
                cx=image_size / 2.0,
                cy=image_size / 2.0,
                c2w=target_camera.tolist(),
            )
        )
    manifest_path = output_dir / "scene.json"
    manifest_path.write_text(json.dumps({"context": [context], "targets": targets}, indent=2) + "\n")
    return manifest_path


def run_smoke_test() -> None:
    cfg = NVSConfig(image_size=16, patch_size=8, dim=64, layers=4, head_dim=16, inter_multi=3)
    model = LastKVNVSModel(cfg).eval()
    try:
        import PIL  # noqa: F401
        has_pil = True
    except ImportError:
        has_pil = False
    if has_pil:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest = create_demo_scene(tmp_path / "scene", image_size=cfg.image_size, context_size=24)
            batch = load_manifest(manifest, cfg.image_size)
            with torch.no_grad():
                images = model.render(**batch)[0]
    else:
        intr = torch.tensor([16.0, 16.0, 8.0, 8.0]).view(1, 1, 4)
        c2w = torch.eye(4).view(1, 1, 4, 4).clone()
        c2w[:, :, 2, 3] = -2.0
        tgt_c2w = c2w.repeat(1, 2, 1, 1)
        tgt_c2w[:, 1, 0, 3] = 0.05
        with torch.no_grad():
            images = model.render(
                context_images=torch.rand(1, 1, 3, cfg.image_size, cfg.image_size),
                context_intrinsics=intr,
                context_c2w=c2w,
                target_intrinsics=intr.repeat(1, 2, 1),
                target_c2w=tgt_c2w,
            )[0]
    assert images.shape == (2, 3, cfg.image_size, cfg.image_size)
    assert torch.isfinite(images).all()
    print(f"[render_3d_nvs smoke] OK rendered={tuple(images.shape)} range=[{images.min():.3f}, {images.max():.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Run a tiny CPU manifest+render smoke test")
    parser.add_argument("--domain", choices=("objaverse", "dl3dv"), default="dl3dv")
    parser.add_argument("--make-demo", type=Path, default=None, help="Create a procedural demo scene manifest here and exit")
    parser.add_argument("--checkpoint", default=None, help="Local model.pt or HF repo ID; defaults to domain release")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to scene.json manifest")
    parser.add_argument("--output", default=Path("outputs/nvs"), type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    config = NVSConfig.for_domain(args.domain)
    if args.make_demo is not None:
        manifest_path = create_demo_scene(args.make_demo, image_size=config.image_size)
        print(manifest_path)
        return

    if args.manifest is None:
        parser.error("--manifest is required unless --smoke-test or --make-demo is set")

    domain = {"objaverse": "Objaverse", "dl3dv": "DL3DV"}[args.domain]
    model = LastKVNVSModel.from_pretrained(
        args.checkpoint or f"ZefanCai/LastKV-NVS-{domain}",
        config=config,
        device=args.device,
        dtype=getattr(torch, args.dtype),
    )
    from PIL import Image

    images = model.render(**load_manifest(args.manifest, config.image_size))[0]
    args.output.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        pixels = (image.permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8)
        destination = args.output / f"view_{index:04d}.png"
        Image.fromarray(pixels).save(destination)
        print(destination)


if __name__ == "__main__":
    main()
