# LastKV 3D Novel-View Synthesis Training

Multi-stage distributed DDP training codebase for the 24-layer, `d=768` (`184.8M` params, `v_gap=95`, `24L -> 1L` shared KV storage) 3D Novel-View Synthesis models released on Hugging Face:

- [`ZefanCai/LastKV-NVS-DL3DV`](https://huggingface.co/ZefanCai/LastKV-NVS-DL3DV) (`128^2 -> 256^2 -> 512^2`)
- [`ZefanCai/LastKV-NVS-Objaverse`](https://huggingface.co/ZefanCai/LastKV-NVS-Objaverse) (`256^2 -> 512^2 -> 1024^2`)
- Project Blog: [https://zefancai.com/LastKV.github.io/](https://zefancai.com/LastKV.github.io/)

Checkpoints saved by `trainer.py` match `lastkv.models.nvs_3d.LastKVNVSModel` parameter-for-parameter (`196` tensors, exact shapes).

## Architecture & Shared 1-Layer KV Storage

`model/blocks/transformer_diffkvcache.py` (`MemoryModel`) implements `v_gap=95` last-layer KV sharing across all 24 transformer blocks (`transformer_version="v0"`, `vi_rms_norm=True`, `pre_vi_source="xi_memory_in"`, `to_kv_mode="shared_last"`).

With `LASTKV_SHARED_STORAGE=1` (enabled by default):
- Only the final source layer allocates persistent `k_storage` / `v_storage` buffers (`24L -> 1L` training KV storage).
- Each block's attention read path concatenates current-view `k/v` with the shared historical cache via `torch.cat` without mutating shared storage, preserving exact backward recomputation under activation checkpointing.
- On CUDA with `flash-attn` installed, attention runs through `flash_attn_func`; otherwise it falls back cleanly to PyTorch `F.scaled_dot_product_attention`.

## Multi-Stage Recipes

| Chain | Stage | Config | Resolution | Target Global Batch | Ref. GPUs | Per-GPU `bsz` | Steps | LR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **DL3DV** | 1 / 3 | `configs/lastkv_nvs_dl3dv_128.yaml` | `128x128` | `768` | `32` | `24` | `120,000` | `4e-4` |
| **DL3DV** | 2 / 3 | `configs/lastkv_nvs_dl3dv_256.yaml` | `256x256` | `256` | `32` | `8` | `12,000` | `1e-5` |
| **DL3DV** | 3 / 3 | `configs/lastkv_nvs_dl3dv_512.yaml` | `512x512` | `64` | `32` | `2` | `7,000` | `1e-5` |
| **Objaverse** | 1 / 3 | `configs/lastkv_nvs_obj_256.yaml` | `256x256` | `512` | `32` | `16` | `80,000` | `4e-4` |
| **Objaverse** | 2 / 3 | `configs/lastkv_nvs_obj_512.yaml` | `512x512` | `128` | `32` | `4` | `70,000` | `1e-5` |
| **Objaverse** | 3 / 3 | `configs/lastkv_nvs_obj_1024.yaml` | `1024x1024` | `64` | `64` | `1` | `4,500` | `1e-5` |

All six stages optimize `1.0 * L2 + 0.5 * PerceptualLoss(VGG19)` (`l2_warmup_steps=4000` on Stage 1, `0` on Stages 2–3).

## Prerequisites

1. **Dataset manifests**: Prepare plain-text files listing one scene JSON path per line (each scene JSON contains a `"frames"` list with `file_path`, `fx`, `fy`, `cx`, `cy`, `w2c`, `w`, `h`), and override `training.dataset_path` / `eval_dataset_path`.
2. **VGG19 perceptual weights**: Download `imagenet-vgg-verydeep-19.mat` (`534,904,783` bytes) from `https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat` and export `VGG19_MAT_PATH`.
3. **Sizing per-GPU batch size**:
   ```bash
   python3 tools/shape.py --all 32
   ```

## Launch

```bash
cd lastkv/models/nvs_3d/trainer

# Stage 1 (from scratch)
export VGG19_MAT_PATH=/path/to/imagenet-vgg-verydeep-19.mat
CONFIG=configs/lastkv_nvs_dl3dv_128.yaml \
  EXP_NAME=dl3dv_stage1 BSZ=24 \
  EXTRA="-s training.dataset_path ./datasets/dl3dv_train.txt -s eval_dataset_path ./datasets/dl3dv_eval.txt" \
  bash train.sh

# Stage 2 (hop from Stage 1 checkpoint; resets optimizer & LR schedule)
CONFIG=configs/lastkv_nvs_dl3dv_256.yaml \
  EXP_NAME=dl3dv_stage2 BSZ=8 \
  LOAD_DIR=./outputs/dl3dv_stage1 \
  EXTRA="-s training.dataset_path ./datasets/dl3dv_train.txt -s eval_dataset_path ./datasets/dl3dv_eval.txt" \
  bash train.sh
```

To resume an interrupted stage, re-run the same command **without** `LOAD_DIR`; `trainer.py` automatically restores the latest `ckpt_*.pt` inside `$OUT_ROOT/$EXP_NAME` with its optimizer and LR scheduler state intact.
