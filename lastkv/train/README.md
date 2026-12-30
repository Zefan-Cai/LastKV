# `lastkv.train`

`lastkv` guarantees **100% `state_dict` identity** between training and inference across every modality (3D NVS, Video `LastKV-H3`, Native From-Scratch LLMs, and Post-Trained `N -> 1L` LLMs/VLMs).

## Supported Training Paradigms

### 1. 3D Novel-View Synthesis (`lastkv.models.nvs_3d` & `lastkv/models/nvs_3d/trainer/`)
- **Full Distributed Multi-Stage Trainer (`lastkv/models/nvs_3d/trainer/`)**: Complete `LastKV-NVS` (`24L d=768`, `v_gap=95`, `LASTKV_SHARED_STORAGE=1`, `1.0*L2 + 0.5*PerceptualLoss(VGG19)` with `l2_warmup`) DDP training suite with all 6 stage configs (`DL3DV 128->256->512` and `Objaverse 256->512->1024`), `tools/shape.py` batch sizer, and exact 196-tensor `state_dict` parity with `LastKVNVSModel`.
- **Standalone Python API (`lastkv.models.nvs_3d`)**: `LastKVNVSModel.forward_autoregressive_train(...)` & `forward_train(...)` for lightweight causal interleaved multi-view or context-to-target fine-tuning with optional gradient checkpointing.

### 2. Autoregressive Video DiT (`lastkv.models.video_h3`)
- **`LastKVH3HybridForcingTrainer`, `calibrate_h3_v_scale(...)` & `export_h3_dcp_to_safetensors(...)`**: Authentic Hybrid Forcing training (`clean_t=0.999` clean context chunks + shifted-sigma noisy target chunks, noisy-only Flow-Matching velocity MSE, `local_prev`, `local_sink`, chunk-wise Ulysses CP `ChunkCPConfig`, low-RAM FSDP2 weight streaming, and EMA-overlay sharded safetensors export). Flows gradients cleanly into DiT blocks, `norm_k.weight` key-regain scale, `hist_v_log_scale`, and 1-chunk `hist_prev_alpha_logit`.

### 3. From-Scratch LLM Pretraining (`lastkv.models.llm_base`)
- **`RecurrentLastKVForCausalLM` & `FastRecurrentLastKV`** (with built-in `124m` / `760m` 32K presets via `RecurrentLastKVConfig.from_preset(...)`, defaulting to `"sliding_1c"`): Supports `"sliding_1c"`, `"blend"`, `"replace_source"`, and `"sliding_1c_blend_1c"` with:
  - Analytical multi-zone backward (`sliding_2zone_attn`, `sliding_3zone_attn`, `sliding_2zone_attn_v2`)
  - 1-shot full-sequence Split-DAG / Layer-Major consumer attention (`sliding_1c_fullseq_attn`)
  - Zero-leakage packed multi-document `varlen` attention (`sliding_1c_varlen_attn`, `PackedSeqMetadata`)
  - FSDP2 + Ulysses Context Parallelism (`shard_for_recurrent_ulysses`, `enable_fsdp2_recurrent`)
  - Memory-bounded chunked cross-entropy (`chunked_linear_ce_and_logprobs`)

### 4. Post-Training `N -> 1L` LLM/VLM Retrofit & On-Policy Distillation (`lastkv.models.hf_retrofit`, `lastkv.models.qwen4`)
- **Universal HuggingFace Retrofit**: `retrofit_hf_causal_lm(model, ...)` converts any standard GQA CausalLM (`Llama`, `Qwen2`, `Qwen3`, `Mistral`) into a `1-KV` model with `DualSubspaceAdapter`, Split-DAG acceleration, `force_full_kv=True` teacher toggle, and portable `export_lastkv_checkpoint(...)`.
- **`LastKV-Qwen4-Preview` Post-Training Stack (`lastkv.models.qwen4`)**: Full 3-mode Hopper SFT (`Split-DAG` / `Layer-Major` + FSDP2 + Ulysses CP), `CachedTritonQSAIndexer`, `qwen4_same_weight_fullkv_to_mode_opd_rl_step`, in-place FP8 weight sync (`sync_qwen4_lastkv_fp8_to_vllm_inplace`), portable vLLM checkpoint export (`export_qwen4_lastkv_checkpoint`), and nullspace-protected specialist merging (`merge_lastkv_state_dicts`).
- **Distillation & RL Losses (`lastkv.train`)**:
  - `ProgressiveGateScheduler` & `SubspaceDistillLoss`
  - `DeepChunkKLDistillLoss` (position-weighted forward KL with `deep_chunk_weight=4.0` past `2 * chunk_size`)
  - `same_weight_fullkv_to_lastkv_opd_rl_step` & `chunked_stable_reinforce_plus_opd_loss` (zero-extra-VRAM Full-KV -> 1-KV On-Policy Distillation + StableReinforce)
  - `set_moe_router_trainable` (unfreeze FP32 MoE router during SFT; freeze during On-Policy RL)
