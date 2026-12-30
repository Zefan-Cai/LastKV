import math
from ast import literal_eval
import argparse
import copy
import importlib
import os
import datetime
import functools
import random

import time
from collections import defaultdict
from contextlib import nullcontext
import numpy as np

import torch
import torch.nn as nn
import wandb
import yaml
from easydict import EasyDict as edict
import omegaconf
from torch.distributed import destroy_process_group, init_process_group
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from rich import print

from job_checkpointer import (
    checkpoint_job,
    get_job_overview,
    resume_job,
    delete_previous_job,
)
from optimizer_scheduler import configure_lr_scheduler, configure_optimizer
from ddp_utils import print_rank0, dist_avg_loss_dict, unwrap_model
import debug_utils

##############################################################################################################
# DDP setup
##############################################################################################################
init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=3600))
ddp_rank = int(os.environ["RANK"])
ddp_local_rank = int(os.environ["LOCAL_RANK"])
ddp_local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
ddp_world_size = int(os.environ["WORLD_SIZE"])
ddp_node_rank = int(os.environ["GROUP_RANK"])
device = f"cuda:{ddp_local_rank}"
torch.cuda.set_device(device)

# Set seed
parser = argparse.ArgumentParser(description="Override YAML values")
parser.add_argument("config", type=str, help="Path to YAML configuration file")
parser.add_argument("--seed", type=int, default=9595, help="Seed for the random number generator")
parser.add_argument(
    "--load", type=str, default="", help="Force to load the weight from somewhere else"
)
parser.add_argument("--debug", action="store_true", help="Debug mode")
parser.add_argument(
    "--set",
    "-s",
    type=str,
    action="append",
    nargs=2,
    metavar=("KEY", "VALUE"),
    help="New value for the key",
)
parser.add_argument("--wandb_project", type=str, default="lastkv_nvs", help="Wandb project name")
args = parser.parse_args()



random_seed = args.seed + ddp_rank
random.seed(random_seed)
np.random.seed(random_seed)
torch.manual_seed(random_seed)  # each process gets a different seed

print(
    f"Process {ddp_rank}/{ddp_world_size} is using device {ddp_local_rank}/{ddp_local_world_size} on node {ddp_node_rank}"
)


##############################################################################################################
# Config setup
##############################################################################################################
def set_nested_key(data, keys, value):
    """Sets value in nested dictionary"""
    key = keys.pop(0)
    try:
        # Converting key to int to support setting list
        key = int(key)
    except ValueError:
        key = key
    if len(keys) > 0:
        if not isinstance(key, int) and key not in data:
            data[key] = {}
        set_nested_key(data[key], keys, value)
    else:
        try:
            # attempt to eval it it (e.g. if bool, number, or etc)
            attempt = literal_eval(value)
        except (SyntaxError, ValueError):
            # if that goes wrong, just use the string
            attempt = value
        data[key] = attempt



config = omegaconf.OmegaConf.load(args.config)

# Override the YAML values
if args.set is not None:
    for key_value in args.set:
        key, value = key_value
        short2long = {
            "block.": "model.block_config.params.",
            "block0.": "model.block_config.0.params.",
            "block1.": "model.block_config.1.params.",
            "block2.": "model.block_config.2.params.",
        }
        for short, long in short2long.items():
            key = key.replace(short, long)
        if dist.get_rank() == 0:
            print(f"Overriding {key} with {value}")
        key_parts = key.split(".")
        set_nested_key(config, key_parts, value)

# OUT_ROOT lets a cluster without a writable repo-parent put checkpoints elsewhere.
out_dir = os.path.join(os.environ.get("OUT_ROOT", "./outputs"), config.exp_name)
config = edict(config)
print_rank0(config)

##############################################################################################################
# Load data
##############################################################################################################
dataset_name = config.training.get("dataset_name", "data.min_dataset.NVSDataset")
module, class_name = dataset_name.rsplit(".", 1)
Dataset = importlib.import_module(module).__dict__[class_name]
dataset = Dataset(config)

eval_config = copy.deepcopy(config)
eval_config.training.dataset_path = eval_config.get(
    "eval_dataset_path",
    config.training.dataset_path,
)
eval_config.training.num_views = config.training.get(
    "eval_num_views", 
    config.training.num_views
)
eval_dataset = Dataset(eval_config)
print(f"Eval dataset loaded! Length: {len(eval_dataset)}")


if ddp_rank == 0:
    print("Dataset loaded! Example data:")
    for k, v in dataset[0].items():
        try:
            print(f"{k}: {v.shape}")
        except:
            print(f"{k}: {type(v)}")

    from einops import rearrange

    # import numpy as np
    from PIL import Image

    os.makedirs(
        os.path.join(out_dir, "data_examples"), exist_ok=True
    )
    im = dataset[0]["image"]
    im = rearrange(im, "v c h w -> h (v w) c").detach().cpu().numpy()
    im = (im[..., :4] * 255).astype(np.uint8)
    Image.fromarray(im).save(
        os.path.join(out_dir, "data_examples", "image.png")
    )

dataloader_seed_generator = torch.Generator()
dataloader_seed_generator.manual_seed(95 + ddp_rank)
datasampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
dataloader = DataLoader(
    dataset,
    batch_size=config.training.batch_size_per_gpu,
    shuffle=False,
    num_workers=config.training.num_workers,
    persistent_workers=True,
    pin_memory=True,
    drop_last=True,
    prefetch_factor=config.training.prefetch_factor,
    sampler=datasampler,
    generator=dataloader_seed_generator,
    # num_threads=config.training.num_threads,
)

eval_datasampler = DistributedSampler(eval_dataset, shuffle=False, drop_last=True)
# EVAL_SHARD_GUARD: a rank's eval shard is len(eval_dataset)//world_size samples
# (DistributedSampler drop_last=True). If that is smaller than batch_size_per_gpu,
# the loader below (drop_last=True) yields zero batches and the eval loop dies on
# StopIteration. Same value on every rank, so the shrink is globally consistent.
eval_batch_size = max(
    1, min(config.training.batch_size_per_gpu, len(eval_dataset) // ddp_world_size)
)
if eval_batch_size != config.training.batch_size_per_gpu:
    print(
        f"[EVAL_SHARD_GUARD] eval batch {config.training.batch_size_per_gpu} -> "
        f"{eval_batch_size} (len(eval_dataset)={len(eval_dataset)}, "
        f"world_size={ddp_world_size})"
    )
eval_dataloader = DataLoader(
    eval_dataset,
    batch_size=eval_batch_size,
    shuffle=False,
    # num_workers=config.training.num_workers,
    num_workers=0,
    persistent_workers=False,
    pin_memory=True,
    drop_last=True,
    generator=dataloader_seed_generator,
    sampler=eval_datasampler,
)

##############################################################################################################
# Overview job
##############################################################################################################
effective_max_fwdbwd_passes = (
    config.training.get("max_fwdbwd_passes", int(1e10))
    * max(int(config.training.get("grad_accum_steps", 1)), 1)
)
round_max_fwdbwd_passes_to_epoch = config.training.get(
    "round_max_fwdbwd_passes_to_epoch", True
)
job_overview = get_job_overview(
    num_gpus=ddp_world_size,
    num_train_samples=len(dataset),
    batch_size_per_gpu=config.training.batch_size_per_gpu,
    gradient_accumulation_steps=config.training.grad_accum_steps,
    max_fwdbwd_passes=effective_max_fwdbwd_passes,
    round_max_fwdbwd_passes_to_epoch=round_max_fwdbwd_passes_to_epoch,
)
print_rank0(job_overview)

# Set torch magics before the actual model
torch.set_float32_matmul_precision("high")
torch._dynamo.config.optimize_ddp = False
torch._dynamo.config.specialize_int = True
torch._dynamo.config.specialize_float = True

##############################################################################################################
# model setup; dynamic import
##############################################################################################################
module, class_name = config.model.class_name.rsplit(".", 1)
Images2NeRF = importlib.import_module(module).__dict__[class_name]
model = Images2NeRF(config).to(device)
model_overview = model.get_overview()

##############################################################################################################
# Optimizer, scheduler setup, and chekcpoint loading
##############################################################################################################
optimizer, optim_param_dict, all_param_dict = configure_optimizer(
    model,
    config.training.weight_decay,
    config.training.lr,
    (config.training.beta1, config.training.beta2),
)
optim_param_list = list(optim_param_dict.values())

scheduler_type = config.training.get("scheduler_type", "cosine")
lr_scheduler = configure_lr_scheduler(
    optimizer,
    job_overview.num_param_updates,
    config.training.warmup,
    scheduler_type=scheduler_type,
    warmup_init_ratio=config.training.get("warmup_init_ratio", 0.0),
)

fwdbwd_pass_step, param_update_step = 0, 0

# For loading from a checkpoint, try resuming first, if not saved checkpoint, then try loading from args.load
for try_load_path in [
    out_dir,
    args.load,
    config.training.get("load", ""),
]:
    reset_training_state = config.training.get("reset_training_state", False) and (
        try_load_path != out_dir
    )  # only respect reset_training_state if it's not continued training.
    reset_training_state = reset_training_state or config.training.get(
        "force_reset_training_state", False
    )

    load_optimizer_state_when_reset_training_state = config.training.get(
        "load_optimizer_state_when_reset_training_state", False
    ) and reset_training_state

    optimizer, lr_scheduler, fwdbwd_pass_step, param_update_step = resume_job(
        try_load_path,
        model,
        optimizer,
        lr_scheduler,
        reset_training_state,
        load_optimizer_state_when_reset_training_state,
    )

    if fwdbwd_pass_step > 0:
        break

optimizer_overview = edict(
    num_optim_params=sum(p.numel() for n, p in optim_param_dict.items()),
    num_all_params=sum(p.numel() for n, p in all_param_dict.items()),
    optim_param_names=list(optim_param_dict.keys()),
    freeze_param_names=list(set(all_param_dict.keys()) - set(optim_param_dict.keys())),
)

if ddp_rank == 0:
    print(model)
    print(optimizer_overview)

model = DDP(model, device_ids=[ddp_local_rank])

if config.model.act_ckpt:
    print("Add model with activation checkpointing")
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )

    model.module.transformer_blocks = nn.ModuleList([
        CheckpointWrapper(block) for block in model.module.transformer_blocks
    ]) 

do_torch_compile = config.training.get("torch_compile", False)
if do_torch_compile:
    torch._dynamo.config.cache_size_limit = 256

    print("Compiling model")
    model = torch.compile(model)  # pytorch 2.0 feature

if ddp_rank == 0:
    print("The model after DDP wrapper and compilation.")
    print(model)

print_rank0(
    f"Before training loop: fwdbwd_pass_step: {fwdbwd_pass_step}, param_update_step: {param_update_step}, optimizer.param_groups[0]['lr']: {optimizer.param_groups[0]['lr']}"
)
print_rank0(
    f"Before training loop: {[(x, y) for x, y in lr_scheduler.state_dict().items()]}"
)

##############################################################################################################
# wandb setup
##############################################################################################################
if ddp_rank == 0:
    wandb_api_key = os.environ.get("WANDB_API_KEY")
    if config.training.get("wandb_offline", False) or not wandb_api_key:
        os.environ["WANDB_MODE"] = "offline"

    # try getting the wandb id from the file
    wandb_id = None
    if os.path.exists(os.path.join(out_dir, "wandb_id.txt")):
        with open(os.path.join(out_dir, "wandb_id.txt"), "r") as f:
            wandb_id = f.read().strip()
        print(f"Resuming wandb run with id {wandb_id}")

    if wandb_api_key and not config.training.get("wandb_offline", False):
        wandb_host = os.environ.get("WANDB_BASE_URL")
        if wandb_host:
            wandb.login(key=wandb_api_key, host=wandb_host)
        else:
            wandb.login(key=wandb_api_key)
    config_copy = copy.deepcopy(config)
    config_copy["job_overview"] = job_overview
    config_copy["optimizer_overview"] = optimizer_overview
    config_copy["model_overview"] = model_overview
    save_dir = os.environ.get("WANDB_DIR_ROOT", os.path.join(out_dir, "wandb"))
    os.makedirs(save_dir, exist_ok=True)
    wandb_resume = config.training.get("wandb_resume", "allow")
    wandb.init(
        project=args.wandb_project,
        name=config.exp_name,
        dir=save_dir,
        id=wandb_id,
        resume=wandb_resume,
        config=config_copy,
    )
    # wandb.run.log_code(".")

    # save wandb id if a new run for later resuming wandb
    if wandb_id is None:
        wandb_id = wandb.run.id
        with open(os.path.join(out_dir, "wandb_id.txt"), "w") as f:
            f.write(wandb_id)

    print("Wandb setup done")


##############################################################################################################
# Training loop
##############################################################################################################
torch.distributed.barrier()

print(f"ddp_rank={ddp_rank}, Starting training loop")

dataloader_iter = iter(dataloader)
start_fwdbwd_pass_step = fwdbwd_pass_step
grad_accum_steps = max(int(config.training.get("grad_accum_steps", 1)), 1)
model.train()
optimizer.zero_grad(set_to_none=True)

# [completion_guard] a resume that lands at/after num_fwdbwd_passes runs the loop
# zero times; without this init the final-save block (`if not save_checkpoint:`)
# references an undefined name and a FINISHED job dies with NameError on every
# restart. True == "final checkpoint already banked, do not re-save".
save_checkpoint = True

while fwdbwd_pass_step < job_overview.num_fwdbwd_passes:
    tic = time.time()

    cur_epoch = fwdbwd_pass_step // job_overview.num_fwdbwd_passes_per_epoch

    loss_computer = unwrap_model(model).loss_computer
    if hasattr(loss_computer, "l2_warmup"):
        loss_computer.l2_warmup(set=fwdbwd_pass_step < config.training.get("l2_warmup_steps", 0))

    if fwdbwd_pass_step % job_overview.num_fwdbwd_passes_per_epoch == 0:
        print(
            f"ddp_rank={ddp_rank}, Resetting dataloader epoch to {cur_epoch}; might take a while..."
        )

        datasampler.set_epoch(cur_epoch)
        dataloader_iter = iter(dataloader)

    batch = next(dataloader_iter)
    batch = {k: v.to(device) for k, v in batch.items()}

    next_fwdbwd_pass_step = fwdbwd_pass_step + 1
    should_step_optimizer = (
        next_fwdbwd_pass_step % grad_accum_steps == 0
        or next_fwdbwd_pass_step == job_overview.num_fwdbwd_passes
    )
    sync_context = (
        model.no_sync()
        if grad_accum_steps > 1 and not should_step_optimizer and hasattr(model, "no_sync")
        else nullcontext()
    )

    with sync_context:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            result = model(batch)

        # Convert to easydict 
        result = edict(result)
        result.loss_metrics = edict(result.loss_metrics)

        loss_is_finite = torch.isfinite(result.loss_metrics.loss).item()
        if loss_is_finite:
            (result.loss_metrics.loss / grad_accum_steps).backward()

    fwdbwd_pass_step = next_fwdbwd_pass_step

    skip_optimizer_step = not loss_is_finite
    should_reset_grads = skip_optimizer_step
    if skip_optimizer_step:
        print("WARNING: NaN or inf loss encountered, skipping optimizer step")

    total_grad_norm = None
    if should_step_optimizer and not should_reset_grads:
        if config.training.grad_clip_norm > 0:
            total_grad_norm = torch.nn.utils.clip_grad_norm_(
                optim_param_list,
                max_norm=config.training.grad_clip_norm,
            ).item()

            if not math.isfinite(total_grad_norm):
                print(f"WARNING: step {fwdbwd_pass_step} grad norm is not finite {total_grad_norm}, skipping")
                skip_optimizer_step = True
            if total_grad_norm > config.training.grad_clip_norm * 2.0:
                if ddp_rank == 0:
                    print(f"WARNING: step {fwdbwd_pass_step} grad norm too large {total_grad_norm} > {config.training.grad_clip_norm * 2.}")
                    wandb.log({"grad_norm": total_grad_norm}, step=fwdbwd_pass_step)

            allowed_gradnorm = config.training.grad_clip_norm * config.training.get("allowed_gradnorm_factor", 5.0)
            if fwdbwd_pass_step > config.training.get("may_skip_gradnorm_after", 0):
                if total_grad_norm > allowed_gradnorm:
                    skip_optimizer_step = True
                    if ddp_rank == 0:
                        print(f"WARNING: step {fwdbwd_pass_step} grad norm too large {total_grad_norm} > {allowed_gradnorm}, skipping optimizer step")
                        wandb.log({"grad_norm": total_grad_norm}, step=fwdbwd_pass_step)

        if not skip_optimizer_step:
            optimizer.step()
            param_update_step += 1
            lr_scheduler.step()

        should_reset_grads = True

    if should_reset_grads:
        optimizer.zero_grad(set_to_none=True)

    # logging and checkpointing
    if (fwdbwd_pass_step % config.training.print_every == 0) or (
        fwdbwd_pass_step < 100 + start_fwdbwd_pass_step
    ):
        loss_name2value = {
            k: v.item() for k, v in result.loss_metrics.items()
            if isinstance(v, torch.Tensor) and v.numel() == 1
        }
        loss_values_str = [f"{k}: {v:06f}" for k, v in loss_name2value.items()]
        print_rank0(
            f"epoch: {cur_epoch}, fwdbwd_pass_step: {fwdbwd_pass_step}/{job_overview.num_fwdbwd_passes_per_epoch}, time: {time.time() - tic:06f}, param_update_step: {param_update_step}, lr: {optimizer.param_groups[0]['lr']:06f}"
        )
        print_rank0(f"\t{', '.join(loss_values_str)}")

    # Wandb value logging
    if (fwdbwd_pass_step % config.training.wandb_log_every == 0) or (
        fwdbwd_pass_step < 100 + start_fwdbwd_pass_step
    ):
        # Expand the location-based metrics.
        for key in list(result.loss_metrics):
            if key.endswith("_loc"):
                for loc, v in enumerate(result.loss_metrics[key]):
                    result.loss_metrics[f"{key}_{loc:03}"] = v
        name2loss = {
            k: v for k, v in result.loss_metrics.items()
            if isinstance(v, torch.Tensor) and v.numel() == 1
        }
        name2loss = dist_avg_loss_dict(name2loss)
        name2loss = {k: v.item() for k, v in name2loss.items()}
        log_dict = {
            "iter": fwdbwd_pass_step,  # wandb needs this
            "fwdbwd_pass_step": fwdbwd_pass_step,
            "param_update_step": param_update_step,
            "lr": optimizer.param_groups[0]["lr"],
            "iter_time": time.time() - tic,
            "epoch": cur_epoch,
        }
        if total_grad_norm is not None:
            log_dict["grad_norm"] = total_grad_norm
        log_dict.update({"train/" + k: v for k, v in name2loss.items() if "_loc_" not in k})
        log_dict.update({"train_loc/" + k: v for k, v in name2loss.items() if "_loc_" in k})

        if ddp_rank == 0:
            # log_dict.update(debug_utils.log_weight_and_grad(model))
            wandb.log(
                log_dict,
                step=fwdbwd_pass_step,
            )
        torch.distributed.barrier()

    save_checkpoint = (fwdbwd_pass_step % config.training.checkpoint_every == 0
                       or fwdbwd_pass_step == job_overview.num_fwdbwd_passes)
    if save_checkpoint:
        if ddp_rank == 0:
            checkpoint_job(
                out_dir,
                model,
                optimizer,
                lr_scheduler,
                fwdbwd_pass_step,
                param_update_step,
            )

            save_last_n_ckpts = config.training.get("save_last_n_ckpts", 1001)
            delete_previous_job(
                out_dir, fwdbwd_pass_step, save_last_n_ckpts
            )
        torch.cuda.empty_cache()
        torch.distributed.barrier()

    # Visual logging
    vis_first_step = config.training.get("vis_first_step", True)
    create_visual = (
        vis_first_step and fwdbwd_pass_step == start_fwdbwd_pass_step
    ) or (
        fwdbwd_pass_step % config.training.vis_every == 0
    )
    if create_visual:
        if ddp_rank == 0:
            visual_dict = unwrap_model(model).save_visuals(
                os.path.join(
                    out_dir, f"iter_{fwdbwd_pass_step:08d}"
                ),
                result,
                batch
            )
            if visual_dict is not None and len(visual_dict) > 0:
                visual_dict = {"train_" + k: wandb.Image(v) for k, v in visual_dict.items()}
                wandb.log(visual_dict, step=fwdbwd_pass_step)
        torch.distributed.barrier()

    # do evaluation
    eval_every = config.training.get("eval_every", 2000)
    if args.debug:
        eval_steps = 1
    else:
        eval_steps = min(511 // eval_batch_size // ddp_world_size + 1, 8)
        max_available_batches = len(eval_dataset) // ddp_world_size // eval_batch_size
        # EVAL_SHARD_GUARD: the original floor was max(..., 1), which asks for one
        # batch even when the shard can supply none -> StopIteration. Let it be 0 and
        # skip the whole block below; every rank computes the same 0.
        eval_steps = min(eval_steps, max_available_batches)
    eval_first_step = config.training.get("eval_first_step", True)
    # By default we still evaluate the first step for activation plots, but long
    # tuning sweeps can disable this to shorten turnaround.
    if eval_steps < 1 and (
        fwdbwd_pass_step % eval_every == 0
        or (eval_first_step and fwdbwd_pass_step == (start_fwdbwd_pass_step + 1))
    ):
        # EVAL_SHARD_GUARD: identical on every rank, so no collective is skipped
        # on some ranks only (the block below has all_reduce + barrier).
        print(
            f"[EVAL_SHARD_GUARD] skipping eval at iter {fwdbwd_pass_step}: "
            f"len(eval_dataset)={len(eval_dataset)} cannot fill one batch of "
            f"{eval_batch_size} on {ddp_world_size} ranks"
        )
    if eval_steps >= 1 and (
        fwdbwd_pass_step % eval_every == 0
        or (eval_first_step and fwdbwd_pass_step == (start_fwdbwd_pass_step + 1))
    ):
        debug_utils.log_status = True
        print(
            f"Evaluating at iter {fwdbwd_pass_step}",
            "eval_steps",
            eval_steps,
        )
        model.eval()
        torch.cuda.empty_cache()
        with torch.no_grad():
            eval_datasampler.set_epoch(0)
            eval_dataloader_iter = iter(eval_dataloader)

            # Initialize accumulators
            name2loss = defaultdict(float)
            for i in range(eval_steps):
                batch = next(eval_dataloader_iter)
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    result = model(batch)

                result = edict(result)
                result.loss_metrics = edict(result.loss_metrics)

                for key in ["loss", "psnr", "psnr_loc"]:
                    if key in result.loss_metrics:
                        name2loss[key] = name2loss[key] + result.loss_metrics[key] / eval_steps
            
            # Save visuals for evaluation
            psnr_loc = result.loss_metrics["psnr_loc"].clone()
            dist.all_reduce(psnr_loc, op=dist.ReduceOp.AVG)     # Avg for better vis
            if ddp_rank == 0:
                result.loss_metrics["psnr_loc"] = psnr_loc
                visual_dict = unwrap_model(model).save_visuals(
                    os.path.join(out_dir, f"eval_{fwdbwd_pass_step:08d}"),
                    result, batch)
                if visual_dict is not None and len(visual_dict) > 0:
                    visual_dict = {"eval_" + k: wandb.Image(v) for k, v in visual_dict.items()}
                    wandb.log(visual_dict, step=fwdbwd_pass_step)
            torch.distributed.barrier()

            for name, loss in list(name2loss.items()):
                if name.endswith("_loc"):
                    for loc, v in enumerate(loss):
                        name2loss[f"{name}_{loc:03}"] = v
                    del name2loss[name]

            name2loss = dist_avg_loss_dict(name2loss)
            name2loss = {k: v.item() for k, v in name2loss.items()}
            wandb_dict = {
                **{f"eval/{k}": v for k, v in name2loss.items() if "_loc_" not in k},
                **{f"eval_loc/{k}": v for k, v in name2loss.items() if "_loc_" in k},
            }

            # Log metrics on rank 0
            if ddp_rank == 0:
                if result.get("op2block2info"):
                    wandb_additional_info, html_url = debug_utils.log_op2block2info(result.op2block2info, config.exp_name, fwdbwd_pass_step)
                    print("Saved activation summary to:", html_url)
                    wandb_dict.update(wandb_additional_info)


                wandb.log(
                    wandb_dict,
                    step=fwdbwd_pass_step,
                )
                print(
                    f"eval/loss: {name2loss['loss']}, eval/psnr: {name2loss['psnr']} at iter {fwdbwd_pass_step}"
                )
        torch.distributed.barrier()
        model.train()
        debug_utils.log_status = False
    if args.debug:
        break


# in case of early stopping, save the final model
if ddp_rank == 0 and not args.debug:
    if not save_checkpoint:
        checkpoint_job(
            out_dir,
            model,
            optimizer,
            lr_scheduler,
            fwdbwd_pass_step,
            param_update_step,
        )

torch.distributed.barrier()
destroy_process_group()
