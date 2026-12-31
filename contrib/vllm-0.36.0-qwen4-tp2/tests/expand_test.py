import torch
from vllm.models.qwen4_exp.nvidia.ops.qsa_lastkv_expand import (
    build_lastkv_token_indices, lastkv_selection_width,
)

def ref_expand(selected, positions, ratio):
    rows, bt = selected.shape
    width = lastkv_selection_width(bt, ratio)
    out = torch.full((rows, width + 1), -1, dtype=torch.int32, device=selected.device)
    for r in range(rows):
        pos = int(positions[r].item())
        seq_len = max(pos + 1, 0)
        visible = seq_len // ratio
        nb = min(visible, bt)
        expanded = nb * ratio
        tail_start = visible * ratio
        tail_count = seq_len - tail_start
        for c in range(width):
            if c < expanded:
                blk = int(selected[r, min(c // ratio, bt - 1)].item())
                tok = blk * ratio + (c % ratio) if blk >= 0 else -1
            elif c - expanded < tail_count:
                tok = tail_start + (c - expanded)
            else:
                tok = -1
            out[r, c] = tok if tok >= 0 else -1
        valid = int(((out[r, :width] >= 0)).sum().item())
        # our kernel writes an analytic upper bound; check it is >= true valid and columns masked
        out[r, width] = valid
    return out

torch.manual_seed(0)
dev = "cuda"
rows, bt, ratio = 6, 8, 4
positions = torch.tensor([0, 3, 4, 15, 31, 64], dtype=torch.int64, device=dev)
# valid entries first, -1 padded
sel = torch.full((rows, bt), -1, dtype=torch.int32, device=dev)
full = torch.randint(0, 10, (rows, bt), dtype=torch.int32, device=dev)
for r in range(rows):
    nvalid = max(0, min(bt, (int(positions[r])+1)//ratio))
    sel[r, :nvalid] = torch.arange(nvalid, dtype=torch.int32, device=dev)
sel[1, :] = -1  # no visible blocks (seq_len 4 -> 1 block) -> overwrite empty then fix below
sel[1, 0] = 0
got = build_lastkv_token_indices(sel, positions, ratio)
ref = ref_expand(sel, positions, ratio)
W = got.shape[1]
print("shape", tuple(got.shape), "expected width", lastkv_selection_width(bt, ratio)+1)
tok_ok = torch.equal(got[:, :W-1], ref[:, :W-1])
print("token cols match:", tok_ok)
print("valid col got :", got[:, -1].tolist())
print("valid col true:", ref[:, -1].tolist())
bound_ok = bool((got[:, -1] >= ref[:, -1]).all())
print("valid bound (>=true):", bound_ok, "| max<=width:", int(got[:, -1].max()) <= W-1)
if not tok_ok:
    print("GOT\n", got[:, :W-1].cpu())
    print("REF\n", ref[:, :W-1].cpu())
assert tok_ok and bound_ok
print("EXPAND_TEST_OK")
