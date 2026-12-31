import torch
from vllm.models.qwen4_exp.nvidia.ops.qsa_lastkv_expand import build_lastkv_token_indices
from vllm.models.qwen4_exp.nvidia.ops.qsa_lastkv import qsa_lastkv_xhdual_sparse_paged_attention

dev = "cuda"
torch.manual_seed(0)
T = 1
page = 64
nblocks = 64
H, NKV, D = 16, 2, 256
own_k = torch.randn(nblocks, page, NKV, D, dtype=torch.bfloat16, device=dev) * 0.1
own_v = torch.randn(nblocks, page, NKV, D, dtype=torch.bfloat16, device=dev) * 0.1
don_k = torch.randn(nblocks, page, NKV, D, dtype=torch.bfloat16, device=dev) * 0.1
don_v = torch.randn(nblocks, page, NKV, D, dtype=torch.bfloat16, device=dev) * 0.1
q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev) * 0.1
out = torch.zeros(T, H, D, dtype=torch.bfloat16, device=dev)
gate = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev) * 0.1
bt = torch.arange(nblocks, dtype=torch.int32, device=dev).unsqueeze(0)  # [1, 64]
pos = torch.tensor([3000], dtype=torch.int64, device=dev)
seq_lens = torch.tensor([3001], dtype=torch.int32, device=dev)
qsl = torch.tensor([0, 1], dtype=torch.int32, device=dev)
t2r = torch.tensor([0], dtype=torch.int32, device=dev)
# compressed block ids: 8 blocks covering tokens 2944..2975 (near current position 3000)
sel = torch.full((T, 8), -1, dtype=torch.int32, device=dev)
sel[0] = torch.arange(736, 744, dtype=torch.int32, device=dev)  # tokens 2944..2975
indices = build_lastkv_token_indices(sel, pos, 4)
print("indices width", indices.shape, "valid", int(indices[0, -1].item()), "first/last tok", int(indices[0,0].item()), int(indices[0,-2].item()))
alpha_k = torch.full((NKV,), 0.65, dtype=torch.float32, device=dev)
alpha_v = torch.full((NKV,), 0.65, dtype=torch.float32, device=dev)
mk_ra = torch.randn(2, 2, 32, dtype=torch.float32, device=dev) * 0.05
mk_rb = torch.randn(2, 2, 32, dtype=torch.float32, device=dev) * 0.05
mk_nope = torch.randn(384, 384, dtype=torch.float32, device=dev) * 0.02
mv = torch.randn(512, 512, dtype=torch.float32, device=dev) * 0.02
dynq_w1 = torch.randn(16, 192, 128, dtype=torch.bfloat16, device=dev) * 0.02
dynq_w3 = torch.randn(16, 192, 128, dtype=torch.bfloat16, device=dev) * 0.02
dynq_w2 = torch.randn(16, 128, 384, dtype=torch.bfloat16, device=dev) * 0.02
dyno_w1 = torch.randn(16, 512, 128, dtype=torch.bfloat16, device=dev) * 0.02
dyno_wq = torch.randn(16, 192, 128, dtype=torch.bfloat16, device=dev) * 0.02
dyno_w2 = torch.randn(16, 128, 256, dtype=torch.bfloat16, device=dev) * 0.02

r = qsa_lastkv_xhdual_sparse_paged_attention(
    q, own_k, own_v, don_k, don_v, indices, bt, bt, t2r, pos, seq_lens, qsl,
    alpha_k, alpha_v, 2048, False, out,
    mk_rope_a_hi=mk_ra, mk_rope_b_hi=mk_rb, mk_nope_hi=mk_nope, mv_hi=mv,
    k_scale=None, v_scale=None, output_gate=gate, sink_tokens=1024,
    dynq_w1=dynq_w1, dynq_w3=dynq_w3, dynq_w2=dynq_w2,
    dyno_w1=dyno_w1, dyno_wq=dyno_wq, dyno_w2=dyno_w2,
    prev_chunk_mode="sliding_1c", donor_after_consumer=True,
)
torch.cuda.synchronize()
print("out finite:", bool(torch.isfinite(out).all().item()), "out absmax:", float(out.abs().max().item()), "out norm:", float(out.float().norm().item()))
print("XHDUAL_SMOKE_OK")
