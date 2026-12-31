import importlib, inspect, traceback
import vllm
print("vllm:", vllm.__file__, vllm.__version__)
ok = True
mods = [
    "vllm.v1.kv_cache_interface",
    "vllm.v1.core.single_type_kv_cache_manager",
    "vllm.v1.core.kv_cache_manager",
    "vllm.v1.core.kv_cache_coordinator",
    "vllm.v1.core.sched.scheduler",
    "vllm.v1.worker.gpu.model_runner",
    "vllm.models.qwen4_exp.nvidia.model",
    "vllm.models.qwen4_exp.nvidia.qsa",
    "vllm.models.qwen4_exp.nvidia.ops.qsa_lastkv",
    "vllm.model_executor.warmup.qwen4_exp_qsa_warmup",
    "vllm.v1.engine.core",
]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print("IMPORT OK  ", m)
    except Exception as e:
        ok = False
        print("IMPORT FAIL", m, type(e).__name__, str(e)[:300])
        traceback.print_exc(limit=6)

from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
p = SlidingWindowManager.Params.__dataclass_fields__
print("SW.Params sink_len:", "sink_len" in p, "lastkv_max_in_flight_tokens:", "lastkv_max_in_flight_tokens" in p)
print("SW.remove_skipped_blocks override:", "remove_skipped_blocks" in SlidingWindowManager.__dict__)
print("SW.max_admission_blocks src has sink:", "sink_blocks" in inspect.getsource(SlidingWindowManager.max_admission_blocks))

from vllm.models.qwen4_exp.nvidia import qsa as q
sig = inspect.signature(q.Qwen4ExpQSAImpl.attend)
print("attend params:", [n for n in sig.parameters if n in ("donor_kv_cache","donor_block_table","lo_donor_kv_cache","logical_positions","seq_lens","query_start_loc")])
sigf = inspect.signature(q.Qwen4ExpQSAImpl.forward)
print("forward params:", [n for n in sigf.parameters if n in ("donor_kv_cache","logical_positions","seq_lens","query_start_loc")])
src = inspect.getsource(q.Qwen4ExpQSAAttention.__init__)
print("init has replicate flag:", "_lastkv_replicate_attn" in src, "| disable_tp:", src.count("disable_tp=self._lastkv_replicate_attn"))
print("has _LASTKV_ALPHAS_CACHE:", hasattr(q, "_LASTKV_ALPHAS_CACHE"))

from vllm.v1.core.sched.scheduler import Scheduler
print("scheduler init has lastkv:", "lastkv_chunk_size" in inspect.getsource(Scheduler.__init__))
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
print("runner blend hook:", "blend_completed_lastkv_chunks" in inspect.getsource(GPUModelRunner))

from vllm.models.qwen4_exp.nvidia.ops import qsa_lastkv as L
print("qsa_lastkv exports:", [n for n in ("compute_apc_safe_sliding_window","qsa_lastkv_xhdual_sparse_paged_attention","qsa_lastkv_sparse_paged_attention","warmup_qsa_lastkv_xhdual_sparse_paged_attention") if hasattr(L, n)])
print("ALL_OK" if ok else "SOME_FAIL")
