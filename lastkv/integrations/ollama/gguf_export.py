"""Dependency-Free GGUF v3 Adapter & Metadata Writer/Reader for LastKV (`llama.cpp` / Ollama).

Writes valid **GGUF v3** binary files (`magic = b"GGUF"`, `version = 3`, 32-byte aligned tensor data)
containing all canonical LastKV metadata keys from ``docs/ENGINE_INTEGRATION_SPEC.md``:
  - ``general.architecture`` (e.g. ``"qwen3"`` / ``"qwen3_5"`` / ``"qwen4"``)
  - ``general.type`` = ``"adapter"``
  - ``<arch>.lastkv.donor_layer`` (``uint32``)
  - ``<arch>.lastkv.chunk_size`` (``uint32``)
  - ``<arch>.lastkv.sink_tokens`` (``uint32``)
  - ``<arch>.lastkv.prev_chunk_mode`` (``string``)
  - ``<arch>.lastkv.rotary_dim`` (``uint32``)
  - ``<arch>.lastkv.dyn_rank`` (``uint32``)
  - ``<arch>.lastkv.consumer_layers`` (``uint32[]``)
and per-consumer-layer adapter tensors ``blk.<il>.lastkv.{mk_rope_a,mk_rope_b,mk_nope,mv,...}``
stored in ``GGML_TYPE_F16`` (1) or ``GGML_TYPE_F32`` (0).
"""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types (https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor storage types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

_NP_TO_GGML = {
    np.dtype("float32"): GGML_TYPE_F32,
    np.dtype("float16"): GGML_TYPE_F16,
}
_GGML_TO_NP = {
    GGML_TYPE_F32: np.dtype("<f4"),
    GGML_TYPE_F16: np.dtype("<f2"),
}


@dataclass(frozen=True)
class LastKVGGUFConfig:
    arch: str = "qwen3_5"
    model_name: str = "LastKV-Qwen3.5-4B"
    donor_layer: int = 23
    consumer_layers: Tuple[int, ...] = (3, 7, 11, 15, 19, 27, 31)
    chunk_size: int = 2048
    sink_tokens: int = 256
    prev_chunk_mode: str = "sliding_1c"
    rotary_dim: int = 64
    dyn_rank: int = 64


@dataclass(frozen=True)
class GGUFTensorSummary:
    name: str
    shape: Tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_uint32(key: str, val: int) -> bytes:
    return _pack_string(key) + struct.pack("<II", GGUF_TYPE_UINT32, int(val))


def _pack_kv_string(key: str, val: str) -> bytes:
    return _pack_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_string(val)


def _pack_kv_uint32_array(key: str, vals: Sequence[int]) -> bytes:
    buf = bytearray()
    buf += _pack_string(key)
    buf += struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_UINT32, len(vals))
    for v in vals:
        buf += struct.pack("<I", int(v))
    return bytes(buf)


def _align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def export_lastkv_gguf(
    out_path: str | Path,
    config: LastKVGGUFConfig,
    tensors: Mapping[str, np.ndarray],
    *,
    dtype: str = "f16",
    manifest_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Write a standards-compliant GGUF v3 adapter + metadata binary file.

    Returns a JSON-serializable summary dict (and optionally writes ``manifest_path``).
    """
    if dtype not in ("f16", "f32"):
        raise ValueError(f"Unsupported GGUF tensor dtype: {dtype!r} (expected 'f16' or 'f32')")
    target_np_dtype = np.dtype("<f2") if dtype == "f16" else np.dtype("<f4")
    ggml_type = GGML_TYPE_F16 if dtype == "f16" else GGML_TYPE_F32

    arch = config.arch
    kv_entries: List[bytes] = [
        _pack_kv_string("general.architecture", arch),
        _pack_kv_string("general.type", "adapter"),
        _pack_kv_string("general.name", config.model_name),
        _pack_kv_string("adapter.type", "lastkv"),
        _pack_kv_uint32("general.alignment", GGUF_DEFAULT_ALIGNMENT),
        _pack_kv_uint32(f"{arch}.lastkv.donor_layer", config.donor_layer),
        _pack_kv_uint32(f"{arch}.lastkv.chunk_size", config.chunk_size),
        _pack_kv_uint32(f"{arch}.lastkv.sink_tokens", config.sink_tokens),
        _pack_kv_string(f"{arch}.lastkv.prev_chunk_mode", config.prev_chunk_mode),
        _pack_kv_uint32(f"{arch}.lastkv.rotary_dim", config.rotary_dim),
        _pack_kv_uint32(f"{arch}.lastkv.dyn_rank", config.dyn_rank),
        _pack_kv_uint32_array(f"{arch}.lastkv.consumer_layers", config.consumer_layers),
    ]

    ordered_names = sorted(tensors.keys())
    tensor_blobs: List[bytes] = []
    tensor_infos: List[bytes] = []
    manifest_tensors: List[Dict[str, Any]] = []
    data_offset = 0

    for name in ordered_names:
        arr = np.ascontiguousarray(tensors[name], dtype=target_np_dtype)
        raw = arr.tobytes(order="C")
        data_offset = _align_up(data_offset, GGUF_DEFAULT_ALIGNMENT)
        # GGUF stores dimensions in ggml order (ne[0] = innermost / fastest-varying dimension)
        ne = tuple(reversed(arr.shape)) if arr.ndim > 0 else (1,)
        info = bytearray()
        info += _pack_string(name)
        info += struct.pack("<I", len(ne))
        for dim_sz in ne:
            info += struct.pack("<Q", int(dim_sz))
        info += struct.pack("<IQ", ggml_type, data_offset)
        tensor_infos.append(bytes(info))
        tensor_blobs.append((data_offset, raw))  # type: ignore[arg-type]
        manifest_tensors.append(
            {
                "name": name,
                "shape": list(arr.shape),
                "ggml_dims": list(ne),
                "dtype": dtype,
                "offset": data_offset,
                "nbytes": len(raw),
            }
        )
        data_offset += len(raw)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(ordered_names), len(kv_entries))
    for entry in kv_entries:
        header += entry
    for info in tensor_infos:
        header += info

    data_start = _align_up(len(header), GGUF_DEFAULT_ALIGNMENT)
    header += b"\x00" * (data_start - len(header))

    with open(out_p, "wb") as fh:
        fh.write(header)
        cur_rel = 0
        for rel_off, raw in tensor_blobs:
            if rel_off > cur_rel:
                fh.write(b"\x00" * (rel_off - cur_rel))
                cur_rel = rel_off
            fh.write(raw)
            cur_rel += len(raw)

    summary = {
        "gguf_path": str(out_p),
        "gguf_version": GGUF_VERSION,
        "file_bytes": os.path.getsize(out_p),
        "metadata": {
            "general.architecture": arch,
            "general.type": "adapter",
            "general.name": config.model_name,
            "adapter.type": "lastkv",
            f"{arch}.lastkv.donor_layer": config.donor_layer,
            f"{arch}.lastkv.chunk_size": config.chunk_size,
            f"{arch}.lastkv.sink_tokens": config.sink_tokens,
            f"{arch}.lastkv.prev_chunk_mode": config.prev_chunk_mode,
            f"{arch}.lastkv.rotary_dim": config.rotary_dim,
            f"{arch}.lastkv.dyn_rank": config.dyn_rank,
            f"{arch}.lastkv.consumer_layers": list(config.consumer_layers),
        },
        "tensor_count": len(manifest_tensors),
        "tensors": manifest_tensors,
    }
    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def inspect_gguf_file(path: str | Path, *, load_tensors: bool = False) -> Dict[str, Any]:
    """Read and validate a GGUF v3 file header, KV metadata, and tensor table."""
    raw = Path(path).read_bytes()
    pos = 0

    def _read(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(raw):
            raise ValueError(f"Truncated GGUF file at byte {pos}")
        chunk = raw[pos : pos + n]
        pos += n
        return chunk

    def _read_str() -> str:
        (slen,) = struct.unpack("<Q", _read(8))
        return _read(slen).decode("utf-8")

    magic = _read(4)
    if magic != GGUF_MAGIC:
        raise ValueError(f"Invalid GGUF magic: {magic!r}")
    version, n_tensors, n_kv = struct.unpack("<IQQ", _read(20))
    if version != GGUF_VERSION:
        raise ValueError(f"Unsupported GGUF version: {version}")

    metadata: Dict[str, Any] = {}
    for _ in range(n_kv):
        key = _read_str()
        (vtype,) = struct.unpack("<I", _read(4))
        if vtype == GGUF_TYPE_UINT32:
            (val,) = struct.unpack("<I", _read(4))
            metadata[key] = val
        elif vtype == GGUF_TYPE_STRING:
            metadata[key] = _read_str()
        elif vtype == GGUF_TYPE_ARRAY:
            elem_type, arr_len = struct.unpack("<IQ", _read(12))
            if elem_type == GGUF_TYPE_UINT32:
                metadata[key] = list(struct.unpack(f"<{arr_len}I", _read(4 * arr_len)))
            elif elem_type == GGUF_TYPE_STRING:
                metadata[key] = [_read_str() for _ in range(arr_len)]
            else:
                raise ValueError(f"Unsupported GGUF array element type {elem_type} for {key}")
        else:
            raise ValueError(f"Unsupported GGUF value type {vtype} for {key}")

    tensors: Dict[str, GGUFTensorSummary] = {}
    for _ in range(n_tensors):
        name = _read_str()
        (ndims,) = struct.unpack("<I", _read(4))
        ne = struct.unpack(f"<{ndims}Q", _read(8 * ndims))
        ggml_type, offset = struct.unpack("<IQ", _read(12))
        if ggml_type not in _GGML_TO_NP:
            raise ValueError(f"Unsupported GGML tensor type {ggml_type} for {name}")
        shape = tuple(reversed(ne))
        n_elem = 1
        for d in shape:
            n_elem *= d
        nbytes = n_elem * _GGML_TO_NP[ggml_type].itemsize
        tensors[name] = GGUFTensorSummary(name=name, shape=shape, ggml_type=ggml_type, offset=offset, nbytes=nbytes)

    alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    data_start = _align_up(pos, alignment)
    loaded: Dict[str, np.ndarray] = {}
    if load_tensors:
        for name, ts in tensors.items():
            start = data_start + ts.offset
            end = start + ts.nbytes
            if end > len(raw):
                raise ValueError(f"Tensor {name} overflows GGUF file ({end} > {len(raw)})")
            loaded[name] = np.frombuffer(raw[start:end], dtype=_GGML_TO_NP[ts.ggml_type]).reshape(ts.shape).copy()

    return {
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "metadata": metadata,
        "tensors": tensors,
        "arrays": loaded if load_tensors else None,
    }


def _map_hf_adapter_key(hf_key: str) -> Optional[str]:
    """Translate LastKV HF / ``lastkv_alphas.safetensors`` parameter keys to canonical GGUF names."""
    # Matches patterns like `adapters.3.mk_rope_a`, `lastkv_adapters.layer_3.mv`, `model.layers.3.self_attn.lastkv_adapter.mk_nope`
    m = re.search(
        r"(?:layers?|adapters?)\.(?:layer_)?(\d+)\.(?:self_attn\.)?(?:lastkv_adapter\.)?"
        r"(mk_rope_a|mk_rope_b|mk_nope|mv|dynq_w1|dynq_w2|dynq_w3|dyno_w1|dyno_wq|dyno_w2)$",
        hf_key,
    )
    if not m:
        return None
    il, param = int(m.group(1)), m.group(2)
    return f"blk.{il}.lastkv.{param}"


def export_lastkv_gguf_from_checkpoint(
    checkpoint_dir: str | Path,
    out_path: str | Path,
    *,
    arch: Optional[str] = None,
    dtype: str = "f16",
    manifest_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Read a LastKV HuggingFace checkpoint directory and export its GGUF v3 adapter sidecar."""
    from safetensors.numpy import load_file

    ckpt = Path(checkpoint_dir)
    cfg_json = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    lcfg = cfg_json.get("lastkv_config", cfg_json)
    resolved_arch = arch or str(cfg_json.get("model_type", "qwen3_5")).lower()

    donor_layer = int(lcfg.get("donor_layer", lcfg.get("shared_layer_idx", 23)))
    consumers = tuple(int(x) for x in lcfg.get("consumer_layers", lcfg.get("global_consumer_layers", ())))

    tensors: Dict[str, np.ndarray] = {}
    cand_files = []
    alphas_path = ckpt / "lastkv_alphas.safetensors"
    if alphas_path.is_file():
        cand_files.append(alphas_path)
    else:
        cand_files.extend(sorted(ckpt.glob("*.safetensors")))
    if not cand_files:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt}")

    discovered_layers = set()
    for sf in cand_files:
        data = load_file(str(sf))
        for k, arr in data.items():
            mapped = _map_hf_adapter_key(k)
            if mapped is not None:
                tensors[mapped] = arr
                discovered_layers.add(int(mapped.split(".")[1]))

    if not consumers and discovered_layers:
        consumers = tuple(sorted(discovered_layers))

    gguf_cfg = LastKVGGUFConfig(
        arch=resolved_arch,
        model_name=ckpt.name,
        donor_layer=donor_layer,
        consumer_layers=consumers,
        chunk_size=int(lcfg.get("chunk_size", 2048)),
        sink_tokens=int(lcfg.get("sink_tokens", 256)),
        prev_chunk_mode=str(lcfg.get("prev_chunk_mode", "sliding_1c")),
        rotary_dim=int(lcfg.get("rotary_dim", 64)),
        dyn_rank=int(lcfg.get("dyn_rank", 64)),
    )
    return export_lastkv_gguf(out_path, gguf_cfg, tensors, dtype=dtype, manifest_path=manifest_path)
