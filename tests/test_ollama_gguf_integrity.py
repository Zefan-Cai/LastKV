"""CPU-only checks for GGUF tensor payload validation."""

import numpy as np
import pytest

from lastkv.integrations.ollama import (
    LastKVGGUFConfig,
    export_lastkv_gguf,
    inspect_gguf_file,
)


@pytest.mark.parametrize("dtype", ["f16", "f32"])
@pytest.mark.parametrize("load_tensors", [False, True])
def test_inspect_gguf_rejects_truncated_tensor(tmp_path, dtype, load_tensors):
    path = tmp_path / "adapter.gguf"
    name = "blk.3.lastkv.mk_rope_a"
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    export_lastkv_gguf(path, LastKVGGUFConfig(), {name: arr}, dtype=dtype)

    parsed = inspect_gguf_file(path, load_tensors=load_tensors)
    assert parsed["n_tensors"] == 1
    if load_tensors:
        np.testing.assert_array_equal(parsed["arrays"][name], arr)
    else:
        assert parsed["arrays"] is None

    # Keep the header and tensor table intact, but truncate the last tensor.
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match=f"Tensor {name} overflows GGUF file"):
        inspect_gguf_file(path, load_tensors=load_tensors)
